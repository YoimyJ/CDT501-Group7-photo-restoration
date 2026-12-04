#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""步骤④b:GFPGAN 人脸分支(v2)
流程:insightface 检出人脸(kps) -> GFPGAN 只修 512 对齐脸块 -> 按 kps 原样贴回
      -> ArcFace 同关键点取 emb 比对,余弦>=0.6 才贴 -> 只贴"人脸框 ∩ 硬掩码"
产物:05b_face.png、face.json,实际贴回区域并入 05a_mask_struct.png
"""
import argparse, json, os
import cv2
import numpy as np

GFP = "/root/oldphoto/repo/GFPGAN/experiments/pretrained_models/GFPGANv1.4.pth"
COS_MIN = 0.60
FACE_MARGIN = 0.35
DET_THRESH = 0.35

_APP = None
_HELPER = None
_GEN = None


def app():
    global _APP
    if _APP is None:
        from insightface.app import FaceAnalysis
        a = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        a.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=DET_THRESH)
        _APP = a
    return _APP


def helper():
    global _HELPER
    if _HELPER is None:
        from facexlib.utils.face_restoration_helper import FaceRestoreHelper
        _HELPER = FaceRestoreHelper(upscale_factor=1, face_size=512, crop_ratio=(1, 1),
                                    det_model="retinaface_resnet50", save_ext="png",
                                    use_parse=True, device="cuda")
    _HELPER.clean_all()
    return _HELPER


def gen():
    global _GEN
    if _GEN is None:
        from gfpgan import GFPGANer
        _GEN = GFPGANer(model_path=GFP, upscale=1, arch="clean", channel_multiplier=2, device="cuda")
    return _GEN


def norm_crop(img, kps, size=112):
    from insightface.utils import face_align
    return face_align.norm_crop(img, landmark=kps, image_size=size)


def cos(a, b):
    a = np.asarray(a, np.float32).ravel(); b = np.asarray(b, np.float32).ravel()
    a = a / (np.linalg.norm(a) + 1e-9); b = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(a, b))


def color_match(src, ref, mask):
    out = src.astype(np.float32)
    for c in range(3):
        s = ref[:, :, c][mask].astype(np.float32); r = src[:, :, c][mask].astype(np.float32)
        if r.std() < 1e-6:
            continue
        out[:, :, c] = (out[:, :, c] - r.mean()) * (s.std() / r.std()) + s.mean()
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--force", action="store_true", help="即使余弦闸门失败也贴(仅用于观察)")
    ap.add_argument("--scope", default="box", choices=["mask", "box"], help="box=整张人脸框(默认,需声明);mask=只改掩码内(超保守)")
    a = ap.parse_args()

    rows = []
    for pid in sorted(os.listdir(a.root)):
        d = os.path.join(a.root, pid)
        sp = os.path.join(d, "05_struct.png")
        if not os.path.isfile(sp):
            continue
        img = cv2.imread(sp, cv2.IMREAD_COLOR)
        hard = cv2.imread(os.path.join(d, "02_mask_hard.png"), cv2.IMREAD_GRAYSCALE)
        struct = cv2.imread(os.path.join(d, "05a_mask_struct.png"), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape[:2]

        face_mask = np.zeros((h, w), np.uint8)
        faces = app().get(img)
        det = "insightface"
        hp = helper()
        hp.read_image(img)
        hp.get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5)
        if not faces and hp.all_landmarks_5:
            # insightface 在百年前照片上漏检时,退回 facexlib 的关键点
            faces = []
            for lm in hp.all_landmarks_5:
                faces.append(type("F", (), {"bbox": np.array([lm[:, 0].min(), lm[:, 1].min(), lm[:, 0].max(), lm[:, 1].max()], np.float32), "kps": lm.astype(np.float32)})())
            det = "facexlib"
        rec = dict(id=pid, faces=len(faces), detector=det, applied=0, cos_min=COS_MIN, items=[])
        out = img.copy()
        if faces:
            # 1) GFPGAN 只修对齐后的 512 脸块
            hp.align_warp_face()
            hp.get_inverse_affine()
            new_faces = []
            for c in hp.cropped_faces:
                _, rf, _ = gen().enhance(c, has_aligned=True, paste_back=False, weight=0.8)
                new_faces.append(rf[0] if rf else c)
            for rf in new_faces:
                hp.add_restored_face(rf)
            restored_img = hp.paste_faces_to_input_image()
            gimg = restored_img.copy()
            if gimg.shape[:2] != (h, w):
                gimg = cv2.resize(gimg, (w, h), interpolation=cv2.INTER_LINEAR)
            rec["gfpgan_faces"] = len(new_faces)
            rec["insight_faces"] = len(faces)

            # 2) 逐脸:身份比对 + 只在掩码内贴回
            rmodel = app().models["recognition"]
            for f in faces:
                b = f.bbox.astype(int)
                dx = int((b[2] - b[0]) * FACE_MARGIN); dy = int((b[3] - b[1]) * FACE_MARGIN)
                box = (max(0, b[0] - dx), max(0, b[1] - dy), min(w, b[2] + dx), min(h, b[3] + dy))
                region = np.zeros((h, w), np.uint8); region[box[1]:box[3], box[0]:box[2]] = 255
                face_mask[box[1]:box[3], box[0]:box[2]] = 255
                if a.scope == "box":
                    # 椭圆羽化,避免矩形贴回留下的色块接缝
                    region = np.zeros((h, w), np.uint8)
                    cv2.ellipse(region, ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2),
                                ((box[2] - box[0]) // 2, (box[3] - box[1]) // 2), 0, 0, 360, 255, -1)
                else:
                    region = cv2.bitwise_and(region, hard)
                n = int((region > 0).sum())
                item = dict(box=[int(x) for x in box], mask_px=n)
                if n == 0:
                    item.update(cosine=None, applied=False, why="no mask overlap")
                    rec["items"].append(item); continue
                eo = rmodel.get_feat(norm_crop(img, f.kps))
                er = rmodel.get_feat(norm_crop(gimg, f.kps))
                c = cos(eo, er); item["cosine"] = round(c, 3)
                reg = region > 0
                ch = int((np.abs(img.astype(np.int16) - gimg.astype(np.int16)).max(axis=2)[reg] > 2).sum())
                item["gfpgan_changed_px"] = ch
                if ch < 10:
                    item.update(applied=False, why="gfpgan_no_change")
                    rec["items"].append(item); continue
                if c < COS_MIN and not a.force:
                    item.update(applied=False, why="cosine_below_gate"); rec["items"].append(item); continue
                gm = color_match(gimg, img, reg)
                soft = cv2.GaussianBlur(region, (0, 0), max(3.0, 0.06 * min(box[2] - box[0], box[3] - box[1])))
                w3 = np.repeat((soft.astype(np.float32) / 255.0)[:, :, None], 3, axis=2)
                out = np.clip(np.rint(out.astype(np.float32) * (1 - w3) + gm.astype(np.float32) * w3), 0, 255).astype(np.uint8)
                out[region == 0] = img[region == 0]
                struct = np.maximum(struct, region)
                item.update(applied=True, why="ok"); rec["applied"] += 1
                rec["items"].append(item)

        cv2.imwrite(os.path.join(d, "05b_face.png"), out)
        cv2.imwrite(os.path.join(d, "05a_mask_struct.png"), struct)
        cv2.imwrite(os.path.join(d, "05c_mask_face.png"), face_mask)
        json.dump(rec, open(os.path.join(d, "face.json"), "w"), ensure_ascii=False, indent=2)
        rows.append(rec); print(json.dumps(rec, ensure_ascii=False), flush=True)
    print("TOTAL", len(rows), "applied_imgs", sum(1 for r in rows if r.get("applied")), flush=True)


if __name__ == "__main__":
    main()
