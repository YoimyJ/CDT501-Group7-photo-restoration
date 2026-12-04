import os,sys,json,cv2,numpy as np
from facexlib.detection import init_detection_model
det=init_detection_model("retinaface_resnet50",half=False,device="cpu")
ROOT="work/pool"
out=[]
for pid in sorted(os.listdir(ROOT)):
    p=os.path.join(ROOT,pid,"01_pre.png")
    if not os.path.isfile(p): continue
    img=cv2.imread(p)[:,:,::-1].copy()
    try:
        with __import__("torch").no_grad():
            boxes,probs=det.detect_faces(img,0.5)
        n=int((probs>0.5).sum()) if probs is not None else 0
    except Exception as e:
        n=-1
    out.append((pid,n))
json.dump(out,open(ROOT+"/faces.json","w"))
print("done",len(out))
