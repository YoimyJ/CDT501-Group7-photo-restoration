import cv2,numpy as np,os
from skimage import color as skc
dirs=[f"work/{r}/{i}" for r in ("masks_test","masks_scratch") for i in sorted(os.listdir("work/"+r)) if os.path.isdir(f"work/{r}/{i}")]
def measure(d,clamp,gamma,con,sh,blur=2):
    pre=cv2.imread(d+"/01_pre.png"); h=cv2.imread(d+"/02_mask_hard.png",0)
    m=pre.reshape(-1,3).mean(0); g=np.clip(float(m.mean())/np.maximum(m,1e-6),1-clamp,1+clamp)
    f=np.clip(pre.astype(np.float32)*g,0,255)/255.0; f=np.power(f,1/gamma); pv=float(f.mean())
    f=np.clip((f-pv)*con+pv,0,1)*255.0; o=np.clip(f,0,255).astype(np.uint8)
    if sh>0: o=cv2.addWeighted(o,1+sh,cv2.GaussianBlur(o,(0,0),1.0),-sh,0)
    a=cv2.GaussianBlur(o,(0,0),blur); b=cv2.GaussianBlur(pre,(0,0),blur)
    lab=skc.rgb2lab(np.stack([a,b]).astype(np.float32)/255.0)
    return float(np.percentile(skc.deltaE_ciede2000(lab[0],lab[1])[h==0],95))
for clamp,gamma,con,sh in [(0.0,1.0,1.0,0.0),(0.01,1.01,1.02,0.0),(0.01,1.02,1.03,0.2),(0.02,1.02,1.04,0.0),(0.015,1.025,1.05,0.25)]:
    vals=[round(measure(d,clamp,gamma,con,sh),2) for d in dirs]
    print(f"clamp={clamp} g={gamma} c={con} sh={sh} max={max(vals)}", vals)
