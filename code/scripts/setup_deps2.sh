set -e
V=/root/oldphoto/venv
$V/bin/pip install -q --no-deps "basicsr==1.4.2"
$V/bin/pip install -q addict future requests yapf lmdb tqdm tensorboard filterpy numba
$V/bin/pip install -q facexlib
$V/bin/python - <<'PY'
import re, os, glob
import basicsr
p = os.path.join(os.path.dirname(basicsr.__file__), "data", "degradations.py")
s = open(p).read()
s2 = s.replace("from torchvision.transforms.functional_tensor import rgb_to_grayscale",
               "from torchvision.transforms.functional import rgb_to_grayscale")
open(p, "w").write(s2)
print("patched:", s != s2, p)
PY
$V/bin/pip install -q dlib
$V/bin/python -c "import basicsr,facexlib,dlib,cv2,skimage,numpy;print('ALL_OK', dlib.__version__)"
echo DEPS2_DONE
