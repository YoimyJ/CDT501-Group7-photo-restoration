set -e
V=/root/oldphoto/venv
$V/bin/pip install -q "numpy==1.26.4" "numba==0.60.0"
$V/bin/python -c "import numpy,torch;print('np',numpy.__version__,'torch ok',torch.from_numpy(numpy.zeros(3)).sum().item())"
$V/bin/python - <<'PY'
import os, basicsr
p = os.path.join(os.path.dirname(basicsr.__file__), "data", "degradations.py")
s = open(p).read()
s2 = s.replace("from torchvision.transforms.functional_tensor import rgb_to_grayscale",
               "from torchvision.transforms.functional import rgb_to_grayscale")
open(p, "w").write(s2)
print("patched:", s != s2)
PY
$V/bin/pip install -q dlib
$V/bin/python -c "import basicsr,facexlib,dlib,cv2,skimage,numpy,torch;print('ALL_OK dlib',dlib.__version__)"
echo DEPS3_DONE
