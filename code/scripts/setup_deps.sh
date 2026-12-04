set -e
V=/root/oldphoto/venv
$V/bin/pip install -q easydict dominate dill tensorboardX einops matplotlib "basicsr==1.4.2" facexlib lmdb tensorboard pyyaml
$V/bin/pip install -q dlib
$V/bin/python -c "import dlib, basicsr, facexlib, cv2, skimage; print('dlib', dlib.__version__, 'basicsr ok', 'facexlib ok')"
echo DEPS_DONE
