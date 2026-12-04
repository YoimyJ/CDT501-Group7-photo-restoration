set -e
V=/root/oldphoto/venv
$V/bin/pip install -q torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
$V/bin/pip install -q "numpy==1.26.4" opencv-python-headless pillow scipy scikit-image tqdm pyyaml
$V/bin/python -c "import torch,cv2,numpy;print('torch',torch.__version__,torch.version.cuda,torch.cuda.is_available(),'np',numpy.__version__)"
echo TORCH_DONE
