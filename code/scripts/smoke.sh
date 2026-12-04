set -e
V=/root/oldphoto/venv
R=/root/oldphoto/repo/Bringing-Old-Photos-Back-to-Life
$V/bin/pip install -q "opencv-python-headless==4.10.0.84" "opencv-python==4.10.0.84"
$V/bin/pip install -q "numpy==1.26.4"
$V/bin/python -c "import cv2,numpy;print('cv2',cv2.__version__,'np',numpy.__version__)"
mkdir -p /root/oldphoto/raw/smoke /root/oldphoto/out/smoke
cp $R/test_images/old/a.png /root/oldphoto/raw/smoke/
cd $R
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> /root/oldphoto/logs/smoke_vram.log; sleep 2; done ) &
MON=$!
time $V/bin/python run.py --input_folder /root/oldphoto/raw/smoke --output_folder /root/oldphoto/out/smoke --GPU 0
kill $MON
echo "PEAK_VRAM_MB=$(sort -n /root/oldphoto/logs/smoke_vram.log | tail -1)"
echo SMOKE_DONE
