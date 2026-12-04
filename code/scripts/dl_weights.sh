cd /root/oldphoto/weights
B=https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0
wget -q -c $B/global_checkpoints.zip &
wget -q -c $B/face_checkpoints.zip &
wget -q -c https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth &
wget -q -c http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 &
wget -q -c https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth &
wget -q -c https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth &
wget -q -c https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip &
wait
ls -lh
echo WEIGHTS_DONE
