#!/bin/bash
set -u
cd /root/oldphoto
for c in text_seal group noface_scene heavy_damage light_scratch; do
  /root/oldphoto/venv/bin/python -u pipeline/run_six.py --in raw/eval/$c --out out/final/$c --face > logs/fin_$c.log 2>&1
  echo "$c rc=$?"
done
echo ALLDONE
