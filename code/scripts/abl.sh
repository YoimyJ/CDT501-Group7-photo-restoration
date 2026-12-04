cd /root/oldphoto
for c in text_seal group noface_scene heavy_damage light_scratch; do
  venv/bin/python -u pipeline/run_six.py --in raw/eval/$c --out out/ablate_noface/$c > logs/abl_$c.log 2>&1
  echo "done $c $?" >> logs/abl_all.log
done
echo ALLDONE >> logs/abl_all.log
