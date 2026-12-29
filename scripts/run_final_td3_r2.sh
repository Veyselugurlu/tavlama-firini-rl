#!/usr/bin/env bash
# Final, 2. tur: TD3'ü yeni ödülle (aşma iki kat cezalı, üretimden 15 dk önce hazır olma) 3 seed ile eğitir.
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}
mkdir -p results/logs
for s in 0 1 2; do
  PYTHONIOENCODING=utf-8 $PY -m furnace_rl.agents.td3 --seed $s --env-config configs/env_final_r2.yaml \
    --name td3r2_seed$s > results/logs/td3r2_seed$s.log 2>&1 &
done
wait
echo bitti
