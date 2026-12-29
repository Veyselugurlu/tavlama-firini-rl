#!/usr/bin/env bash
# Final, 3. tur: aşma üç kat cezalı, öğrenme hızı 1e-4 (dalgalanmayı azaltmak için), 3 seed.
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}
mkdir -p results/logs
for s in 0 1 2; do
  PYTHONIOENCODING=utf-8 $PY -m furnace_rl.agents.td3 --seed $s --env-config configs/env_final_r3.yaml \
    --set learning_rate=1e-4 --name td3r3_seed$s > results/logs/td3r3_seed$s.log 2>&1 &
done
wait
echo bitti
