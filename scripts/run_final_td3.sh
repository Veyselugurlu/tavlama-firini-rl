#!/usr/bin/env bash
# Final: TD3'ü 3 seed ile paralel eğitir (final ortamı, 8 saatlik vardiya).
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}
mkdir -p results/logs
for s in 0 1 2; do
  PYTHONIOENCODING=utf-8 $PY -m furnace_rl.agents.td3 --seed $s --env-config configs/env_final.yaml \
    > results/logs/td3_seed$s.log 2>&1 &
done
wait
echo bitti
