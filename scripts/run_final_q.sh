#!/usr/bin/env bash
# Final: vize yöntemi (Q-tablosu) final ortamında, 3 seed sırayla.
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}
mkdir -p results/logs
for s in 0 1 2; do
  PYTHONIOENCODING=utf-8 $PY -m furnace_rl.agents.q_table --seed $s --config configs/q_table_final.yaml \
    --env-config configs/env_final.yaml --name q_final_seed$s > results/logs/q_final_seed$s.log 2>&1
done
echo bitti
