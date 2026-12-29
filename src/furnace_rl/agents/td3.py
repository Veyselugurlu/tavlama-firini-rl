"""Final: TD3 (Twin Delayed DDPG) ile derin pekiştirmeli öğrenme.

Vizedeki Q-tablosunun iki sınırını kaldırır:
- Sürekli eylem: ısıtıcı gücü 6 seviyeyle sınırlı değil (her bölge için a ∈ [-1, 1], artımlı güç değişimi).
- Tam gözlem: ortamın verdiği bütün sayılar (ısıtıcının gerçek gücü, gecikmedeki komutlar, vardiya planı) ağa girer.

Eğitim: Stable-Baselines3 TD3, aktör ve iki eleştirmen [256, 256] tam bağlı ağ. Her `eval_every` adımda
doğrulama vardiyalarında (test senaryolarından ayrı seed'ler) denenir, en yüksek ödüllü model saklanır.

Çalıştırma:
    python -m furnace_rl.agents.td3 --seed 0 --env-config configs/env_final.yaml --config configs/td3_final.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from furnace_rl.config import load_env_config, load_yaml, merge_config
from furnace_rl.envs.furnace_env import FurnaceEnv
from furnace_rl.envs.scenarios import make_test_set
from furnace_rl.evaluate import evaluate

DEFAULTS = {
    "total_steps": 600_000,
    "learning_rate": 3e-4,
    "buffer_size": 300_000,
    "batch_size": 256,
    "gamma": 0.99,           # adım 30 s: yaklaşık 50 dakikalık ufuk (molanın ve yeniden ısıtmanın ölçeği)
    "tau": 0.005,
    "learning_starts": 10_000,
    "action_noise": 0.1,
    "policy_delay": 2,
    "target_noise": 0.2,
    "net_arch": [256, 256],
    "eval_every": 20_000,
    "n_val_scenarios": 5,
    "val_base_seed": 5000,
}


class TD3Policy:
    """Değerlendirme kodunun beklediği `predict` imzası (PID ve Q-tablosuyla ortak)."""

    def __init__(self, model):
        self.model = model

    def reset(self):
        pass

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        a, _ = self.model.predict(np.asarray(obs, np.float32), deterministic=True)
        return a, None


def train(seed: int, cfg: dict, env_cfg: dict, out_dir: Path) -> pd.DataFrame:
    import torch
    from stable_baselines3 import TD3
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.noise import NormalActionNoise

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps({"seed": seed, "td3": cfg, "env": env_cfg}, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.set_num_threads(max(1, torch.get_num_threads() // 2))

    env = Monitor(FurnaceEnv(env_cfg))
    env.reset(seed=seed)
    n = env.action_space.shape[0]
    model = TD3(
        "MlpPolicy", env, seed=seed, verbose=0,
        learning_rate=cfg["learning_rate"], buffer_size=cfg["buffer_size"], batch_size=cfg["batch_size"],
        gamma=cfg["gamma"], tau=cfg["tau"], learning_starts=cfg["learning_starts"],
        policy_delay=cfg["policy_delay"], target_policy_noise=cfg["target_noise"],
        action_noise=NormalActionNoise(np.zeros(n), cfg["action_noise"] * np.ones(n)),
        policy_kwargs={"net_arch": list(cfg["net_arch"])},
    )
    val = make_test_set(env_cfg, n=cfg["n_val_scenarios"], base_seed=cfg["val_base_seed"])
    eval_env = FurnaceEnv(env_cfg)
    rows: list[dict] = []
    t0 = time.time()

    class Eval(BaseCallback):
        best = -np.inf

        def _on_step(self) -> bool:
            if self.num_timesteps % cfg["eval_every"] != 0:
                return True
            df, _ = evaluate(TD3Policy(self.model), eval_env, val)
            row = {"step": self.num_timesteps, "wall_min": (time.time() - t0) / 60.0,
                   **{c: float(df[c].mean()) for c in df.columns if c != "n_batches"}}
            rows.append(row)
            pd.DataFrame(rows).to_csv(out_dir / "evaluations.csv", index=False)
            star = ""
            if row["return"] > self.best:
                self.best = row["return"]
                self.model.save(out_dir / "best_model")
                star = "  *"
            print(f"[{self.num_timesteps:>8}] {row['wall_min']:6.1f} dk  ödül {row['return']:9.1f}  RMSE {row['rmse']:6.1f}  "
                  f"kWh {row['energy_kwh']:7.1f}  boşta kWh {row.get('energy_idle_kwh', 0):6.1f}  "
                  f"hazır {row.get('ready_err', 0):5.1f}{star}", flush=True)
            return True

    model.learn(total_timesteps=int(cfg["total_steps"]), callback=Eval())
    model.save(out_dir / "last_model")
    return pd.DataFrame(rows)


def load_td3_policy(run_dir: str | Path) -> TD3Policy:
    from stable_baselines3 import TD3
    return TD3Policy(TD3.load(Path(run_dir) / "best_model", device="cpu"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", help="TD3 ayarları (yaml); verilmeyen anahtarlar DEFAULTS'tan")
    ap.add_argument("--env-config", default="configs/env_final.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL")
    ap.add_argument("--name")
    args = ap.parse_args()
    cfg = merge_config(DEFAULTS, load_yaml(args.config) if args.config else {})
    cfg = merge_config(cfg, {k: json.loads(v) for k, v in (kv.split("=", 1) for kv in args.set)})
    env_cfg = load_env_config(args.env_config)
    train(args.seed, cfg, env_cfg, Path("results/models") / (args.name or f"td3_seed{args.seed}"))


if __name__ == "__main__":
    main()
