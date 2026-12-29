"""Soğuk parti varış takvimi üretimi ve sabit test senaryoları.

Vize biçimi: varış zamanına göre sıralı parti listesi
    [{"t_arrival": s, "mass": kg, "speed": m/dk}, ...]
Final biçimi (cfg["schedule"]["enabled"]): vardiya planı
    {"batches": [...], "windows": [[başlangıç_s, bitiş_s], ...], "T_init": °C | None}
"windows" üretim aralıklarıdır; dışında (mola, iş yok, soğuk başlangıç) parti gelmez.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _poisson_batches(rng: np.random.Generator, b: dict, start: float, end: float) -> list[dict]:
    t = start + rng.uniform(*b["first_arrival_min"]) * 60.0
    out = []
    while t < end:
        out.append({
            "t_arrival": float(t),
            "mass": float(rng.uniform(*b["mass_range"])),
            "speed": float(rng.uniform(*b["speed_range"])),
        })
        gap_min = max(b["min_interval_min"], rng.exponential(b["mean_interval_min"]))
        t += gap_min * 60.0
    return out


def generate_schedule(rng: np.random.Generator, cfg: dict):
    """Poisson varışlı rastgele parti takvimi (bölüm süresi boyunca)."""
    if cfg.get("schedule", {}).get("enabled"):
        return generate_shift(rng, cfg)
    return _poisson_batches(rng, cfg["batch"], 0.0, cfg["episode_steps"] * cfg["dt"])


def generate_shift(rng: np.random.Generator, cfg: dict) -> dict:
    """Bir vardiya: (bazen) soğuk başlangıç, ortada yemek molası, (bazen) bir "iş yok" boşluğu."""
    s, b = cfg["schedule"], cfg["batch"]
    duration = cfg["episode_steps"] * cfg["dt"]
    cold = rng.random() < s["cold_start_prob"]
    T_init = float(rng.uniform(*s["cold_T"])) if cold else None
    prod_start = s["cold_prod_start_min"] * 60.0 if cold else 0.0

    off = []                                               # üretimin durduğu aralıklar
    br0 = rng.uniform(*s["break_start_h"]) * 3600.0
    br0 = max(br0, prod_start + 1800.0)
    off.append((br0, br0 + s["break_min"] * 60.0))
    if rng.random() < s["idle_prob"]:
        for _ in range(20):                                 # molayla çakışmayan bir yer ara
            length = rng.uniform(*s["idle_min"]) * 60.0
            i0 = rng.uniform(prod_start + 1800.0, duration - length - 1800.0)
            if i0 + length + 1800.0 < off[0][0] or i0 > off[0][1] + 1800.0:
                off.append((i0, i0 + length))
                break
    off.sort()

    windows, t = [], prod_start
    for a, e in off:
        if a > t:
            windows.append([float(t), float(a)])
        t = max(t, e)
    if t < duration:
        windows.append([float(t), float(duration)])

    batches = []
    for w0, w1 in windows:
        batches += _poisson_batches(rng, b, w0, w1)
    return {"batches": batches, "windows": windows, "T_init": T_init}


def special_scenarios() -> dict[str, list[dict]]:
    """Elle tanımlı zor durumlar (docs/03 §4, deney E7)."""
    return {
        "tek_agir_parti": [{"t_arrival": 600.0, "mass": 1500.0, "speed": 0.2}],
        "art_arda_iki_parti": [
            {"t_arrival": 600.0, "mass": 1200.0, "speed": 0.2},
            {"t_arrival": 1080.0, "mass": 1200.0, "speed": 0.2},
        ],
        "dagilim_disi_2500kg": [{"t_arrival": 600.0, "mass": 2500.0, "speed": 0.2}],
        "yavas_bant": [{"t_arrival": 600.0, "mass": 1000.0, "speed": 0.05}],
        "hizli_bant": [{"t_arrival": 600.0, "mass": 1000.0, "speed": 0.4}],
    }


def make_test_set(cfg: dict, n: int = 20, base_seed: int = 10_000) -> list[dict]:
    """Sabit seed'li test senaryoları. Her öğe: {"name", "seed", "schedule"}."""
    out = []
    for i in range(n):
        seed = base_seed + i
        rng = np.random.default_rng(seed)
        out.append({"name": f"test_{i:02d}", "seed": seed, "schedule": generate_schedule(rng, cfg)})
    return out


def save_scenarios(scenarios: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scenarios, indent=2, ensure_ascii=False), encoding="utf-8")


def load_scenarios(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
