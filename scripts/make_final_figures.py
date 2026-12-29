"""Final makalesi ve README için grafikler (results/figures/final_*.png).

Kullanım: python scripts/make_final_figures.py
Girdi: results/eval/final_* (evaluate.py çıktıları) ve results/models/td3*/evaluations.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from furnace_rl.evaluate import load_traj

EVAL = Path("results/eval")
MODELS = Path("results/models")
OUT = Path("results/figures")

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"PID": "#257de0", "PID+mola": "#84b9f3", "Q-tablosu": "#00b894",
     "TD3 1. tur": "#f8b48f", "TD3 2. tur": "#f47230", "TD3 3. tur": "#b04a14"}
RUNS = {"PID": ["final_pid"], "PID+mola": ["final_pid_setback"],
        "Q-tablosu": [f"final_q_s{s}" for s in range(3)],
        "TD3 1. tur": [f"final_td3_s{s}" for s in range(3)],
        "TD3 2. tur": [f"final_td3r2_s{s}" for s in range(3)],
        "TD3 3. tur": [f"final_td3r3_s{s}" for s in range(3)]}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def seed_means(names: list[str], col: str) -> np.ndarray:
    return np.array([pd.read_csv(EVAL / n / "metrics.csv")[col].mean() for n in names])


def fig_bars(paper=False):
    metrics = [("rmse", "Sapma, RMSE [°C]"), ("max_drop", "En büyük düşüş [°C]"),
               ("overshoot", "Hedefi aşma [°C]"), ("ready_err", "Üretim başında sapma [°C]"),
               ("energy_idle_kwh", "Boşta enerji [kWh]"), ("energy_kwh", "Toplam enerji [kWh]")]
    fig, axes = plt.subplots(3, 2, figsize=(3.45, 5.0)) if paper else plt.subplots(2, 3, figsize=(7.2, 4.4))
    labels = list(RUNS)
    x = np.arange(len(labels))
    for ax, (col, title) in zip(axes.flat, metrics):
        vals = [seed_means(RUNS[k], col) for k in labels]
        mean = [v.mean() for v in vals]
        std = [v.std() if len(v) > 1 else 0 for v in vals]
        ax.bar(x, mean, width=0.72, color=[C[k] for k in labels], edgecolor="white", linewidth=1,
               yerr=std, error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 2})
        ax.set_title(title, fontsize=7.5 if paper else 8.5, color=INK, loc="left")
        ticks = ["PID", "P+M", "Q", "T1", "T2", "T3"] if paper else ["PID", "PID+\nmola", "Q", "TD3\n1", "TD3\n2", "TD3\n3"]
        ax.set_xticks(x, ticks, fontsize=7)
        if paper and col == "ready_err":
            ax.set_title("Hazırlık hatası [°C]", fontsize=7.5, color=INK, loc="left")
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        if col in ("energy_kwh", "energy_idle_kwh"):
            lo = min(m - s for m, s in zip(mean, std))
            ax.set_ylim(lo * 0.97, max(m + s for m, s in zip(mean, std)) * 1.01)
    if not paper:
        fig.text(0.01, 0.005, "20 test vardiyası; çubuk = seed ortalaması, çizgi = seed'ler arası std (Q ve TD3: 3 seed)",
                 fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / ("makale_karsilastirma.png" if paper else "final_karsilastirma.png"))
    plt.close(fig)


def fig_learning(paper=False):
    rounds = {"TD3 1. tur": "td3_seed", "TD3 2. tur": "td3r2_seed", "TD3 3. tur": "td3r3_seed"}
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.0), sharex=True) if paper else plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
    for label, prefix in rounds.items():
        dfs = [pd.read_csv(MODELS / f"{prefix}{s}" / "evaluations.csv") for s in range(3)]
        step = dfs[0]["step"].to_numpy() / 1000
        for ax, col in zip(axes, ["rmse", "ready_err"]):
            arr = np.vstack([d[col].to_numpy() for d in dfs])
            med = np.median(arr, axis=0)
            ax.plot(step, med, color=C[label], linewidth=2, label=label)
    for ax, col, ref, title in [(axes[0], "rmse", 20.3, "Doğrulama sapması, RMSE [°C]"),
                                (axes[1], "ready_err", 4.5, "Üretim başında sapma [°C]")]:
        ax.axhline(ref, color=C["PID"], linestyle="--", linewidth=1.2)
        ax.text(600, ref, " PID", color=INK2, va="bottom", ha="right", fontsize=7)
        ax.set_title(title, fontsize=7.5 if paper else 8.5, color=INK, loc="left")
        ax.set_xlabel("Eğitim adımı [bin]")
        ax.set_ylim(0, 70)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    axes[0].legend(frameon=False, fontsize=7)
    if not paper:
        fig.text(0.01, 0.005, "5 doğrulama vardiyası; çizgi = 3 seed'in medyanı",
                 fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / ("makale_ogrenme.png" if paper else "final_ogrenme.png"))
    plt.close(fig)


def fig_trajectory(name="test_12", zone=0, paper=False):
    sc = {s["name"]: s for s in json.loads(Path("configs/final_test_scenarios.json").read_text(encoding="utf-8"))}[name]
    pid = load_traj(EVAL / "final_pid" / "trajs" / f"{name}.npz")
    td3 = load_traj(EVAL / "final_td3r2_s1" / "trajs" / f"{name}.npz")
    t = pid["t"] / 3600
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 3.6) if paper else (7.2, 3.8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    off = ~pid["producing"].astype(bool)
    for ax in (a1, a2):
        edges = np.flatnonzero(np.diff(np.r_[0, off.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            ax.axvspan(t[s], t[min(e, len(t) - 1)], color="#f2f2f2", linewidth=0)
    a1.plot(t, pid["T_ref"][:, zone], color=INK2, linestyle="--", linewidth=1, label="Hedef")
    a1.plot(t, pid["T_true"][:, zone], color=C["PID"], linewidth=1.6, label="PID")
    a1.plot(t, td3["T_true"][:, zone], color=C["TD3 2. tur"], linewidth=1.6, label="TD3 (2. tur, seed 1)")
    a1.set_ylabel("1. bölge [°C]" if paper else "1. bölge sıcaklığı [°C]")
    a1.set_ylim(550, 900)
    a1.legend(frameon=False, fontsize=6 if paper else 7, loc="upper right", ncol=1 if paper else 3)
    a2.plot(t, pid["u_eff"][:, zone], color=C["PID"], linewidth=1.2)
    a2.plot(t, td3["u_eff"][:, zone], color=C["TD3 2. tur"], linewidth=1.2)
    a2.set_ylabel("Isıtıcı gücü")
    a2.set_xlabel("Vardiya saati [h]")
    a2.set_ylim(0, 1.05)
    for ax in (a1, a2):
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    arr = [b["t_arrival"] / 3600 for b in sc["schedule"]["batches"]]
    a1.plot(arr, [560] * len(arr), "|", color=INK2, markersize=6)
    if not paper:
        a1.text(0.13, 0.06, "| parti girişi   gri alan: üretim yok (soğuk başlangıç, mola, boş bekleme)",
                transform=a1.transAxes, fontsize=6.5, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / ("makale_vardiya.png" if paper else "final_vardiya.png"))
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_bars()
    fig_learning()
    fig_trajectory()
    plt.rcParams.update({"font.size": 7})
    fig_bars(True)
    fig_learning(True)
    fig_trajectory(paper=True)
    print("tamam")
