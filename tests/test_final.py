"""Final ortamı: vardiya planı, gerekli bölge maskesi, gözlem, PID + mola kuralı."""
import numpy as np
from gymnasium.utils.env_checker import check_env

from furnace_rl.baselines.pid import PIDPolicy, PIDSetbackPolicy
from furnace_rl.config import load_env_config
from furnace_rl.envs.furnace_env import FurnaceEnv
from furnace_rl.envs.scenarios import generate_shift
from furnace_rl.evaluate import run_episode
from furnace_rl.metrics import episode_metrics

CFG = load_env_config("configs/env_final.yaml")
# 2 saatlik kısa vardiya: 0-40 dk üretim, 40-100 dk mola, 100-120 dk üretim
PLAN = {"batches": [{"t_arrival": 300.0, "mass": 1000.0, "speed": 0.3}],
        "windows": [[0.0, 2400.0], [6000.0, 7200.0]], "T_init": None}


def short_env():
    return FurnaceEnv({**CFG, "episode_steps": 240})


def test_check_env_final():
    check_env(FurnaceEnv(CFG), skip_render_check=True)


def test_shift_has_break_and_no_batches_outside_windows():
    for seed in range(20):
        sc = generate_shift(np.random.default_rng(seed), CFG)
        off = sum(1 for _ in sc["windows"])
        assert off >= 2                                   # mola en az iki üretim aralığı yaratır
        for b in sc["batches"]:
            assert any(a <= b["t_arrival"] < e for a, e in sc["windows"])


def test_cold_start_begins_cold_and_production_later():
    cold = [generate_shift(np.random.default_rng(s), CFG) for s in range(200)]
    cold = [c for c in cold if c["T_init"] is not None]
    assert cold and all(c["windows"][0][0] == CFG["schedule"]["cold_prod_start_min"] * 60 for c in cold)
    env = FurnaceEnv(CFG)
    env.reset(seed=0, options={"scenario": cold[0]})
    assert env.T.max() < 300 and env.time_to_prod() > 0


def test_tracking_penalty_off_when_zone_not_needed():
    env = short_env()
    obs, info = env.reset(seed=0, options={"scenario": PLAN})
    needs = []
    for _ in range(240):
        obs, r, term, trunc, info = env.step(np.zeros(3, np.float32))
        needs.append(info["need"].copy())
    needs = np.array(needs)
    assert needs[:70].min() == 1.0 and needs[205:239].min() == 1.0     # üretimde hepsi gerekli
    assert needs[150:190].sum() < needs.size and needs[175, 0] == 0.0  # molada parti çıkınca bölgeler serbest
    assert needs[239].max() == 0.0                                      # vardiya bitti


def test_setback_saves_idle_energy_vs_pid():
    """Uzun boşlukta (yaklaşık 3 saat) kapatıp yeniden ısıtmak, hedefte tutmaktan ucuzdur."""
    env = FurnaceEnv({**CFG, "episode_steps": 480})
    plan = {**PLAN, "windows": [[0.0, 2400.0], [13200.0, 14400.0]]}
    pid = run_episode(env, PIDPolicy.from_yaml(env, "configs/pid.yaml"), plan, 0)
    sb = run_episode(env, PIDSetbackPolicy.from_yaml(env, "configs/pid.yaml", margin_min=10), plan, 0)
    m_pid, m_sb = episode_metrics(pid, env.dt), episode_metrics(sb, env.dt)
    assert m_sb["energy_idle_kwh"] < m_pid["energy_idle_kwh"]


def test_pid_heats_from_cold_start():
    env = FurnaceEnv(CFG)
    plan = {"batches": [], "windows": [[9000.0, 28800.0]], "T_init": 100.0}
    tr = run_episode(env, PIDPolicy.from_yaml(env, "configs/pid.yaml"), plan, 0)
    assert np.all(np.abs(tr["T_true"][400] - tr["T_ref"][400]) < 15)   # 200. dakikada hedefte
