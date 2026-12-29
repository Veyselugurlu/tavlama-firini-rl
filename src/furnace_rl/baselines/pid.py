"""Bölge başına ayrık PID baseline (docs/04_deney_ve_degerlendirme.md §2).

- Türev ölçüm üzerinden ve alçak geçiren filtreyle alınır (set-point kick ve gürültüye karşı).
- Anti-windup: çıkış doymuşken hata doymayı derinleştiriyorsa integral durdurulur.
- Bumpless başlangıç: ilk çağrıda integral, çıkış ortamın mevcut gücüne eşit olacak şekilde kurulur.
"""

from __future__ import annotations

import numpy as np

from furnace_rl.config import load_yaml


class PIDController:
    def __init__(self, kp, ti, td, dt: float, n: int, d_filter: float = 0.2):
        self.kp = np.broadcast_to(np.asarray(kp, float), (n,)).copy()
        self.ti = np.broadcast_to(np.asarray(ti, float), (n,)).copy()   # integral süresi [s]
        self.td = np.broadcast_to(np.asarray(td, float), (n,)).copy()   # türev süresi [s]
        self.dt = dt
        self.n = n
        self.d_filter = d_filter
        self.reset()

    def reset(self):
        self.integral = None          # Ki·∫e katkısı (çıkış birimi)
        self.prev_meas = None
        self.deriv = np.zeros(self.n)

    def __call__(self, error: np.ndarray, meas: np.ndarray, u_init: np.ndarray, i_sat=None) -> np.ndarray:
        p = self.kp * error
        if self.prev_meas is None:
            self.prev_meas = meas.copy()
        raw = -(meas - self.prev_meas) / self.dt
        self.deriv += self.d_filter * (raw - self.deriv)
        self.prev_meas = meas.copy()
        d = self.kp * self.td * self.deriv

        if self.integral is None:
            self.integral = np.asarray(u_init, float) - p - d
            if i_sat is not None:
                # Başlangıçta çıkış doyumdaysa (ör. soğuk fırın) yumuşak başlangıç integrali kilitler;
                # o bölgelerde integral denge gücünden başlar. Vize ortamında başlangıç hatası küçük, etkisiz.
                self.integral = np.where(p + d > 1.0, np.asarray(i_sat, float), self.integral)

        ki = np.where(self.ti > 0, self.kp / np.maximum(self.ti, 1e-9), 0.0)
        candidate = self.integral + ki * error * self.dt
        u_unsat = p + candidate + d
        winding = ((u_unsat > 1.0) & (error > 0)) | ((u_unsat < 0.0) & (error < 0))
        self.integral = np.where(winding, self.integral, candidate)
        return np.clip(p + self.integral + d, 0.0, 1.0)


class PIDPolicy:
    """RL politikalarıyla aynı `predict` imzası: değerlendirme kodu hepsi için ortak."""

    def __init__(self, env, kp=0.02, ti=600.0, td=0.0, d_filter: float = 0.2):
        base = env.unwrapped
        self.env = base
        self.slices = base.obs_slices
        self.err_scale = base.cfg["obs"]["T_err_scale"]
        self.ctrl = PIDController(kp, ti, td, base.dt, base.n, d_filter)

    @classmethod
    def from_yaml(cls, env, path):
        return cls(env, **load_yaml(path))

    def reset(self):
        self.ctrl.reset()

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        obs = np.asarray(obs, float)
        meas = obs[self.slices["T_err"]] * self.err_scale      # T_meas − T_ref [°C]
        u_prev = obs[self.slices["u_prev"]]
        u = self.ctrl(-meas, meas, u_init=u_prev, i_sat=self.env.steady_state_power())
        return self.env.power_to_action(u, u_prev), None


class PIDSetbackPolicy(PIDPolicy):
    """PID + basit mola kuralı (final karşılaştırması): bölge gerekli değilken ısıtıcıyı kapatır, üretim
    başlamadan önce yeniden ısıtır. Isıtmaya başlama anı, bölgenin tam güçteki ısınma hızından tahmin edilir:
        kalan süre ≤ margin_min + (T_ref − T) / ısınma_hızı
    Arxiv 1910.07501'deki en iyi açık çevrim kontrolün (önce kapalı, sonra tam güç) kural tabanlı karşılığı.
    Kapalıyken PID integrali dondurulur; dönüşte hedefe yaklaşınca denge gücünden devam eder."""

    def __init__(self, env, margin_min: float = 10.0, **pid_kw):
        super().__init__(env, **pid_kw)
        base = self.env
        if "need" not in base.obs_slices:
            raise ValueError("PIDSetbackPolicy final ortamı (schedule.enabled) ister")
        self.margin = margin_min * 60.0
        self.horizon = base.cfg["schedule"]["horizon_min"] * 60.0
        loss = base.h * (base.T_ref - base.cfg["T_amb"])
        self.rate = np.maximum(base.P_max - loss, 1.0) / base.C            # tam güçte ısınma [°C/s]
        self.reset()

    @classmethod
    def from_yaml(cls, env, path, margin_min: float = 10.0):
        return cls(env, margin_min=margin_min, **load_yaml(path))

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        obs = np.asarray(obs, float)
        s = self.slices
        meas = obs[s["T_err"]] * self.err_scale
        u_prev = obs[s["u_prev"]]
        need = obs[s["need"]] > 0.5
        t_prod = obs[s["t_to_prod"]][0] * self.horizon                       # ufkun ötesi ≥ horizon
        lead = self.margin + np.maximum(-meas, 0.0) / self.rate
        off = ~need & (t_prod > lead)
        u_ss = self.env.steady_state_power()
        u = self.ctrl(-meas, meas, u_init=u_prev, i_sat=u_ss)
        if off.any():
            # kapalı bölgede integral hedefin denge gücünde tutulur: dönüşte oradan devam eder
            self.ctrl.integral = np.where(off, u_ss, self.ctrl.integral)
            u = np.where(off, 0.0, u)
        return self.env.power_to_action(u, u_prev), None
