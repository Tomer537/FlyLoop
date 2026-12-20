import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class SimConfig:
    # Пути
    brain_path: str = os.environ.get(
        "FLY_AND_HIGH_BRAIN_PATH",
        str(PROJECT_ROOT / "data" / "processed" / "banc_v888_brain_official.pt"),
    )
    device: str | None = None

    # Шаг времени (0.15 мс — полностью устойчивые контакты без прыжков)
    physics_dt: float = 0.00015
    brain_substeps: int = 1
    vision_every: int = 40           # опрос глаз каждые 6 мс -> не тормозит OpenGL
    target_fps: float = 60.0
    realtime_cap: bool = False       # работаем на максимальной скорости железа

    # Биофизика нейросети LIF + спайковая адаптация (SFA)
    w_scale: float = 1.35
    v_rest: float = -52.0
    v_thresh: float = -45.0
    v_reset: float = -52.0
    tau_m: float = 0.020
    tau_syn: float = 0.005
    t_refrac: float = 0.0020
    tau_muscle: float = 0.022

    # Медленный ток адаптации
    tau_adapt: float = 0.055
    b_adapt: float = 8.0

    # Фоновый шум и сенсорные коэффициенты
    bg_noise_std: float = 3.5
    bg_noise_mean: float = 3.2
    gain_angle: float = 150.0
    gain_velocity: float = 55.0
    gain_strain: float = 45.0
    gain_vision: float = 220.0

    # Нисходящее управление
    dn_prefixes: tuple[str, ...] = ("DNp09", "pIP9", "DNg02", "DNb01", "P9")
    steering_dns: tuple[str, ...] = ("DNa01", "DNa02", "DNb02")
    dn_current: float = 380.0
    dn_start_step: int = 120

    # Моторика и физика устойчивой быстрой походки
    kp_actuator: float = 60.0
    motor_gain: float = 2.4
    cpg_stride_amp: float = 0.46
    cpg_lift_amp: float = 0.48
    steering_gain: float = 14.0
    max_delta_rad: float = 0.68
    warmup_steps: int = 150

    @property
    def render_every(self) -> int:
        return max(1, round(1.0 / (self.target_fps * self.physics_dt)))
