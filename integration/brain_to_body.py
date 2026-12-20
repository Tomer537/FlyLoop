from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from brain.neural_simulator import BANCBrainSimulator
from nervous_system.motor_pathways import (
    LEGS,
    TRIPOD_A,
    build_motor_to_dof_mapping,
)


class BrainToBodyDecoder:
    """
    Декодирует активность мотонейронов и рулевых DN (DNa01/DNa02) BANC v888
    в согласованную триподальную походку с поворотами от зрительного входа.
    """

    def __init__(self, brain: BANCBrainSimulator, actuated_dof_objs: list, neutral_action: np.ndarray, *, physics_dt: float | None = None):
        self.brain = brain
        self.cfg = brain.cfg
        self.neutral_action = neutral_action
        self.dof_mapping = build_motor_to_dof_mapping(actuated_dof_objs)
        self.phase: float = 0.0
        self.physics_dt = physics_dt if physics_dt is not None else brain.dt
        self.steer_bias: float | None = None

    def decode(self, leg_loads: dict[str, float] | None = None, *,
               drive_command: float | None = None, route_turn: float = 0.0
               ) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg

        acts = sorted(self.brain.motor_activation.values(), reverse=True)
        top_mn_act = float(np.mean(acts[:15])) if acts else 0.0
        # The explicit demo drive does not fake neuron activity. In BANC mode
        # only recorded simulated firing drives the gait.
        drive = float(np.clip(top_mn_act * 65.0 if drive_command is None else drive_command, 0.0, 1.35))

        step_freq_hz = 11.0 * drive
        self.phase = (self.phase + 2.0 * np.pi * step_freq_hz * self.physics_dt) % (2.0 * np.pi)

        # Дифференциальное руление от левых и правых рулевых DN (DNa01 / DNa02)
        # Если активнее правые DNa — укорачиваем шаг правой стороны и удлиняем левой (поворот вправо/от препятствия)
        raw_diff = self.brain.right_steer_rate - self.brain.left_steer_rate
        if self.steer_bias is None:
            self.steer_bias = raw_diff
        else:
            # Медленная адаптация базового баланса (~5 секунд)
            self.steer_bias = 0.9995 * self.steer_bias + 0.0005 * raw_diff
            
        steer_diff = float(np.clip(
            (raw_diff - self.steer_bias) * cfg.steering_gain + 0.48 * route_turn,
            -0.50,
            0.50,
        ))
        left_gain = 1.0 + steer_diff
        right_gain = 1.0 - steer_diff

        leg_swing: dict[str, float] = {}
        leg_lift: dict[str, float] = {}

        for leg in LEGS:
            leg_phase = self.phase if leg in TRIPOD_A else (self.phase + np.pi)
            side_gain = left_gain if leg.startswith("L") else right_gain

            load_factor = 1.0
            if leg_loads is not None:
                load = leg_loads.get(leg, 0.0)
                load_factor = float(np.clip(1.08 - 0.02 * load, 0.88, 1.12))

            leg_swing[leg] = drive * side_gain * np.sin(leg_phase) * load_factor

            vert = np.cos(leg_phase)
            leg_lift[leg] = (drive * vert * load_factor) if vert >= 0 else (0.35 * drive * vert)

        deltas = np.zeros_like(self.neutral_action)
        for dof_idx, leg, role, ext_keys, flex_keys in self.dof_mapping:
            ext_act = np.mean([self.brain.motor_activation.get(k, 0.0) for k in ext_keys]) if ext_keys else 0.0
            flex_act = np.mean([self.brain.motor_activation.get(k, 0.0) for k in flex_keys]) if flex_keys else 0.0
            direct_mn = cfg.motor_gain * (ext_act - flex_act)

            cpg_term = 0.0
            swing = leg_swing[leg]
            lift = leg_lift[leg]

            if role == "coxa_roll":
                # Тяга вперёд (+X)
                cpg_term = cfg.cpg_stride_amp * swing
            elif role == "coxa_yaw":
                if "F" in leg:
                    cpg_term = -0.60 * cfg.cpg_stride_amp * swing
                elif "H" in leg:
                    cpg_term = 0.60 * cfg.cpg_stride_amp * swing
                else:
                    cpg_term = 0.18 * cfg.cpg_stride_amp * swing
            elif role == "coxa_pitch":
                cpg_term = 0.14 * cfg.cpg_lift_amp * lift
            elif role == "femur_roll":
                cpg_term = -0.13 * cfg.cpg_lift_amp * lift
            elif role == "femur_pitch":
                cpg_term = cfg.cpg_lift_amp * lift
            elif role == "tibia_pitch":
                cpg_term = -0.80 * cfg.cpg_lift_amp * lift
            elif role == "tarsus_pitch":
                cpg_term = 0.30 * cfg.cpg_lift_amp * lift

            deltas[dof_idx] = direct_mn + cpg_term

        deltas = np.clip(deltas, -cfg.max_delta_rad, cfg.max_delta_rad)
        return self.neutral_action + deltas, deltas