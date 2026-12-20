"""Small, bounded posture reflex for the simulated walking body."""
import math

import mujoco
import numpy as np


class GroundStabilizer:
    """Damp roll/pitch and reduce foot commands as the fly approaches a fall.

    Never injects translation, alters the free-joint pose, or sets yaw. The
    walking decoder's targets remain the only driving signal for the legs.
    """

    def __init__(self, env):
        self.sim = env.sim
        self.root = env.body.thorax_id
        self.model = self.sim.mj_model
        self.neutral = env.body.neutral_action.copy()
        self.target = self.neutral.copy()
        self.legs = [idx for indexes in env.body.leg_dof_indices.values() for idx in indexes]
        self.mass = float(self.model.body_subtreemass[self.root])
        self.feet = set(env.body.tarsus_ids.values())
        self.ground = self.model.geom("ground_plane").id
        self.alpha = -math.expm1(-env.dt / .005)
        self.velocity = np.zeros(6)

    @property
    def upright(self):
        return float(self.sim.mj_data.xmat[self.root, 8])

    @property
    def state(self):
        if self.upright < .35:
            return "fallen"
        if self.upright < .94:
            return "bracing"
        return "walking"

    @property
    def supported_feet(self):
        feet = set()
        for contact in self.sim.mj_data.contact:
            a, b = contact.geom1, contact.geom2
            if a == self.ground or b == self.ground:
                part = int(self.model.geom_bodyid[b if a == self.ground else a])
                if part in self.feet:
                    feet.add(part)
        return len(feet)

    def clear(self):
        self.sim.mj_data.xfrc_applied[self.root] = 0.0

    def apply(self, target):
        data = self.sim.mj_data
        up = data.xmat[self.root].reshape(3, 3)[:, 2]
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY,
                                 self.root, self.velocity, 0)
        # World-space roll and pitch only: allow freely commanded turns.
        restore = np.array((up[1], -up[0]))
        angular = self.velocity[:2]
        # A small ordinary sway needs no torque. React to increasing tilt
        # or a fast roll before the body reaches a steep angle.
        urgency = np.linalg.norm(restore) + .014 * np.linalg.norm(angular)
        assist = float(np.clip((urgency - .07) / .23, 0.0, 1.0))
        torque = self.mass * assist * np.clip(
            4800.0 * restore - 115.0 * angular, -2400.0, 2400.0)
        wrench = data.xfrc_applied[self.root]
        wrench[:] = 0.0
        wrench[3:5] = torque

        # A tipped body should favor its standing posture, not a longer stride.
        # Apply the same multiplier to all offsets so signal ordering and signs
        # are preserved. Filter leg commands, not the measured neural activity.
        vertical = float(up[2])
        scale = (np.clip((vertical - .75) / .20, .15, 1.0)
                 * np.clip((vertical - .35) / .20, 0.0, 1.0))
        out = target.copy()
        self.target[self.legs] += self.alpha * (target[self.legs] - self.target[self.legs])
        out[self.legs] = self.neutral[self.legs] + scale * (
            self.target[self.legs] - self.neutral[self.legs])
        return out
