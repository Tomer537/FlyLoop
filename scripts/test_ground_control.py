"""Regression for grounded stabilization under an aggressive neural-like command stream."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.spatial.transform import Rotation

from body.fly_model import FlyBody
from configs.sim_config import SimConfig
from environment.world import FlyWorld
from integration.brain_to_body import BrainToBodyDecoder
from integration.ground_control import GroundStabilizer


class GroundControlTests(unittest.TestCase):
    def make_world(self):
        cfg = SimConfig()
        world = FlyWorld(FlyBody(kp=cfg.kp_actuator, vision=False),
                         timestep=cfg.physics_dt, obstacles=())
        self.addCleanup(world.close)
        world.warmup(600)
        reflex = GroundStabilizer(world)
        self.addCleanup(reflex.clear)
        return cfg, world, reflex

    def test_stressed_walk_keeps_support_and_motion(self):
        cfg, world, reflex = self.make_world()
        stub = SimpleNamespace(cfg=cfg, dt=world.dt, motor_activation={},
                               left_steer_rate=0., right_steer_rate=0.)
        body = world.body
        decoder = BrainToBodyDecoder(stub, body.actuated_dof_objs, body.neutral_action)
        keys = sorted({key for _, _, _, ext, flex in decoder.dof_mapping for key in (*ext, *flex)})
        rng = np.random.default_rng(128)
        data = world.sim.mj_data
        start = data.xpos[reflex.root, :2].copy()
        uprights, support = [], []
        for i in range(round(1.7 / world.dt)):
            if i % 36 == 0:
                stub.motor_activation = dict(zip(keys, .5 * rng.beta(.8, 2, size=len(keys))))
                stub.right_steer_rate = .18 * np.sin(i * world.dt * 3)
            action, _ = decoder.decode()
            world.step(reflex.apply(action))
            if i % 60 == 0:
                uprights.append(reflex.upright)
                support.append(reflex.supported_feet)
        self.assertGreater(min(uprights), .70)
        self.assertGreater(np.mean(uprights[-40:]), .90)
        self.assertLess(np.mean(np.asarray(support) == 0), .20)
        self.assertGreater(np.linalg.norm(data.xpos[reflex.root, :2] - start), 2.0)
        self.assertTrue(np.all(data.xfrc_applied[reflex.root, [0, 1, 2, 5]] == 0))

    def test_fallen_state_suspends_gait_without_teleporting(self):
        _, world, reflex = self.make_world()
        data = world.sim.mj_data
        model = world.sim.mj_model
        free = np.flatnonzero(model.jnt_bodyid == reflex.root)[0]
        address = model.jnt_qposadr[free]
        data.qpos[address + 3:address + 7] = Rotation.from_euler("x", 170, degrees=True).as_quat(
            scalar_first=True)
        world.sim.forward()
        before = data.qpos.copy()
        demand = reflex.neutral + .5
        conditioned = reflex.apply(demand)
        self.assertEqual(reflex.state, "fallen")
        self.assertTrue(np.array_equal(before, data.qpos))
        self.assertTrue(np.all(conditioned[reflex.legs] == reflex.neutral[reflex.legs]))
        reflex.clear()
        self.assertTrue(np.all(data.xfrc_applied[reflex.root] == 0))


if __name__ == "__main__":
    unittest.main()
