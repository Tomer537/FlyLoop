"""Headless regression tests using the real FlyGym/MuJoCo model."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from body.fly_model import FlyBody
from environment.world import FlyWorld, Pillar
from integration.brain_to_body import BrainToBodyDecoder
from integration.flight_control import FlightController, body_targets, plan_path
from configs.sim_config import SimConfig
from types import SimpleNamespace


class MotionTests(unittest.TestCase):
    def make_world(self, obstacles=()):
        world = FlyWorld(FlyBody(vision=False), obstacles=obstacles)
        self.addCleanup(world.close)
        return world

    def test_all_legs_and_active_body_segments(self):
        world = self.make_world()
        body = world.body
        self.assertEqual(len(body.leg_dof_indices), 6)
        self.assertTrue(all(len(v) == 7 for v in body.leg_dof_indices.values()))
        self.assertEqual(len(body.actuated_dofs), 78)
        self.assertEqual(sum("wing" in name for name, _ in body.extra_dofs.values()), 6)
        self.assertTrue(all(any(part in name for name, _ in body.extra_dofs.values())
                            for part in ("head", "abdomen", "pedicel", "haltere")))
        world.step(body_targets(body, body.neutral_action, .0123, turn=.4, airborne=.7))
        self.assertTrue(np.isfinite(world.sim.mj_data.qpos).all())

    def test_explicit_gait_commands_each_active_leg_coordinate(self):
        world = self.make_world()
        body = world.body
        stub = SimpleNamespace(cfg=SimConfig(), dt=world.dt, motor_activation={},
                               left_steer_rate=0., right_steer_rate=0.)
        gait = BrainToBodyDecoder(stub, body.actuated_dof_objs, body.neutral_action)
        shifts = np.array([gait.decode(drive_command=.78, route_turn=.2)[1] for _ in range(400)])
        active_legs = [i for indices in body.leg_dof_indices.values() for i in indices]
        self.assertTrue(np.all(np.ptp(shifts[:, active_legs], axis=0) > .005))

    def test_path_detours_around_a_blocked_line(self):
        obstacle = Pillar("test_column", 5, 0)
        points = plan_path((0, 0), (11, 0), (obstacle,))
        self.assertGreater(len(points), 1)
        previous = np.asarray((0, 0))
        centre = np.asarray((5, 0))
        for point in points:
            delta = point - previous
            part = np.clip(np.dot(centre - previous, delta) / np.dot(delta, delta), 0, 1)
            self.assertGreaterEqual(np.linalg.norm(previous + part * delta - centre), 2.7 - 1e-8)
            previous = point

    def test_physical_takeoff_obstacle_detour_and_landing(self):
        world = self.make_world((Pillar("test_column", 5, 0),))
        world.warmup(600)
        pilot = FlightController(world, goal=(11, 0))
        self.addCleanup(pilot.clear)
        wings = [idx for idx, (name, _) in world.body.extra_dofs.items() if "wing" in name]
        lows, highs = np.full(6, np.inf), np.full(6, -np.inf)
        phases, peak, hits = set(), -math.inf, 0
        for index in range(round(4.0 / world.dt)):
            phase = pilot.step()
            phases.add(phase)
            z = float(world.sim.mj_data.xpos[pilot.root, 2])
            peak = max(peak, z)
            hits += world.obstacle_contact()
            if index % 20 == 0:
                actual = world.sim.get_joint_angles(world.body.name)[world.body.actuated_idx[wings]]
                lows, highs = np.minimum(lows, actual), np.maximum(highs, actual)
            if phase == "landed":
                break
        final = world.sim.mj_data.xpos[pilot.root]
        self.assertTrue({"takeoff", "cruise", "landing", "landed"} <= phases)
        self.assertGreater(peak - pilot.start[2], 2.5)
        self.assertTrue(np.all(highs - lows > .02))
        self.assertLess(np.linalg.norm(final[:2] - (11, 0)), .5)
        self.assertLess(final[2], pilot.start[2] + .3)
        self.assertEqual(hits, 0)
        self.assertTrue(np.all(world.sim.mj_data.xfrc_applied[pilot.root] == 0))


if __name__ == "__main__":
    unittest.main()
