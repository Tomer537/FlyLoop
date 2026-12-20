"""Focused layout, blocked launch and clearance-recovery regressions."""
from pathlib import Path
import math
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from environment.world import Pillar
from integration.flight_control import plan_path
from integration.habitat import HabitatController, HabitatScene, plan_ground_route
from integration.habitat_policy import HabitatPolicy


class HabitatEdgeTests(unittest.TestCase):
    def test_seed_repeats_layout_and_default_route_is_clear(self):
        for seed in range(10):
            scene = HabitatScene.from_seed(seed)
            self.assertEqual(scene, HabitatScene.from_seed(seed))
            self.assertEqual(tuple(plan_path((.59, 0), scene.food, scene.obstacles)[-1]), scene.food)
        self.assertNotEqual(HabitatScene.from_seed(7), HabitatScene.from_seed(8))
        for bad in ((1,), (2, 4, 6), (math.nan, 0)):
            with self.assertRaises(ValueError):
                HabitatScene.from_seed(7, food=bad)
        with self.assertRaises(ValueError):
            HabitatScene.from_seed(7, threat_delay=math.nan)

    def test_retreat_first_waypoint_increases_clearance_and_leads_to_goal(self):
        obstacle = Pillar("one_pole", 0., 0.)
        start, goal = np.asarray((2.25, 0.)), np.asarray((5., 5.))
        with self.assertRaises(ValueError):
            plan_path(start, goal, (obstacle,))
        route = plan_ground_route(start, goal, (obstacle,))
        self.assertIsNotNone(route)
        np.testing.assert_array_equal(route[-1], goal)
        delta = route[0] - start
        self.assertGreaterEqual(float(start @ delta), 0.)
        self.assertGreaterEqual(float(np.linalg.norm(route[0])), .55 + 2.15 + .35 - 1e-8)
        np.testing.assert_array_equal(route, plan_ground_route(start, goal, (obstacle,)))
        self.assertIsNone(plan_ground_route((.2, 0.), goal, (obstacle,)))
        self.assertIsNone(plan_ground_route((4., 0.), (.2, 0.), (obstacle,)))

    def test_failed_escape_is_consumed_until_stimulus_releases(self):
        policy = HabitatPolicy(.1)
        self.assertEqual(policy.step(food_distance=8, threat_distance=1), "escape")
        policy.cancel_escape()
        self.assertEqual([policy.step(food_distance=8, threat_distance=1)
                          for _ in range(12)], ["seek"] * 12)
        self.assertEqual(policy.step(food_distance=8, threat_distance=None), "seek")
        self.assertEqual(policy.step(food_distance=8, threat_distance=1), "escape")


    def test_controller_attempts_blocked_flight_only_once_per_pulse(self):
        controller = HabitatController.__new__(HabitatController)
        controller.data = SimpleNamespace(time=0., xpos=np.zeros((1, 3)),
                                          mocap_pos=np.zeros((1, 3)))
        controller.root = controller.threat_marker = 0
        controller.started = controller.pulse_at = 0.
        controller.pulse_origin = np.array((1., 0.))
        controller.food = np.array((8., 0.))
        controller.scene = SimpleNamespace(threat_delay=None)
        controller.policy = HabitatPolicy(.1)
        controller.min_food_distance = math.inf
        controller.route = None
        controller.pilot = None
        controller._record = Mock()
        controller._walk = Mock()
        controller._escape_pilot = Mock(return_value=None)
        self.assertEqual(controller.step(), "escape_blocked")
        for tick in range(1, 6):
            controller.data.time = .1 * tick
            self.assertEqual(controller.step(), "route_blocked")
        self.assertEqual(controller._escape_pilot.call_count, 1)


if __name__ == "__main__":
    unittest.main()
