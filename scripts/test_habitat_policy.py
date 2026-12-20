"""Pure behavior regression, without FlyGym, renderer or connectome data."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from integration.habitat_policy import HabitatPolicy


class HabitatPolicyTests(unittest.TestCase):
    def make_policy(self):
        return HabitatPolicy(.1, food_radius=1, threat_radius=2,
                             feed_seconds=.3, groom_seconds=.2, launch_timeout=.4)

    def test_seek_feed_groom_rest_and_seek_again(self):
        p = self.make_policy()
        self.assertEqual(p.step(food_distance=8), "seek")
        self.assertEqual([p.step(food_distance=.6) for _ in range(7)],
                         ["feed", "feed", "feed", "groom", "groom", "rest", "rest"])
        self.assertEqual(p.step(food_distance=2), "seek")
        self.assertEqual(p.step(food_distance=.6), "feed")

    def test_threat_preemption_and_rearming(self):
        p = self.make_policy()
        self.assertEqual(p.step(food_distance=.5), "feed")
        self.assertEqual(p.step(food_distance=.5, threat_distance=1.5), "escape")
        self.assertEqual(p.step(food_distance=4, threat_distance=1.5, airborne=True), "escape")
        self.assertEqual(p.step(food_distance=4, threat_distance=1.5, airborne=False), "seek")
        for threat in (1.8, 2.4, 1.95, 2.2, 1.1):
            self.assertEqual(p.step(food_distance=4, threat_distance=threat), "seek")
        self.assertEqual(p.step(food_distance=4, threat_distance=2.6), "seek")
        self.assertEqual(p.step(food_distance=4, threat_distance=1.5), "escape")

    def test_launch_timeout_does_not_loop_for_held_stimulus(self):
        p = self.make_policy()
        self.assertEqual([p.step(food_distance=4, threat_distance=1.5) for _ in range(8)],
                         ["escape", "escape", "escape", "escape", "seek", "seek", "seek", "seek"])

    def test_midflight_pulse_is_not_queued_after_landing(self):
        p = self.make_policy()
        seq = [(1.0, False), (math.inf, True), (.5, True), (.5, False)]
        self.assertEqual([p.step(food_distance=4, threat_distance=d, airborne=a)
                          for d, a in seq], ["escape", "escape", "escape", "seek"])

    def test_identical_replays_and_invalid_inputs(self):
        def replay():
            p = self.make_policy()
            return [p.step(food_distance=d, threat_distance=t, airborne=a) for d, t, a in
                    [(3, None, False)] * 4 + [(.4, None, False)] * 8 +
                    [(2, 1, False), (3, None, True), (2, None, False)]]
        self.assertEqual(replay(), replay())
        with self.assertRaises(ValueError):
            HabitatPolicy(0)
        with self.assertRaises(ValueError):
            self.make_policy().step(food_distance=math.nan)


if __name__ == "__main__":
    unittest.main()
