"""Integration checks with real FlyGym physics (no viewer or BANC data)."""
import contextlib
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from integration.habitat import HabitatScene
from main import argument_parser, run


class HabitatTests(unittest.TestCase):
    def simulate(self, *args):
        arguments = argument_parser().parse_args(["--mode", "habitat", "--headless", *args])
        with contextlib.redirect_stdout(io.StringIO()):
            return run(arguments)

    def test_seed_controls_scene_but_repeats(self):
        self.assertEqual(HabitatScene.from_seed(7), HabitatScene.from_seed(7))
        self.assertNotEqual(HabitatScene.from_seed(7).food, HabitatScene.from_seed(8).food)

    def test_food_without_threat(self):
        result = self.simulate("--seconds", "6", "--seed", "8", "--no-threat",
                               "--food", "8.5", "-4")
        states = [item[0] for item in result["events"]]
        self.assertEqual(states[:4], ["seek", "feed", "groom", "rest"])
        self.assertLess(result["min_food_distance"], 1.7)
        self.assertLess(result["final_xyz"][1], -2.0)
        self.assertEqual(result["escape_landings"], 0)
        self.assertEqual(result["obstacle_contact_steps"], 0)

    def test_stimulus_provokes_takeoff_and_landing(self):
        result = self.simulate("--seconds", "12", "--seed", "7")
        states = [item[0] for item in result["events"]]
        self.assertIn("feed", states)
        self.assertIn("escape_takeoff", states)
        self.assertIn("landed", states)
        self.assertEqual(result["escape_landings"], 1)
        self.assertEqual(result["obstacle_contact_steps"], 0)


if __name__ == "__main__":
    unittest.main()
