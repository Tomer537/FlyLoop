"""Tests for the default launcher and Linux display selection."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.sim_config import PROJECT_ROOT
from main import argument_parser, configure_display


class EntrypointTests(unittest.TestCase):
    def config(self, *args):
        return argument_parser().parse_args(args)

    def test_default_is_habitat_and_walk_stays_explicit(self):
        self.assertEqual(self.config().mode, "habitat")
        self.assertEqual(self.config("--mode", "walk").mode, "walk")
        self.assertTrue((PROJECT_ROOT / "main.py").is_file())

    def test_automatic_xwayland(self):
        env = {"WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0", "XDG_SESSION_TYPE": "wayland"}
        configure_display(self.config(), env, "linux")
        self.assertEqual(env["XDG_SESSION_TYPE"], "x11")

    def test_native_leaves_wayland_unchanged(self):
        env = {"WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0", "XDG_SESSION_TYPE": "wayland"}
        configure_display(self.config("--window-backend", "native"), env, "linux")
        self.assertEqual(env["XDG_SESSION_TYPE"], "wayland")

    def test_wayland_only_does_not_force_x11(self):
        env = {"WAYLAND_DISPLAY": "wayland-0", "XDG_SESSION_TYPE": "wayland"}
        configure_display(self.config(), env, "linux")
        self.assertEqual(env["XDG_SESSION_TYPE"], "wayland")
        with self.assertRaisesRegex(ValueError, "X11/XWayland"):
            configure_display(self.config("--window-backend", "x11"), env, "linux")

    def test_missing_display_has_actionable_error(self):
        configure_display(self.config("--headless"), {}, "linux")
        with self.assertRaisesRegex(ValueError, "--headless"):
            configure_display(self.config(), {}, "linux")


if __name__ == "__main__":
    unittest.main()
