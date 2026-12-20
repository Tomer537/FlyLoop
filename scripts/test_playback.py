"""Regression checks for viewer updates on fast and slow hosts."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import play_in_viewer


class PlaybackTests(unittest.TestCase):
    def run_clock(self, step_cost, total_steps, rate=1.):
        now = 0.
        frames, steps = [], []

        class FakeViewer:
            def is_running(self):
                return True

            def sync(self, *, state_only):
                self.only_state = state_only
                frames.append((now, len(steps)))

        def advance(delay):
            nonlocal now
            now += delay

        def step(index):
            steps.append(index)
            advance(step_cost)

        result = play_in_viewer(FakeViewer(), step, dt=.00015, fps=60,
                                max_steps=total_steps, rate=rate, clock=lambda: now,
                                sleep=advance)
        self.assertEqual(result, total_steps)
        self.assertEqual(steps, list(range(total_steps)))
        return now, frames

    def test_fast_machine_does_not_run_on_fast_forward(self):
        elapsed, frames = self.run_clock(.00003, 1000)
        self.assertGreaterEqual(elapsed, .15)
        self.assertLess(elapsed, .19)
        self.assertEqual(frames[0], (0., 0))
        self.assertEqual(frames[-1][1], 1000)

    def test_slow_motion_keeps_physics_steps_and_sends_more_poses(self):
        normal, fast_frames = self.run_clock(.00003, 222)
        slow, slow_frames = self.run_clock(.00003, 222, rate=.1)
        self.assertGreaterEqual(slow, normal * 8)
        self.assertGreater(len(slow_frames), len(fast_frames))

    def test_slow_steps_do_not_delay_window_by_111_steps(self):
        _, frames = self.run_clock(.004, 100)
        self.assertLessEqual(max(t1 - t0 for (t0, _), (t1, _) in zip(frames, frames[1:])), .021)
        self.assertGreater(len(frames), 10)


if __name__ == "__main__":
    unittest.main()
