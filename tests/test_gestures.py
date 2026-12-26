import contextlib
import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gestures import GestureRecognizer, GestureState  # noqa: E402
from voxel_engine import VoxelEngine  # noqa: E402

FPS = 60
OPEN, FIST, PINCH, PEACE = [1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [0, 0, 1, 1, 1], [0, 1, 1, 0, 0]


def hand(side, fingers, pinching=False, at=(0.0, 0.0), wrist=(640, 360)):
    """A hand as the tracker reports it. Sides are MediaPipe's: "Left" is on the right of the screen."""
    point = SimpleNamespace(x=wrist[0], y=wrist[1])
    return SimpleNamespace(
        hand_type=side, fingers_up=list(fingers), is_pinching=pinching, pinch_distance=0.0,
        index_tip_world=(*at, 0.0), thumb_tip_world=(*at, 0.0), center_world=(*at, 0.0),
        landmarks={i: point for i in range(21)})


class FakeTracker:
    img_width, img_height = 1280, 720
    hands = ()

    def get_left_hand(self):
        return next((h for h in self.hands if h.hand_type == "Left"), None)

    def get_right_hand(self):
        return next((h for h in self.hands if h.hand_type == "Right"), None)

    def get_primary_hand(self):
        return self.get_right_hand() or self.get_left_hand()

    def is_two_hands_detected(self):
        return len(self.hands) >= 2

    def get_two_hand_rotation(self):
        return 0.0


class GestureTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        for patch in (mock.patch("time.time", lambda: self.now), contextlib.redirect_stdout(io.StringIO())):
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)
        self.tracker, self.engine, self.rec = FakeTracker(), VoxelEngine(), GestureRecognizer()
        self.rec.set_voxel_engine(self.engine)

    def frame(self, *hands):
        self.tracker.hands = hands
        self.now += 1 / FPS
        return self.rec.update(self.tracker, list(hands))

    def hold(self, seconds, *hands):
        return [self.frame(*hands) for _ in range(round(seconds * FPS))]

    def start_building(self, at=(0.0, 0.0), *others):
        self.hold(0.2, hand("Left", OPEN, at=at), *others)
        self.hold(0.6, hand("Left", PINCH, True, at), *others)

    def release(self, *hands):
        """Let go long enough to count, and return the event that comes out."""
        events = [e for e in self.hold(0.15, *hands) if e]
        self.assertEqual(len(events), 1, "expected exactly one event on release")
        return events[0]

    def cells(self, event):
        self.assertEqual(event.gesture_type, GestureState.CONTINUOUS_BUILDING)
        self.assertTrue(event.extra_data["commit"])
        return sorted(tuple(int(v) for v in p[:2]) for p in event.extra_data["sketch_positions"])

    def test_a_fast_line_has_no_gaps_and_lands_on_release(self):
        for cells_per_second in (3, 10, 15, 60, 200):
            with self.subTest(speed=cells_per_second):
                self.setUp()
                self.start_building((-4.0, 0.0))
                x = -4.0
                while x < 8.0:
                    x = min(8.0, x + cells_per_second / FPS)
                    self.frame(hand("Left", PINCH, True, (x, 0.0)))
                placed = self.cells(self.release(hand("Left", OPEN, at=(x, 0.0))))
                self.assertEqual(placed, [(c, 0) for c in range(-4, 9)])

    def test_the_other_hand_does_not_stop_or_steer_a_build(self):
        for pose in (OPEN, FIST, PEACE):
            with self.subTest(other=pose):
                self.setUp()
                other = hand("Right", pose, at=(7.0, 5.0))
                # A fist that is there first means grab, so it only joins once the build has started
                self.start_building((0.0, 0.0), *([] if pose is FIST else [other]))
                self.frame(hand("Left", PINCH, True, (3.0, 0.0)), other)
                placed = self.cells(self.release(hand("Left", OPEN, at=(3.0, 0.0)), other))
                self.assertEqual(placed, [(0, 0), (1, 0), (2, 0), (3, 0)])

    def test_drift_before_the_direction_is_set_leaves_no_stray_block(self):
        self.start_building((0.0, 0.45))
        self.frame(hand("Left", PINCH, True, (0.1, 0.6)))  # crosses into the next row
        self.frame(hand("Left", PINCH, True, (3.0, 0.6)))
        placed = self.cells(self.release(hand("Left", OPEN, at=(3.0, 0.6))))
        self.assertEqual(placed, [(0, 0), (1, 0), (2, 0), (3, 0)])

    def test_a_small_dip_along_the_line_counts_once_the_direction_is_set(self):
        self.start_building((0.0, -1.4))
        self.frame(hand("Left", PINCH, True, (0.3, -1.7)))  # one cell lower, too small to set a direction
        self.frame(hand("Left", PINCH, True, (0.0, 1.0)))
        placed = self.cells(self.release(hand("Left", OPEN, at=(0.0, 1.0))))
        self.assertEqual(placed, [(0, -2), (0, -1), (0, 0), (0, 1)])

    def test_a_peace_sign_right_after_a_pinch_keeps_the_line_and_still_changes_color(self):
        self.start_building()
        self.assertEqual(self.cells(self.release(hand("Left", PEACE))), [(0, 0)])
        later = [e.gesture_type for e in self.hold(0.5, hand("Left", PEACE)) if e]
        self.assertEqual(later, [GestureState.COLOR_TOGGLE])

    def test_a_short_tracking_flicker_does_not_end_a_gesture(self):
        for name, glitch in (("open", [hand("Left", OPEN, at=(2.0, 0.0))]), ("peace", [hand("Left", PEACE)]), ("lost", [])):
            with self.subTest(build=name):
                self.setUp()
                self.start_building()
                self.frame(hand("Left", PINCH, True, (2.0, 0.0)))
                self.assertEqual([e for e in self.hold(0.067, *glitch) if e], [])
                self.frame(hand("Left", PINCH, True, (5.0, 0.0)))
                placed = self.cells(self.release(hand("Left", OPEN, at=(5.0, 0.0))))
                self.assertEqual(placed, [(c, 0) for c in range(6)])

        with self.subTest("grab"):
            self.setUp()
            self.hold(0.6, hand("Right", FIST))
            self.hold(0.067, hand("Right", PEACE))
            self.assertEqual(self.frame(hand("Right", FIST)).gesture_type, GestureState.GRABBING)

        with self.subTest("rotate"):
            self.setUp()
            palms = hand("Left", OPEN), hand("Right", OPEN)
            self.hold(1.2, *palms)
            self.hold(0.067, palms[0])
            self.assertEqual(self.frame(*palms).gesture_type, GestureState.ROTATING)

        with self.subTest("erase"):
            self.setUp()
            self.engine.place_voxels([(0.0, 0.0, 0.0), (3.0, 0.0, 0.0)])
            point = [0, 1, 0, 0, 0]
            self.hold(0.3, hand("Right", OPEN), hand("Left", point))
            self.hold(0.6, hand("Right", PINCH, True), hand("Left", point))
            self.hold(0.067, hand("Right", OPEN), hand("Left", point))
            self.frame(hand("Right", PINCH, True), hand("Left", point, at=(3.0, 0.0)))
            event = self.release(hand("Right", OPEN), hand("Left", point, at=(3.0, 0.0)))
            self.assertEqual(sorted(event.extra_data["positions"]), [(0, 0, 0), (3, 0, 0)])

    def test_losing_the_hand_cancels_the_preview(self):
        cancelled = []
        self.rec.on_gesture_cancel = cancelled.append
        self.start_building()
        self.hold(0.15)
        self.assertEqual(cancelled, [GestureState.PLACING])
        self.assertEqual(self.rec.state, GestureState.IDLE)

    def test_a_finished_line_still_starts_the_pause(self):
        self.start_building()
        self.cells(self.release(hand("Left", OPEN)))
        self.hold(0.1, hand("Left", FIST), hand("Right", FIST))
        self.assertEqual(self.rec.state, GestureState.IDLE)
        self.assertEqual(self.rec.reset_timer.elapsed(), 0)

    def spin(self, spread, tilt=0.0):
        self.setUp()
        x, y = spread * 1280, tilt * 720
        hands = hand("Left", OPEN, wrist=(100, 300)), hand("Right", OPEN, wrist=(100 + x, 300 + y))
        self.hold(1.1, *hands)
        events = self.hold(1.0, *hands)
        self.assertTrue(all(e and e.gesture_type == GestureState.ROTATING for e in events), "a frame was skipped")
        return events[-1].extra_data

    def test_spin_speed_follows_the_distance_between_the_hands(self):
        speeds = [self.spin(s)["rotation_y"] for s in (0.2, 0.4, 0.6, 0.8)]
        for got, want in zip(speeds, (-0.005, 0.0, 0.005, 0.01)):  # (spread - 0.4) * 0.025
            self.assertAlmostEqual(got, want, places=4)

    def test_tilt_follows_the_height_difference(self):
        self.assertAlmostEqual(self.spin(0.4, 0.2)["rotation_x"], 0.005, places=4)
        self.assertEqual(self.spin(0.4, 0.0)["rotation_x"], 0.0)

    def test_a_grab_moves_on_every_frame_and_ends_when_the_hand_opens(self):
        self.hold(0.6, hand("Right", FIST))
        moves = [self.frame(hand("Right", FIST, at=(i / 10, 0.0))) for i in range(30)]
        self.assertEqual([m.position[0] for m in moves], [i / 10 for i in range(30)])
        self.hold(0.15, hand("Right", OPEN))
        self.assertEqual(self.rec.state, GestureState.IDLE)


if __name__ == "__main__":
    unittest.main()
