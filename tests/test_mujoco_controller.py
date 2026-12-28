"""Real-MJCF opt-in tests; use user's existing Pollen XML, never bundle assets."""

import importlib.util
import math
import os
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from mujoco_controller import MujocoController


XML = os.getenv('POLLEN_MODEL_XML')
AVAILABLE = bool(XML and Path(XML).is_file() and importlib.util.find_spec('mujoco'))


class HeadingConventionTests(unittest.TestCase):
    def test_body_positive_x_is_the_local_forward_axis(self):
        # No model download or MuJoCo needed to catch the incorrect local axis.
        robot = object.__new__(MujocoController)
        robot.base = 0
        robot.np = MagicMock()
        robot.np.linalg.norm.return_value = 1.0
        robot.mj = MagicMock()
        robot._heading([0, 0, 0, 1, 0, 0, 0])
        robot.np.array.assert_called_once_with([1.0, 0.0, 0.0])


class PostureFrameTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'NumPy required')
    def test_transition_preserves_world_pose_and_clamps_hinge(self):
        import numpy as np
        from types import SimpleNamespace

        r = object.__new__(MujocoController)
        r.np = np
        r.base = 0
        r.mj = SimpleNamespace(mjtJoint=SimpleNamespace(mjJNT_HINGE=3))
        r.model = SimpleNamespace(njnt=2, jnt_type=[0, 3],
                                  jnt_qposadr=[0, 7], jnt_limited=[0, 1],
                                  jnt_range=[[0, 0], [-1.0, 1.0]])
        r.stand = np.array([0., 0., .12, 1., 0., 0., 0., 0.])
        r.sit = np.array([0., 0., .07, 1., 0., 0., 0., 1.2])
        start = np.array([.2, .3, .12, .70710678, 0., 0., .70710678, 0.])
        duration, sit = r._motion({'type':'sit'}, start)
        self.assertEqual(duration, r.POSTURE_TIME)
        self.assertTrue(np.allclose(sit(0), start))
        self.assertAlmostEqual(sit(.5)[2], .095)
        seated = sit(1)
        self.assertTrue(np.allclose(seated[:2], start[:2]))
        self.assertTrue(np.allclose(seated[3:7], start[3:7]))
        self.assertEqual(seated[7], 1.0)
        _, stand = r._motion({'type':'stand'}, seated)
        self.assertTrue(np.allclose(stand(1), start))
        r._heading = lambda _: np.array([0., 1., 0.])
        r._preview_stride = lambda *args: None
        duration, travel = r._motion({'type':'walk','direction':'forward','distance_m':.18}, seated)
        self.assertTrue(np.allclose(travel(0), seated))
        self.assertTrue(np.allclose(travel(r.POSTURE_TIME / duration), start))
        self.assertTrue(np.allclose(travel(1)[:3], start[:3] + [0., .18, 0.]))



@unittest.skipUnless(AVAILABLE, 'Set POLLEN_MODEL_XML and install MuJoCo to test actual model')
class PollenControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = MujocoController(XML, time_scale=0)

    def setUp(self):
        r = self.robot
        with r._lock:
            r.data.qpos[:] = r.stand
            r.data.qvel[:] = 0
            r.mj.mj_forward(r.model, r.data)
        self.robot.time_scale = 0
        self.cancel = threading.Event()

    def test_valid_pollen_model(self):
        r = self.robot
        self.assertEqual(r.model.nq, 22)
        self.assertEqual(r.model.nv, 21)
        self.assertEqual(r.model.nu, 15)
        self.assertTrue(r.np.allclose(r._heading(r.snapshot()), [1, 0, 0]))

    def test_look_left_up_absolute(self):
        r = self.robot
        self.assertTrue(r.execute({'type':'look','yaw_deg':20,'pitch_deg':10}, self.cancel))
        pose = r.snapshot()
        self.assertAlmostEqual(pose[r.head[0]]-r.stand[r.head[0]], math.radians(20))
        self.assertAlmostEqual(pose[r.head[1]]-r.stand[r.head[1]], math.radians(10))
        # Head command joint signs follow Pollen's keyboard controls, not camera axes.

    def test_walk_turn_walk_geometry(self):
        r = self.robot
        origin = r.snapshot()[r.base:r.base+3].copy()
        r.execute({'type':'walk','direction':'forward','distance_m':.2},self.cancel)
        self.assertTrue(r.np.allclose(r.snapshot()[r.base:r.base+3]-origin,[.2,0,0]))
        r.execute({'type':'turn','direction':'left','degrees':90},self.cancel)
        self.assertTrue(r.np.allclose(r._heading(r.snapshot()),[0,1,0],atol=1e-7))
        r.execute({'type':'walk','direction':'forward','distance_m':.2},self.cancel)
        r.execute({'type':'walk','direction':'backward','distance_m':.1},self.cancel)
        self.assertTrue(r.np.allclose(r.snapshot()[r.base:r.base+3]-origin,[.2,.1,0],atol=1e-7))
        self.assertAlmostEqual(r.np.linalg.norm(r.snapshot()[r.base+3:r.base+7]),1)

    def test_full_turn_not_shortest_quaternion_path(self):
        r = self.robot
        _, frame = r._motion({'type':'turn','direction':'right','degrees':360}, r.snapshot())
        self.assertTrue(r.np.allclose(r._heading(frame(.25)), [0,-1,0],atol=1e-7))
        self.assertTrue(r.np.allclose(r._heading(frame(.5)), [-1,0,0],atol=1e-7))
        self.assertTrue(r.np.allclose(r._heading(frame(1)), [1,0,0],atol=1e-7))

    def test_posture_after_walking_and_turning(self):
        r = self.robot
        self.assertIsNotNone(r.sit, 'scene_walk.xml should contain SIT')
        r.execute({'type':'walk','direction':'forward','distance_m':.2}, self.cancel)
        r.execute({'type':'turn','direction':'right','degrees':90}, self.cancel)
        before = r.snapshot()
        self.assertTrue(r.execute({'type':'sit'}, self.cancel))
        seated = r.snapshot()
        self.assertLess(seated[r.base+2], before[r.base+2])
        self.assertTrue(r.np.allclose(seated[r.base:r.base+2], before[r.base:r.base+2]))
        self.assertTrue(r.np.allclose(r._heading(seated), r._heading(before)))
        self.assertTrue(r.execute({'type':'stand'}, self.cancel))
        self.assertTrue(r.np.allclose(r.snapshot(), before))
        r.execute({'type':'sit'}, self.cancel)
        duration, frame = r._motion({'type':'walk','direction':'forward','distance_m':.2}, r.snapshot())
        self.assertTrue(r.np.allclose(frame(r.POSTURE_TIME / duration), before))
        self.assertTrue(r.execute({'type':'walk','direction':'forward','distance_m':.2}, self.cancel))
        self.assertTrue(r.np.allclose(r.snapshot()[r.base:r.base+3]-before[r.base:r.base+3], [0,-.2,0], atol=1e-7))

    def test_wait_and_stop_freeze_pose(self):
        r = self.robot
        before = r.snapshot()
        self.assertTrue(r.execute({'type':'wait','duration_s':.5},self.cancel))
        self.assertTrue(r.np.array_equal(before,r.snapshot()))
        r.time_scale = 1
        results = []
        worker = threading.Thread(target=lambda: results.append(r.execute({'type':'walk','direction':'forward','distance_m':.8},self.cancel)))
        worker.start()
        try:
            deadline = time.monotonic()+2
            while r.np.array_equal(before,r.snapshot()) and time.monotonic()<deadline:
                time.sleep(.01)
            self.assertFalse(r.np.array_equal(before,r.snapshot()))
            r.stop()
            stopped = r.snapshot()
            worker.join(2)
            self.assertEqual(results,[False])
            self.assertTrue(r.np.array_equal(stopped,r.snapshot()))
        finally:
            self.cancel.set()
            worker.join(2)


if __name__ == '__main__':
    unittest.main()
