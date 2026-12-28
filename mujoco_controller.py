"""Pollen MicroDuck kinematic preview implementing the Dispatcher Controller protocol.

No mj_step, locomotion policy, contact forces, balance control or hardware IO.
Only a labelled pose/base-animation demo using the user's local MJCF assets.
"""

import math
import threading
import time
from pathlib import Path


class MujocoController:
    FORWARD_SPEED = 0.09  # illustrative m/s, not measured policy performance
    BACKWARD_SPEED = 0.05
    TURN_SPEED = 45.0  # illustrative degrees/sec
    LOOK_TIME = 0.6
    POSTURE_TIME = 1.2

    def __init__(self, model_path, time_scale=1.0):
        import mujoco as mj
        import numpy as np

        if not math.isfinite(time_scale) or time_scale < 0:
            raise ValueError('time_scale must be finite and nonnegative')
        path = Path(model_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        self.mj, self.np, self.time_scale = mj, np, time_scale
        self.model = mj.MjModel.from_xml_path(str(path))
        self.data = mj.MjData(self.model)
        self._lock = threading.Lock()
        self._generation = 0
        self._running = False
        key = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_KEY, 'STAND')
        if key < 0:
            raise ValueError('Pollen model needs a STAND keyframe')
        self.stand = self.model.key_qpos[key].copy()
        sit_key = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_KEY, 'SIT')
        self.sit = self.model.key_qpos[sit_key].copy() if sit_key >= 0 else None
        self.base_joint = self._joint('trunk_base_freejoint', mj.mjtJoint.mjJNT_FREE)
        self.base = int(self.model.jnt_qposadr[self.base_joint])
        self.head_yaw = self._joint('head_yaw', mj.mjtJoint.mjJNT_HINGE)
        self.head_pitch = self._joint('head_pitch', mj.mjtJoint.mjJNT_HINGE)
        self.head = [int(self.model.jnt_qposadr[j]) for j in (self.head_yaw, self.head_pitch)]
        self.legs = [self._joint(n, mj.mjtJoint.mjJNT_HINGE) for n in (
            'left_hip_pitch', 'left_knee', 'left_ankle',
            'right_hip_pitch', 'right_knee', 'right_ankle')]
        self.leg_pos = [int(self.model.jnt_qposadr[j]) for j in self.legs]
        self.data.qpos[:] = self.stand
        self.data.qvel[:] = 0
        mj.mj_forward(self.model, self.data)

    def _joint(self, name, kind):
        ident = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_JOINT, name)
        if ident < 0 or self.model.jnt_type[ident] != kind:
            raise ValueError(f'Model must have Pollen joint {name} of expected type')
        return ident

    def _bounded(self, joint, value):
        if self.model.jnt_limited[joint]:
            lo, hi = self.model.jnt_range[joint]
            return float(self.np.clip(value, lo, hi))
        return float(value)

    def snapshot(self):
        """Copy state for a separate viewer MjData; never share mutable data across threads."""
        with self._lock:
            return self.data.qpos.copy()

    def stop(self):
        """Freeze preview at current pose; invalidate in-flight frame updates."""
        with self._lock:
            self._generation += 1

    def _heading(self, qpos):
        # Pollen locomotion uses body +X; the exported camera frame is not a heading reference.
        q = qpos[self.base+3:self.base+7]
        forward = self.np.zeros(3)
        self.mj.mju_rotVecQuat(forward, self.np.array([1.0, 0.0, 0.0]), q)
        forward[2] = 0
        norm = self.np.linalg.norm(forward)
        if norm < 1e-8:
            raise ValueError('base has no planar heading')
        return forward / norm

    def _posture_frame(self, start, keyframe):
        target = keyframe.copy()
        # The keyframes are relative to the floor, with a default origin/heading.
        # Keep the duck's world x/y and orientation at its current location.
        target[self.base:self.base+2] = start[self.base:self.base+2]
        target[self.base+3:self.base+7] = start[self.base+3:self.base+7]
        for joint in range(self.model.njnt):
            if self.model.jnt_type[joint] == self.mj.mjtJoint.mjJNT_HINGE:
                address = int(self.model.jnt_qposadr[joint])
                target[address] = self._bounded(joint, target[address])

        def frame(progress):
            smooth = progress * progress * (3 - 2 * progress)
            return start + (target - start) * smooth

        return frame

    def _motion(self, action, start):
        """Return nominal duration and frame generator; uses validated action fields."""
        kind = action['type']
        if kind in ('sit', 'stand'):
            keyframe = self.sit if kind == 'sit' else self.stand
            if keyframe is None:
                raise ValueError('Pollen model needs a SIT keyframe for sitting')
            return self.POSTURE_TIME, self._posture_frame(start, keyframe)
        if kind in ('walk', 'turn') and abs(start[self.base+2] - self.stand[self.base+2]) > 1e-6:
            # Recover a standing pose before travel, including after an interrupted sit.
            rise = self._posture_frame(start, self.stand)
            travel_time, travel = self._motion(action, rise(1.0))
            total = self.POSTURE_TIME + travel_time

            def frame(progress):
                elapsed = progress * total
                if elapsed < self.POSTURE_TIME:
                    return rise(elapsed / self.POSTURE_TIME)
                return travel(min(1.0, (elapsed - self.POSTURE_TIME) / travel_time))

            return total, frame
        if kind == 'wait':
            return action['duration_s'], lambda progress: start.copy()
        if kind == 'look':
            target = start.copy()
            for j, address, degrees in zip((self.head_yaw, self.head_pitch), self.head,
                                           (action['yaw_deg'], action['pitch_deg'])):
                # Pollen infer_policy.py keyboard convention: positive yaw=left, pitch=up.
                target[address] = self._bounded(j, self.stand[address] + math.radians(degrees))
            return self.LOOK_TIME, lambda p: start + (target-start)*(p*p*(3-2*p))
        if kind == 'walk':
            forward = action['direction'] == 'forward'
            speed = self.FORWARD_SPEED if forward else self.BACKWARD_SPEED
            distance = action['distance_m'] if 'distance_m' in action else action['duration_s']*speed
            duration = action['duration_s'] if 'duration_s' in action else distance/speed
            translation = self._heading(start)*distance*(1 if forward else -1)
            def frame(p):
                pose = start.copy()
                pose[self.base:self.base+3] += translation*p
                self._preview_stride(pose, start, p, duration, 1 if forward else -1)
                return pose
            return duration, frame
        if kind == 'turn':
            radians = math.radians(action['degrees'])*(1 if action['direction'] == 'left' else -1)
            duration = action['degrees']/self.TURN_SPEED
            q = start[self.base+3:self.base+7].copy()
            def frame(p):
                pose = start.copy()
                angle = radians*p
                rotation = self.np.array([math.cos(angle/2), 0., 0., math.sin(angle/2)])
                result = self.np.zeros(4)
                self.mj.mju_mulQuat(result, rotation, q)
                pose[self.base+3:self.base+7] = result/self.np.linalg.norm(result)
                self._preview_stride(pose, start, p, duration, 1)
                return pose
            return duration, frame
        raise ValueError(f'Unsupported preview action: {kind}')

    def _preview_stride(self, pose, start, progress, duration, direction):
        # Explicitly illustrative leg swing; no foot placement, collision or balance claim.
        # Blend from current pose, taper swing to zero, recenter head before travel.
        blend = min(1., progress*6)
        cycle = math.sin(2*math.pi*1.6*duration*progress)*math.sin(math.pi*progress)*direction
        offsets = (0.10, -0.12, 0.06, 0.10, -0.12, 0.06)
        for j, address, offset in zip(self.legs, self.leg_pos, offsets):
            neutral = (1-blend)*start[address]+blend*self.stand[address]
            pose[address] = self._bounded(j, neutral + offset*cycle)
        for address in self.head:
            pose[address] = (1-blend)*start[address]+blend*self.stand[address]

    def execute(self, action, cancel):
        if action.get('type') == 'stop':
            self.stop()
            return not cancel.is_set()
        with self._lock:
            if cancel.is_set():
                return False
            if self._running:
                raise RuntimeError('Concurrent action execution is not supported')
            self._running = True
            generation = self._generation
            start = self.data.qpos.copy()
        try:
            duration, frame = self._motion(action, start)
            total = duration*self.time_scale
            began = time.monotonic()
            while True:
                p = 1.0 if total == 0 else min(1.0, (time.monotonic()-began)/total)
                pose = frame(p)
                with self._lock:
                    if cancel.is_set() or generation != self._generation:
                        return False
                    if not self.np.all(self.np.isfinite(pose)):
                        raise ValueError('Non-finite preview pose')
                    self.data.qpos[:] = pose
                    self.data.qvel[:] = 0
                    self.mj.mj_forward(self.model, self.data)
                if p >= 1:
                    return True
                cancel.wait(1/60)
        finally:
            with self._lock:
                self._running = False

    def show(self, done, ready=None):
        """Main-thread passive viewer with independent MjData for visual sync."""
        import mujoco.viewer

        display = self.mj.MjData(self.model)
        display.qpos[:] = self.snapshot()
        self.mj.mj_forward(self.model, display)
        with mujoco.viewer.launch_passive(self.model, display) as viewer:
            # Paint the initial pose before letting the action worker move it.
            viewer.sync()
            if ready is not None and viewer.is_running() and not done.is_set():
                ready.set()
            while viewer.is_running() and not done.is_set():
                pose = self.snapshot()
                with viewer.lock():
                    display.qpos[:] = pose
                    display.qvel[:] = 0
                    self.mj.mj_forward(self.model, display)
                    viewer.cam.lookat[:] = pose[self.base:self.base+3]
                viewer.sync()
                done.wait(1/60)
