"""Motion-adaptive smoothing of the IMU-assisted preview pose."""

import numpy as np
from scipy.spatial.transform import Rotation


class PreviewPoseFilter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None

    def step(self, stamp, pose, visual, sample):
        # Predictions and visual-only fallback must not inherit display lag.
        if pose is None or visual is None or sample is None or stamp is None:
            self.reset()
            return pose
        sample_age = stamp - sample["host_monotonic_s"]
        if not 0 <= sample_age <= 0.12:
            self.reset()
            return pose
        revision = sample["reference_revision"]
        previous = self.previous
        self.previous = stamp, revision, visual, pose
        if previous is None:
            return pose
        old_stamp, old_revision, old_visual, (old_rotation, old_position) = previous
        dt = stamp - old_stamp
        if revision != old_revision or not 0 < dt <= 0.15:
            return pose

        rotation, position = pose
        gyro = np.linalg.norm(sample["angular_velocity_deg_s"])
        translation = np.linalg.norm(visual[1] - old_visual[1])
        # Gyro detects rotation. Vision also releases smoothing for straight translation.
        response = np.clip(max(gyro / 8.0, translation / (120.0 * dt)), 0.0, 1.0)
        alpha = max(1.0 - np.exp(-dt / 0.085), response)
        delta = Rotation.from_matrix(old_rotation.T @ rotation).as_rotvec()
        filtered = (old_rotation @ Rotation.from_rotvec(alpha * delta).as_matrix(),
                    old_position + alpha * (position - old_position))
        self.previous = stamp, revision, visual, filtered
        return filtered
