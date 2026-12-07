"""Camera-frame pose EKF for a rigidly attached six-axis IMU."""

import numpy as np
from scipy.spatial.transform import Rotation


MAX_PREDICTION_SECONDS = 0.15


def skew(vector):
    x, y, z = vector
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


class PoseEKF:
    """Track position, velocity, orientation and gyro bias.

    Position uses a constant-velocity model. The installation report contains
    the IMU rotation only, so acceleration supplies a stationary gravity
    observation rather than a lever-arm-dependent translation input.
    """

    def __init__(self, marker_from_imu):
        self.mount = marker_from_imu
        self.reset()

    def reset(self):
        self.stamp = None
        self.gravity = None
        self.status = "ekf_waiting_imu"
        self.imu_hz = None

    def _initialize(self, stamp, sample, visual):
        rotation, position = visual
        self.r, self.p = rotation.copy(), position.copy()
        self.v = np.zeros(3)
        self.bias = np.zeros(3)
        self.cov = np.diag(np.repeat([1.5**2, 80.0**2, 0.025**2, 0.025**2], 3))
        self.stamp = self.last_visual = stamp
        self.sample = sample
        self.gravity = None
        self.status = "ekf_visual"

    def _predict(self, stamp):
        dt = stamp - self.stamp
        if dt <= 0:
            return
        gyro = self.mount @ np.deg2rad(self.sample["angular_velocity_deg_s"])
        delta = Rotation.from_rotvec((gyro - self.bias) * dt).as_matrix()
        self.r = self.r @ delta
        self.p += self.v * dt
        transition = np.eye(12)
        transition[:3, 3:6] = np.eye(3) * dt
        transition[6:9, 6:9] = delta.T
        transition[6:9, 9:] = -np.eye(3) * dt
        process = np.diag(np.repeat([0.0, 180.0**2, 0.025**2, 0.004**2], 3)) * dt
        process[:3, :3] = np.eye(3) * 180.0**2 * dt**3 / 3
        process[:3, 3:6] = process[3:6, :3] = np.eye(3) * 180.0**2 * dt**2 / 2
        self.cov = transition @ self.cov @ transition.T + process
        self.stamp = stamp

    def _update(self, residual, observation, noise, gate):
        innovation = observation @ self.cov @ observation.T + noise
        if residual @ np.linalg.solve(innovation, residual) > gate:
            return False
        gain = np.linalg.solve(innovation, observation @ self.cov).T
        correction = gain @ residual
        self.p += correction[:3]
        self.v += correction[3:6]
        self.r = self.r @ Rotation.from_rotvec(correction[6:9]).as_matrix()
        self.bias += correction[9:]
        remaining = np.eye(12) - gain @ observation
        covariance = remaining @ self.cov @ remaining.T + gain @ noise @ gain.T
        reset = np.eye(12)
        reset[6:9, 6:9] -= 0.5 * skew(correction[6:9])
        covariance = reset @ covariance @ reset.T
        self.cov = (covariance + covariance.T) * 0.5
        return True

    def _stationary_direction(self, sample):
        acceleration = self.mount @ np.asarray(sample["acceleration_g"])
        norm = np.linalg.norm(acceleration)
        gyro = np.linalg.norm(sample["angular_velocity_deg_s"])
        return acceleration / norm if 0.95 <= norm <= 1.05 and gyro < 2 else None

    def _update_gravity(self, sample):
        if self.gravity is None:
            return
        measured = self._stationary_direction(sample)
        if measured is not None:
            predicted = self.r.T @ self.gravity
            h = np.zeros((3, 12))
            h[:, 6:9] = skew(predicted)
            self._update(measured - predicted, h, np.eye(3) * 0.06**2, 11.35)

    def step(self, stamp, samples, visual):
        """Fuse visual measurements at their frame time using preceding IMU samples."""
        self.imu_hz = None
        if stamp is None or not samples:
            self.reset()
            return visual
        latest = samples[-1]
        revision = latest["reference_revision"]
        samples = [s for s in samples if s["reference_revision"] == revision]
        span = latest["host_monotonic_s"] - samples[0]["host_monotonic_s"]
        if stamp - latest["host_monotonic_s"] > MAX_PREDICTION_SECONDS:
            self.reset()
            return visual
        if span > 0:
            self.imu_hz = (len(samples) - 1) / span
        expired = (self.stamp is None or stamp <= self.stamp
                   or stamp - self.stamp > 0.5
                   or stamp - self.last_visual > (0.5 if visual is not None else MAX_PREDICTION_SECONDS)
                   or revision != self.sample["reference_revision"])
        if expired:
            if visual is None:
                self.status = "ekf_waiting_vision"
                self.stamp = None
                return None
            self._initialize(stamp, latest, visual)
        else:
            for sample in samples:
                sample_stamp = sample["host_monotonic_s"]
                if self.stamp < sample_stamp <= stamp:
                    self._predict(sample_stamp)
                    self.sample = sample
                    self._update_gravity(sample)
            self._predict(stamp)
            self.status = "ekf_prediction"
            if visual is not None:
                r, p = visual
                residual = np.r_[p - self.p, Rotation.from_matrix(self.r.T @ r).as_rotvec()]
                h = np.zeros((6, 12))
                h[:3, :3] = h[3:, 6:9] = np.eye(3)
                noise = np.diag(np.repeat([1.5**2, 0.025**2], 3))
                if self._update(residual, h, noise, 22.46):
                    self.last_visual = stamp
                    self.status = "ekf_visual"
        if self.gravity is None and self.status == "ekf_visual":
            stationary = [self._stationary_direction(sample) for sample in samples]
            if span >= 0.2 and all(direction is not None for direction in stationary):
                up = np.mean(stationary, axis=0)
                self.gravity = self.r @ (up / np.linalg.norm(up))
        if stamp - self.last_visual > MAX_PREDICTION_SECONDS:
            self.status = "ekf_waiting_vision"
            return None
        return self.r.copy(), self.p.copy()
