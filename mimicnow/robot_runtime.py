"""What ROBOTIS's K1 runtime (ai_sapiens_sim2real, schema ``cyclo.blinkmimic.csv.v1``) does with an exported policy, in numpy.

Written from the C++ source, on purpose without any code of the training side: scripts/test_robot_policy.py uses it to run the
exported files alone, so a mistake in the export shows up there and not on the robot. Everything is batched over robots.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

SCHEMA = "cyclo.blinkmimic.csv.v1"
RAW_ACTION_LIMIT, ACTION_JUMP, POSITION_LIMIT = 10.0, np.pi / 2, 2 * np.pi  # the runtime's action checks
ENTRY_TILT = np.radians(35)  # a motion starts only if the robot leans like its first frame


def quat_to_mat(q):
    """(..., 4) wxyz -> (..., 3, 3)."""
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack(
        (
            np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), -1),
            np.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), -1),
            np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1),
        ),
        -2,
    )


def rotation_vector(R):
    angle = np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    axis = np.stack((R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]), -1)
    return axis * (angle / np.maximum(2 * np.sin(angle), 1e-9))[..., None]


def six(R):
    """The first two columns, row by row."""
    return R[..., :, :2].reshape(*R.shape[:-2], 6)


def heading_alignment(reference, robot):
    """Rotation about the vertical that turns the robot (N, 3, 3) to the heading of the reference (3, 3)."""
    D = reference @ np.swapaxes(robot, -1, -2)
    a = np.arctan2(D[..., 1, 0] - D[..., 0, 1], D[..., 0, 0] + D[..., 1, 1])
    c, s, o, one = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack((np.stack((c, -s, o), -1), np.stack((s, c, o), -1), np.stack((o, o, one), -1)), -2)


class Motion:
    """Reference motion of the .csv: root position, quaternion xyzw, joints; velocities by central differences."""

    def __init__(self, path, joints, fps=50.0):
        lines = Path(path).read_text().splitlines()
        order = list(joints)
        try:
            float(lines[0].split(",")[0])
        except ValueError:
            order, lines = [c.strip() for c in lines[0].split(",")][7:], lines[1:]
        x = np.array([[float(v) for v in line.split(",")] for line in lines if line.strip()])
        self.p, self.R, self.q = x[:, :3], quat_to_mat(x[:, [6, 3, 4, 5]]), x[:, 7:][:, [order.index(j) for j in joints]]
        self.qd = np.gradient(self.q, 1 / fps, axis=0)
        lo, hi = np.maximum(np.arange(len(x)) - 1, 0), np.minimum(np.arange(len(x)) + 1, len(x) - 1)
        rate = fps / (hi - lo)[:, None]
        self.v = (self.p[hi] - self.p[lo]) * rate
        self.w = rotation_vector(self.R[hi] @ np.swapaxes(self.R[lo], -1, -2)) * rate

    def __len__(self):
        return len(self.p)


class PolicyInput:
    """Builds the network's input from the sensors, as the robot does."""

    def __init__(self, config, motion_file, robots=1):
        if not isinstance(config, dict):
            config = yaml.safe_load(Path(config).read_text())
        self.config, self.joints = config, config["policy_joints"]
        node = config["observations"]["blinkmimic"]
        if node["schema"] != SCHEMA or config["step_dt"] != 0.02 or node["motion_fps"] != 50:
            raise ValueError("Not a policy for the BlinkMimic runtime at 50 Hz")
        properties = [config["joint_properties"][j] for j in self.joints]
        self.default, self.kp, self.kd = (np.array([p[k] for p in properties]) for k in ("default_position", "stiffness", "damping"))
        action = config["actions"]["joint_pos"]
        self.scale, self.offset = np.array(action["scale"]), self.default
        if action["offset"] != "default_position":
            self.offset = np.array(action["offset"])
        self.sensor_terms, self.goal = node["history"]["terms"], node["motion_goal"]
        self.length = next(iter(self.sensor_terms.values()))["history_length"]
        self.motion = Motion(motion_file, self.joints)
        self.history, self.align, self.frame = None, None, 0
        self.last_action = np.zeros((robots, len(self.joints)))

    def __call__(self, quat, gyro, q, qd):
        """One 50 Hz tick: IMU orientation wxyz and angular velocity, joint positions and speeds, all (robots, ...)."""
        m, robot = self.motion, quat_to_mat(quat)
        if self.align is None:
            self.align = heading_alignment(m.R[0], robot)
        values = {
            "joint_pos_rel": q - self.default,
            "joint_vel": qd,
            "base_ang_vel": gyro,
            "projected_gravity": -robot[:, 2],
            "last_action": self.last_action,
            "reference_orientation": six(np.swapaxes(self.align @ robot, -1, -2) @ m.R[self.frame]),
        }
        now = np.concatenate([values[k] * np.asarray(t["scale"]) for k, t in self.sensor_terms.items()], -1)
        self.history = (
            np.repeat(now[:, None], self.length, 1) if self.history is None else np.concatenate((self.history[:, 1:], now[:, None]), 1)
        )
        goal = np.broadcast_to(self.goals(self.frame), (len(now), self.goal["frames"] * self.goal_width))
        self.frame += 1
        return np.concatenate((self.history.reshape(len(now), -1), goal), -1).astype(np.float32)

    def goals(self, i):
        m, c, s = self.motion, self.motion.R[i, 0, 0], self.motion.R[i, 1, 0]
        n = np.sqrt(c * c + s * s + 1e-9)
        H = np.array([[c / n, s / n, 0], [-s / n, c / n, 0], [0, 0, 1]])
        out = []
        for k in range(self.goal["frames"]):
            f = min(i + self.goal["start_offset"] + k * self.goal["stride"], len(m) - 1)
            values = {
                "future_root_displacement": H @ (m.p[f] - m.p[i]),
                "future_root_orientation": six(H @ m.R[f]),
                "future_root_linear_velocity": m.R[f].T @ m.v[f],
                "future_root_angular_velocity": m.R[f].T @ m.w[f],
                "future_joint_pos": m.q[f],
                "future_joint_vel": m.qd[f],
            }
            out += [values[name] * np.asarray(t["scale"]) for name, t in self.goal["groups"][0]["terms"].items()]
        self.goal_width = sum(len(v) for v in out) // self.goal["frames"]
        return np.concatenate(out)

    def target(self, action):
        """Joint position targets [rad] of the raw network output."""
        self.last_action = action.astype(np.float64)
        return action * self.scale + self.offset


def load_network(path, threads=0):
    """policy(input (N, D)) -> actions (N, J) with ONNX Runtime (``threads``: 0 = all cores), or without it the slower
    reference implementation of ONNX."""
    try:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    except ImportError:
        from onnx.reference import ReferenceEvaluator

        session = ReferenceEvaluator(str(path))
    return lambda x: session.run(None, {"observations": x})[0]
