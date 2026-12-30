"""mimicnow/robot_runtime.py builds the network input as ROBOTIS's program does: their own test vectors."""

from pathlib import Path

import numpy as np
import yaml

from mimicnow.robot_runtime import PolicyInput, quat_to_mat

DATA = Path(__file__).parent / "data/robotis_blinkmimic"


def quaternion(roll, pitch, yaw):
    """wxyz of Rz(yaw) Ry(pitch) Rx(roll)."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(np.array([roll, pitch, yaw]) / 2), np.sin(np.array([roll, pitch, yaw]) / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def test_input_matches_robotis():
    expected = np.array(yaml.safe_load((DATA / "expected.yaml").read_text())["observations"])
    # the sensors of ROBOTIS's generate_expected.py: constant over the motion; the second robot must not disturb the first
    q, qd, gyro = np.array([[0.4, -0.7]] * 2), np.array([[0.8, -0.9]] * 2), np.array([[0.1, 0.2, 0.3]] * 2)
    quat = np.stack((quaternion(-0.1, 0.2, -0.4), quaternion(0.3, 0.0, 2.0)))
    policy = PolicyInput(DATA / "sim2real.yaml", DATA / "motion.csv", robots=2)
    ours = np.stack([policy(quat, gyro, q, qd)[0] for _ in expected])
    assert ours.shape == expected.shape
    np.testing.assert_allclose(ours, expected, atol=2e-5)


def test_target_and_last_action():
    policy = PolicyInput(DATA / "sim2real.yaml", DATA / "motion.csv")
    np.testing.assert_allclose(policy.target(np.array([[1.0, -2.0]])), [[0.6, -1.2]])
    x = policy(np.array([[1.0, 0, 0, 0]]), np.zeros((1, 3)), np.zeros((1, 2)), np.zeros((1, 2)))
    np.testing.assert_allclose(x[0, 10:12], [1.0, -2.0])


def test_rotation():
    R = quat_to_mat(quaternion(0, 0, np.pi / 2)[None])[0]
    np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)
