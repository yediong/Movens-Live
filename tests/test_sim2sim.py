import json
from types import SimpleNamespace

import numpy as np
import pytest

from movens_live.data.joints import JOINT_NAMES
from movens_live.data.motion_repr40 import build_root40_action
from movens_live.runtime.motion_rollout import decode_action_chunk, next_rtc_prefix
from movens_live.runtime.policy import StreamingPolicy
from movens_live.sim2sim.controller import HEADER_BYTES, reference_packet
from movens_live.sim2sim.worker import Physics


def pose():
    x = np.zeros(36, np.float32)
    x[31:33] = [0.78, 1.0]
    return x


def unpack(packet):
    assert packet[:4] == b"pose"
    offset = 4 + HEADER_BYTES
    header = json.loads(packet[4:offset].rstrip(b"\0"))
    assert header["count"] == 70 and header["v"] == 1 and header["endian"] == "le"
    fields = {}
    for spec in header["fields"]:
        dtype = {"f32": "<f4", "i64": "<i8", "u8": "u1"}[spec["dtype"]]
        count = np.prod(spec["shape"])
        data = np.frombuffer(packet, dtype=dtype, count=count, offset=offset)
        fields[spec["name"]] = data.reshape(spec["shape"])
        offset += data.nbytes
    assert offset == len(packet)
    return fields


def test_overlapping_pose_packets():
    chunk = np.repeat(pose()[None], 30, axis=0)
    chunk[:, 0] = np.arange(1, 31) / 50.0
    chunk[:, 32] = -1
    packet, previous = reference_packet(chunk, 0, None, pose())
    first = unpack(packet)
    np.testing.assert_array_equal(first["frame_index"], np.arange(70))
    assert first["catch_up"].item() == 0
    assert 0 < first["joint_pos"][0, 0] < chunk[0, 0]
    np.testing.assert_allclose(np.linalg.norm(first["body_quat_w"], axis=1), 1)
    np.testing.assert_allclose(first["joint_pos"][19:30], chunk[19:, :29])
    np.testing.assert_allclose(first["joint_vel"][30:], 0)
    np.testing.assert_array_equal(previous[:32], chunk[19, :32])
    np.testing.assert_allclose(first["body_quat_w"][:, 0], 1)
    chunk[:, 0] += 0.4
    packet, _ = reference_packet(chunk, 20, previous, pose())
    second = unpack(packet)
    np.testing.assert_array_equal(second["frame_index"], np.arange(20, 90))
    np.testing.assert_allclose(second["joint_pos"][:10], first["joint_pos"][20:30], atol=1e-6)
    np.testing.assert_allclose(second["body_quat_w"][:, 0], 1)
    assert second["joint_vel"][0, 0] == pytest.approx(1, abs=2e-6)


def test_measurement_rebases_motion_without_replaying_world_drift():
    policy = StreamingPolicy.__new__(StreamingPolicy)
    policy.device = "cpu"
    policy.field = SimpleNamespace(
        action_min=-np.ones(40), action_max=np.ones(40), denormalize=lambda x: x
    )
    policy.previous_origin = pose()
    plan = np.repeat(pose()[None], 30, axis=0)
    plan[:, 29] = np.arange(1, 31) / 100
    plan[:, 0] = np.linspace(0, 0.5, 30)
    policy.previous_actions = build_root40_action(plan, pose()[None])
    policy.current = plan[19].copy()
    offline = next_rtc_prefix(
        policy.previous_actions, policy.previous_origin, policy.current, policy.field
    )
    np.testing.assert_array_equal(policy._motion_prefix(None).numpy()[0], offline)
    observed = pose()
    observed[0] = 0.2
    observed[29:31] = [8, -4]
    observed[32:] = np.array([1, 0, 0, 1]) / np.sqrt(2)
    known = policy._motion_prefix(observed).numpy()[0]
    np.testing.assert_array_equal(policy.current, observed)
    rebased = decode_action_chunk(known, observed, policy.field)
    expected = plan[20:].copy()
    expected[:, 29:31] += observed[29:31] - plan[19, 29:31]
    np.testing.assert_allclose(rebased, expected, atol=1e-5)


def test_physics_reads_measured_joints_in_model_order():
    addresses = {name: 8 + index for index, name in enumerate(reversed(JOINT_NAMES))}
    model = SimpleNamespace(joint=lambda name: SimpleNamespace(qposadr=[addresses[name]]))
    qpos = np.arange(40, dtype=float)
    qpos[:7] = pose()[29:]
    env = SimpleNamespace(
        mj_model=model,
        mj_data=SimpleNamespace(qpos=qpos, time=1.4),
        elastic_band=SimpleNamespace(point=np.zeros(3)),
    )
    physics = Physics(SimpleNamespace(sim_env=env, sim_dt=0.005))
    physics.start_time = 1.0
    snapshot = physics.state()
    np.testing.assert_array_equal(snapshot["pose"][:29], np.arange(36, 7, -1))
    np.testing.assert_allclose(snapshot["pose"][29:], qpos[:7])
    qpos[addresses[JOINT_NAMES[0]]] = -0.3
    assert physics.state()["pose"][0] == pytest.approx(-0.3)
    qpos[2] = 0.12
    with pytest.raises(RuntimeError, match="fell"):
        env.check_fall()
