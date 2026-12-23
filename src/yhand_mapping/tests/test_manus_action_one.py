"""Exercise the four independent trajectories with a simulated 100 Hz feedback loop."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import manus_calibration as calibration


@pytest.fixture(params=["left", "right"])
def controller(monkeypatch, request):
    sent = []
    for name in ("__init__", "create_subscription"):
        monkeypatch.setattr(calibration.Node, name, lambda *args: None)
    monkeypatch.setattr(calibration.Node, "create_publisher", lambda *args: SimpleNamespace(publish=sent.append))
    monkeypatch.setattr(calibration.Node, "create_timer", lambda *args: SimpleNamespace())
    monkeypatch.setattr(calibration.Node, "get_logger", lambda *args: SimpleNamespace(info=lambda msg: None))
    monkeypatch.setattr(calibration.rclpy, "ok", lambda: True)
    sim = SimpleNamespace(now=1., sent=sent, fault=None, moving=[])
    clock = SimpleNamespace(monotonic=lambda: sim.now)
    monkeypatch.setattr(calibration, "time", clock)
    monkeypatch.setattr(calibration.mpt, "time", clock)
    node = calibration.ManusCalibrationNode(request.param, "/cmd", "/fb", 1.)
    msg = calibration.YHandMsg()
    msg.motors = [calibration.Motor() for _ in range(28)]
    node._feedback_cb(msg)

    def tick(dt):
        sim.now += dt
        assert sim.now < 30.
        node._publish_cb()
        sim.moving.append(len(node._parallel_ramps))
        if sim.fault == "stale":
            return
        for mid in node.action1_targets:
            motor = msg.motors[mid - 1]
            if sim.fault == "stall":
                motor.tor = -0.5
            elif sim.fault == "timeout":
                motor.pos = 0.
            elif sim.fault == "drift" and not node._parallel_ramps:
                motor.pos = node.action1_targets[mid] + 8.
            else:
                motor.pos = sent[-1].motors[mid - 1].pos
        msg.motors[4].pos = 7.
        node._feedback_cb(msg)

    clock.sleep = tick
    return node, sim


def test_parallel_flexion_and_recording(controller):
    node, sim = controller
    targets = ({15: -400., 2: -420., 17: -400., 13: -380.} if node.hand == "left"
               else {1: -400., 16: -420., 3: -400., 27: -380.})
    node.start_action("1")
    assert node.has_action1_recorded_positions, node.action_done_message
    assert sim.moving[0] == 4 and sim.moving[-1] == 0
    assert any(0 < n < 4 for n in sim.moving)
    assert node.action1_recorded_positions[4] == 7.
    for mid, target in targets.items():
        rows = [msg.motors[mid - 1] for msg in sim.sent]
        assert rows[0].pos == 0. and rows[1].pos < 0.
        assert all(row.kp == node.defaults_hand["kp"][mid - 1] > 0 for row in rows)
        assert rows[-1].pos == node.action1_recorded_positions[mid - 1] == target
        assert rows[-1].vel == 0.
        assert abs(min(row.vel for row in rows)) == pytest.approx(calibration.mpt.single_motor_limits(node.hand, mid)[0])
    node.start_action("2")
    assert node.publish_timer.timer_period_ns == 20000000
    node._publish_cb()
    assert node.phase == "oscillate_open_close"


@pytest.mark.parametrize("fault", ["stale", "stall", "timeout", "drift"])
def test_abort_clears_output_and_previous_recording(controller, fault):
    node, sim = controller
    sim.fault = fault
    node.has_action1_recorded_positions = True
    node.start_action("1")
    expected = {"stale": "反馈超时", "timeout": "到位超时", "stall": "停滞", "drift": "超差"}
    assert expected[fault] in node.action_done_message
    assert not node.has_action1_recorded_positions
    assert "已释放输出" in node.action_done_message
    assert not any(map(any, node.command_matrix))
    assert not node._parallel_ramps


def test_repeat_from_existing_pose(controller):
    node, sim = controller
    node.start_action("1")
    assert node.has_action1_recorded_positions
    sim.sent.clear()
    node.start_action("1")
    assert node.has_action1_recorded_positions, node.action_done_message
    for mid, target in node.action1_targets.items():
        assert all(msg.motors[mid - 1].pos == target for msg in sim.sent)
