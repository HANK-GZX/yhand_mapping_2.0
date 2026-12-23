"""Run the thumb loop against simulated 100 Hz feedback on both hands."""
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
    sim = SimpleNamespace(now=1., sent=sent)
    clock = SimpleNamespace(monotonic=lambda: sim.now)
    monkeypatch.setattr(calibration, "time", clock)
    monkeypatch.setattr(calibration.mpt, "time", clock)
    node = calibration.ManusCalibrationNode(request.param, "/cmd", "/fb", 1.)
    targets = {14: -250., 4: -400.} if request.param == "left" else {28: -250., 18: -400.}
    assert node.action3_targets == targets
    thumb = {14, 4, 6, 7, 8, 27} if request.param == "left" else {28, 18, 20, 21, 22, 13}
    assert set(node.thumb_ids) == thumb
    msg = calibration.YHandMsg()
    msg.motors = [calibration.Motor(pos=float(mid)) for mid in range(1, 29)]
    node._feedback_cb(msg)
    node.start_action("3")
    node._publish_cb()

    def tick(fault=None):
        sim.now += .01
        assert sim.now < 20.
        for mid, motor in enumerate(msg.motors, 1):
            if mid not in thumb:
                motor.pos = 900.  # Must not affect the thumb trajectory or integral.
            elif mid == node.thumb_long_flex_motor and node.phase == "thumb_opposition":
                motor.pos = -37.  # Passive movement while opposition pulls.
            elif mid not in targets and node.phase != "thumb_return":
                motor.pos = 42.
            elif fault == "stall":
                motor.tor = -.5
            elif fault != "tracking_error":
                motor.pos = sent[-1].motors[mid - 1].pos
        if fault != "stale":
            node._feedback_cb(msg)
        node._publish_cb()

    sim.tick = tick
    return node, sim


def test_feedback_driven_cycle(controller):
    node, sim = controller
    assert node.publish_timer.timer_period_ns == 10000000
    opp = node.thumb_opposition_motor - 1
    flex = node.thumb_long_flex_motor - 1
    assert node.phase == "thumb_opposition"
    while node.phase == "thumb_opposition" and node.current_action:
        motor = sim.sent[-1].motors[flex]
        assert motor.tor == motor.kp == motor.kd == 0.
        for mid in set(node.thumb_ids) - node.action3_targets.keys():
            aux = sim.sent[-1].motors[mid - 1]
            assert aux.kp == aux.kd == 0.
            assert aux.tor == pytest.approx(.05 if node.hand == "right" else .02)
        sim.tick()
    assert node.phase == "thumb_flexion"
    assert sim.sent[-1].motors[flex].pos == -37.
    assert sim.sent[-1].motors[flex].kp > 0
    ext = {20, 21} if node.hand == "right" else {6, 7}
    for mid in set(node.thumb_ids) - node.action3_targets.keys():
        assert sim.sent[-1].motors[mid - 1].tor == pytest.approx(.05 if mid in ext else 0.)
    assert sim.sent[-2].motors[opp].pos == -250.
    assert sim.sent[-3].motors[opp].pos != -250.
    while node.phase == "thumb_flexion" and node.current_action:
        motor = sim.sent[-1].motors[opp]
        assert motor.pos == -250. and motor.vel == 0. and motor.kp > 0
        sim.tick()
    assert node.phase == "thumb_return"
    assert all(sim.sent[-2].motors[mid - 1].tor == 0. for mid in ext)
    zero = node.absolute_zero_feedback()
    assert set(zero.motor_ids) == set(node.thumb_ids)
    assert zero.distance == 400.
    assert zero.ramp.accel == calibration.mpt.C_ZERO_RAMP_LIMITS[1]
    for mid, goal in node.action3_targets.items():
        assert sim.sent[-1].motors[mid - 1].pos == goal
    while node.phase == "thumb_return" and node.current_action:
        for mid in node.thumb_ids:
            assert sim.sent[-1].motors[mid - 1].kp == calibration.mpt.ZERO_KP
        sim.tick()
    assert node.phase == "thumb_opposition" and node.current_action == "3"
    for mid in node.thumb_ids:
        assert sim.sent[-2].motors[mid - 1].pos == 0.
    sim.tick()
    assert len(node.action3_lock_motors) == 18
    for msg in sim.sent:
        assert len(msg.motors) == 28
        for mid, motor in enumerate(msg.motors, 1):
            if mid in node.thumb_ids:
                continue
            elif mid in node.action3_lock_motors:
                assert motor.pos == float(mid)
                assert motor.kp == node.position_ctrl_kp[mid - 1]
                assert motor.tor == pytest.approx(node.position_ctrl_tor[mid - 1])
            else:
                assert motor.kp == motor.kd == 0.
                assert motor.tor == pytest.approx(-.01)


@pytest.mark.parametrize("phase", ["thumb_opposition", "thumb_flexion", "thumb_return"])
def test_stop_returns_only_thumb_to_zero(controller, phase):
    node, sim = controller
    while node.phase != phase:
        sim.tick()
    for _ in range(60):
        sim.tick()
    assert node.request_stop_for_loop_actions()
    while node.current_action:
        sim.tick()
    sim.tick()
    assert "已停止" in node.action_done_message
    for mid in node.thumb_ids:
        assert sim.sent[-1].motors[mid - 1].pos == 0.
        assert sim.sent[-1].motors[mid - 1].kp > 0
    for mid in node.action3_lock_motors:
        assert sim.sent[-1].motors[mid - 1].pos == float(mid)


@pytest.mark.parametrize("fault", ["stale", "stall"])
def test_release_on_fault(controller, fault):
    node, sim = controller
    while node.current_action:
        sim.tick(fault)
    assert all(msg.motors[node.thumb_long_flex_motor - 1].kp == 0 for msg in sim.sent)
    assert "已释放全部输出" in node.action_done_message
    assert not any(map(any, node.command_matrix))


def test_tracking_error_does_not_delay_cycle(controller):
    node, sim = controller
    for phase in ("thumb_opposition", "thumb_flexion", "thumb_return"):
        assert node.phase == phase
        while node.current_action and node.phase == phase:
            sim.tick("tracking_error")
    assert node.current_action == "3" and node.phase == "thumb_opposition"
    assert sim.now < 7.
    assert all(sim.sent[-2].motors[mid - 1].pos == 0. for mid in node.thumb_ids)


def test_return_stall_still_releases_output(controller):
    node, sim = controller
    while node.phase != "thumb_return":
        sim.tick()
    while node.current_action:
        sim.tick("stall")
    assert "停滞" in node.action_done_message
    assert not any(map(any, node.command_matrix))
