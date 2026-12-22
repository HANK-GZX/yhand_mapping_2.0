import csv
import json
import runpy
import sys
from collections import deque
from pathlib import Path
from threading import Lock
from types import MethodType, SimpleNamespace

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))

import motor_position_collect as collector
import right_ring_q_to_motor as ring


@pytest.mark.parametrize("target,final,delta,flags", [
    (-5, -5, -5, []),
    (-5, -2, 0, []),
    (-5, -1, 0, ["FINAL_OUT_OF_TOL"]),
    (-5, -10, 0, ["FINAL_OUT_OF_TOL"]),
    (-5, 0, 0, ["FINAL_OUT_OF_TOL", "SMALL_STEP"]),
    (-5, 2, 0, ["FINAL_OUT_OF_TOL", "REVERSE_STEP"]),
    (-5, 3, 6, ["FINAL_OUT_OF_TOL", "LARGE_TENSION_DELTA", "REVERSE_STEP"]),
    (5, 11, 0, ["FINAL_OUT_OF_TOL", "LARGE_STEP"]),
    (1.5, 2, 2, ["LARGE_TENSION_DELTA"]),
])
def test_quality_uses_signed_actual_target_interval(target, final, delta, flags):
    assert collector._point_quality(target, target, final, delta, (0, 0, 0), 5) == (target, target, final, flags)
    assert collector._point_quality(target, target, target, None, None, 5) == (None, None, None, [])


@pytest.mark.parametrize("strategy,timeout", [("T0", False), ("T1", False), ("T2", False), ("T2", True)])
def test_sweep_logs_actual_hold_commands_and_feedback(monkeypatch, tmp_path, strategy, timeout):
    mpt = collector.mpt
    frames = collector._SweepFrames()
    now = 1.
    defaults = dict(kp=[100.] * 28, kd=[5.] * 28, vel=[9.] * 28, ki=[.001] * 28, tor=[-.08] * 28)
    node = SimpleNamespace(
        hand="right", defaults_hand=defaults, _lock=Lock(), use_time_integral=True,
        integral_min_weight=mpt.INTEGRAL_MIN_WEIGHT, control_period_sec=mpt.CONTROL_PERIOD_SEC,
        _feedback_observer=frames.observe, _publish_observer=None, _last_published_command=None,
        latest_feedback=[mpt.MotorFeedback() for _ in range(28)], publisher=SimpleNamespace(publish=lambda _: None),
    )
    for name in ("_set_command_matrix_locked", "_feedback_cb", "_publish_cb", "_update_position_integral_locked",
                 "_apply_antagonist_release_current", "_arm_flexor_locked", "_build_idle_tension_matrix", "set_idle_tension_with_overrides",
                 "set_single_motor_position_target", "get_motor_feedback", "get_motor_feedback_sample",
                 "get_all_motor_feedback_sample", "set_watchdog_fallback_enabled", "is_feedback_stale",
                 "set_all_zero_output"):
        setattr(node, name, MethodType(getattr(mpt.MotorPositionTestNode, name), node))
    monkeypatch.setattr(mpt, "Motor", SimpleNamespace)
    monkeypatch.setattr(mpt, "YHandMsg", lambda: SimpleNamespace(pretightenforce=SimpleNamespace()))
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    monkeypatch.setattr(mpt, "_execute_all_zero", lambda node, **kwargs: "reached")

    def tick(dt):
        nonlocal now
        now += dt
        node._publish_cb()
        offset = 2.5 if strategy == "T2" else 1.
        if timeout and node._position_ramp and node._position_ramp[1].target == -3:
            offset = 5.
        motors = [SimpleNamespace(pos=row[0] + offset, vel=0., tor=row[2], kp=row[3], kd=row[4], error=0)
                  for row in node.command_matrix]
        node._feedback_cb(SimpleNamespace(motors=motors))
        frames.observe(now, node._last_published_command, node.latest_feedback)  # repeated timestamp

    clock = SimpleNamespace(monotonic=lambda: now, time=lambda: now, sleep=tick)
    monkeypatch.setattr(collector, "time", clock)
    monkeypatch.setattr(mpt, "time", clock)
    node._set_command_matrix_locked([[0.] * 5 for _ in range(28)])
    tick(.01)
    options = {} if strategy == "T2" else {"hold_strategy": strategy}
    collector._collect(node, "right", "index", {15: -6, 14: 0}, tmp_path, side_only=True, frames=frames, **options)
    path = next(tmp_path.glob("right/index/positions_side_*.csv"))
    directory = path.with_suffix("")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    with (directory / "frames.csv").open() as stream:
        data = list(csv.DictReader(stream))
    with (directory / "summary.csv").open() as stream:
        summary = list(csv.DictReader(stream))
    config = json.loads((directory / "config.json").read_text())
    assert config["hold_strategy"] == strategy
    assert (directory / config["samples_file"]).samefile(path)
    assert len(rows) == 4 and len(summary) == 2
    for baseline in (rows[0], rows[-1]):
        assert baseline["sample_mode"] == "home_reference"
        assert baseline["hold_strategy"] == "none" and baseline["sample_count"] == "0"
        assert baseline["arrival_feedback_ts"] == baseline["before_tension_ts"] == ""
    assert all(r["step_index"] != "0" for r in data)
    assert rows[-1]["target_step_deg"] == rows[-1]["actual_step_deg"] == ""
    assert len({r["feedback_ts"] for r in data}) == len(data)
    assert (config["step_deg"], config["side_step_deg"]) == (5., 3.)
    assert config["arrival_tol_deg"] == 3.
    assert config["zero_confirm_motor_ids"] == [1, 11, 14, 15, 17]
    assert config["motion_by_motor"]["15"]["antagonist_current_a"] == .04
    if timeout:
        missed = rows[1]
        assert missed["sample_mode"] == "arrival_timeout"
        assert missed["quality_flag"].split("|")[:2] == ["ARRIVAL_TIMEOUT", "FINAL_OUT_OF_TOL"]
        assert missed["sample_valid"] == "0" and missed["sample_count"] == "0"
        assert missed["hold_strategy"] == "none"
        assert missed["arrival_feedback_ts"] == missed["active_reached_pos_deg"] == missed["held_current_a"] == ""
        assert float(missed["final_error_deg"]) == 5.
        assert all(missed[f"motor_{mid}_pos"] for mid in range(1, 29))
        assert {r["phase"] for r in data if r["step_index"] == "1"} == {"move"}
        assert summary[0]["ARRIVAL_TIMEOUT"] == "1"
        assert rows[2]["arrival_step_deg"] == ""
    sample = rows[2]
    assert float(sample["arrival_integral_a"]) < 0
    assert sample["hold_strategy"] == strategy
    point = [r for r in data if r["step_index"] == "2"]
    assert [r["feedback_ts"] for r in point if r["phase"] == "arrival"] == [sample["arrival_feedback_ts"]]
    assert point[-1]["feedback_ts"] == sample["sample_feedback_ts"]
    tension = [r for r in point if r["phase"] in ("tension", "trim", "hold")]
    assert len(tension) == int(sample["sample_count"]) >= 150
    assert float(sample["sample_feedback_ts"]) - float(sample["before_tension_ts"]) >= 3.
    for frame in tension:
        assert float(frame["motor_15_cmd_vel"]) == 0.
        assert all(float(frame[f"motor_{mid}_cmd_current_a"]) == -.05 for mid in range(1, 29) if mid != 15)
        if strategy != "T0":
            assert float(frame["motor_15_cmd_pos"]) == -6.
            assert float(frame["motor_15_cmd_kp"]) == 100.
            assert float(frame["motor_15_cmd_kd"]) == 5.
            if strategy == "T1" or frame["phase"] == "tension":
                assert frame["motor_15_cmd_current_a"] == sample["initial_hold_current_a"] == sample["arrival_integral_a"]
        else:
            assert float(frame["motor_15_cmd_current_a"]) == -.05
            assert float(frame["motor_15_cmd_kp"]) == 0.
    if strategy == "T2":
        assert {f["phase"] for f in tension} == {"tension", "trim", "hold"}
        assert float(sample["trim_delta_a"]) == pytest.approx(-.045, abs=.001)
        assert {f["motor_15_cmd_current_a"] for f in tension if f["phase"] == "hold"} == {sample["held_current_a"]}
    if strategy == "T0":
        assert sample["sample_valid"] == "0"
        assert sample["quality_flag"] == "FINAL_OUT_OF_TOL|LARGE_TENSION_DELTA|SMALL_STEP"
        assert summary[0]["FINAL_OUT_OF_TOL"] == "2" and summary[0]["final_nonprogress"] == "2"
        assert float(summary[0]["p95_abs_tension_delta_deg"]) == 6.
    else:
        assert sample["sample_valid"] == "1" and sample["quality_flag"] == ""
        assert summary[0]["valid"] == ("2" if timeout else "3")
        assert float(summary[0]["max_abs_tension_delta_deg"]) == 0.


def test_interrupted_tension_keeps_fault_frame_without_a_sample(tmp_path, monkeypatch):
    frames = collector._SweepFrames()
    feedback = [collector.mpt.MotorFeedback(pos=0., error=0) for _ in range(28)]
    node = SimpleNamespace(get_all_motor_feedback_sample=lambda: (feedback, collector.time.monotonic()))

    def tension(commands):
        feedback[-1].error = 7
        now = collector.time.monotonic()
        frames.observe(now, (1, now, list(commands.values())), feedback)

    node.set_single_motor_position_target = lambda mid, target, overrides: tension(
        {i: overrides.get(i, [target, 0., 0., 400., 20.]) for i in range(1, 29)})
    monkeypatch.setattr(collector.mpt, "_execute_all_zero", lambda node, **kwargs: "reached")
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)

    def move(node, mid, target, *, on_reached, moving_overrides):
        on_reached()
        return {"result": "reached", "reached_pos": target, "position_error": 0.}

    monkeypatch.setattr(collector, "_move_single_motor", move)
    with pytest.raises(RuntimeError, match="故障"):
        collector._collect(node, "right", "index", {15: -5, 14: 0}, tmp_path, side_only=True, frames=frames)
    path = next(tmp_path.glob("right/index/positions_side_*.csv"))
    with path.open() as stream:
        baseline, = csv.DictReader(stream)
        assert baseline["sample_mode"] == "home_reference"
    with (path.with_suffix("") / "frames.csv").open() as stream:
        fault, = csv.DictReader(stream)
    assert fault["feedback_valid"] == "0" and fault["motor_28_error"] == "7"


@pytest.mark.parametrize("strategy", ["auto", "T0", "T1", "T2"])
@pytest.mark.parametrize("hand", ["left", "right"])
@pytest.mark.parametrize("finger", ["index", "middle"])
def test_launch_hold_strategy_and_index_defaults(monkeypatch, tmp_path, strategy, hand, finger):
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path))
    from launch import LaunchContext
    launch = runpy.run_path(str(PACKAGE / "launch" / "motor_position_collect_launch.py"))
    context = LaunchContext()
    context.launch_configurations.update(target_hand=hand, finger=finger, hold_strategy=strategy,
                                         boundary_path="", output_dir="", motor_endpoints="", index_stabilize="auto",
                                         side_only="false", combo_test="false", flexion_order="all",
                                         combo_model="linear", combo_extensor_mode="position")
    setup = launch["_launch_setup"]
    monkeypatch.setitem(setup.__globals__, "run_path", lambda _: {
        "motor_position_actions": lambda hand, program, args, **kwargs: args})
    args = setup(context)
    monkeypatch.setattr(sys, "argv", ["collect", "--hand", hand, *args])
    parsed = collector._parse_args()
    assert parsed.index_stabilize == (strategy == "auto")
    assert parsed.hold_strategy == ("T2" if strategy == "auto" else strategy)
    if strategy == "auto":
        for order in collector.FLEXION_ORDERS:
            context.launch_configurations.update(flexion_order=order, start_group="3")
            ordered = setup(context)
            assert "--index-stabilize" not in ordered
            assert ordered[ordered.index("--flexion-order") + 1] == order
            monkeypatch.setattr(sys, "argv", ["collect", "--hand", hand, *ordered])
            assert collector._parse_args().start_group == 3
        context.launch_configurations.update(flexion_order="all", resume_csv="previous.csv")
        resumed = setup(context)
        assert resumed[resumed.index("--flexion-order") + 1] == "shallow_then_deep"
        assert resumed[resumed.index("--resume-csv") + 1] == "previous.csv"
        assert "--index-stabilize" not in resumed
        context.launch_configurations.update(resume_csv="", side_only="true")
        with pytest.raises(ValueError, match="start_group"):
            setup(context)
        context.launch_configurations["start_group"] = "1"
        assert setup(context) == ["--finger", finger, "--side-only"]
        context.launch_configurations.update(side_only="false", combo_test="true")
        if (hand, finger) != ("right", "index"):
            with pytest.raises(ValueError, match="combo_test"):
                setup(context)
    else:
        context.launch_configurations["index_stabilize"] = "true"
        with pytest.raises(ValueError, match="hold_strategy"):
            setup(context)


@pytest.mark.parametrize("intervals", [[.01] * 20, [.02] * 10, [.015, .045, .06, .08]])
def test_r0_integrates_elapsed_time_per_motor(intervals):
    mpt = collector.mpt
    node = SimpleNamespace(_lock=Lock(), _zero_feedback=None, last_feedback_ts=1.0)
    for name in ("_set_command_matrix_locked", "start_absolute_zero", "_update_absolute_zero_locked"):
        setattr(node, name, MethodType(getattr(mpt.MotorPositionTestNode, name), node))
    node.latest_feedback = [mpt.MotorFeedback(pos=10., error=0) for _ in range(mpt.MOTOR_COUNT)]
    node.latest_feedback[1].pos = -200.

    def sample(dt):
        node.last_feedback_ts += dt
        node._update_absolute_zero_locked(node.latest_feedback)
        return node.command_matrix[0][2]

    node.start_absolute_zero(profile="R0")
    assert sample(0) == 0
    for dt in intervals:
        sample(dt)
    assert node.command_matrix[0][2] == pytest.approx(-.1)
    assert node.command_matrix[1][2] == mpt.ZERO_INTEGRAL_LIMIT
    assert sample(.2) == pytest.approx(-.1)
    node.latest_feedback[0].error = 1
    assert sample(.01) == 0
    node.latest_feedback[0].error = 0
    assert sample(.01) == 0
    assert sample(.01) == pytest.approx(-.005)
    node.start_absolute_zero(profile="R0")
    assert sample(.01) == pytest.approx(-.005)


@pytest.mark.parametrize("hand", ["left", "right"])
@pytest.mark.parametrize("scenario,expected", [
    ("thumb_offset", "reached"), ("index_offset", "timeout"), ("index_drift", "hold_outside"),
    ("other_stall", "zero_stall_failed"), ("thumb_fault", "fault"),
])
def test_collect_index_zero_confirms_only_index_and_keeps_hand_guards(monkeypatch, hand, scenario, expected):
    mpt = collector.mpt
    now = 1.
    feedback = [mpt.MotorFeedback(pos=0., tor=0., error=0) for _ in range(28)]
    motors = collector.HAND_MOTOR_MAP[hand]
    thumb = motors["thumb"]["opposition"]
    side = motors["index"]["adduction"]
    other_ext = motors["middle"]["extensor"]
    feedback[thumb - 1].pos = 12.
    feedback[other_ext - 1].pos = 8.
    if scenario == "index_offset":
        feedback[side - 1].pos = 3.01
    if scenario == "other_stall":
        feedback[other_ext - 1].tor = .49

    node = SimpleNamespace(hand=hand, _lock=Lock(), latest_feedback=feedback, last_feedback_ts=now,
                           control_period_sec=.01, feedback_received=True, **mpt.hand_zero_options(hand, .5))
    for name in ("_set_command_matrix_locked", "start_absolute_zero", "_update_absolute_zero_locked",
                 "get_all_motor_feedback_sample", "absolute_zero_feedback", "is_feedback_stale",
                 "set_watchdog_fallback_enabled", "set_all_zero_output"):
        setattr(node, name, MethodType(getattr(mpt.MotorPositionTestNode, name), node))

    def tick(dt):
        nonlocal now
        now += dt
        zero = node._zero_feedback
        if zero is None and scenario == "other_stall":
            assert dt == mpt.ZERO_OUTPUT_RELEASE_SEC
            assert not any(map(any, node.command_matrix))
            node.last_feedback_ts = now
            return
        assert isinstance(zero, mpt.FourFingerZero) and zero.ramp is not None
        assert set(zero.motor_ids) == set(motors["index"].values())
        assert len(node.command_matrix) == 28 and node.command_matrix[thumb - 1][3] == mpt.ZERO_KP
        zero.advance(node.command_matrix, now, node.last_feedback_ts)
        if now >= 2.:
            if scenario == "index_drift":
                feedback[side - 1].pos = 4.
            if scenario == "thumb_fault":
                feedback[thumb - 1].error = 7
        node.last_feedback_ts = now
        node._update_absolute_zero_locked(feedback)

    monkeypatch.setattr(mpt, "time", SimpleNamespace(monotonic=lambda: now, sleep=tick))
    monkeypatch.setattr(mpt.rclpy, "ok", lambda: True)
    if expected == "zero_stall_failed":
        monkeypatch.setattr(collector, "time", mpt.time)
        assert collector._home_for_collection(node, hand, "index", retry_shallow=True) == expected
        assert 6. <= now < 7.  # Two 2s stall windows and two 0.5s releases, starting at 1s.
    elif expected == "fault":
        with pytest.raises(RuntimeError, match="故障"):
            collector._collection_zero(node, hand, "index")
    else:
        assert collector._collection_zero(node, hand, "index") == expected
    if expected == "reached":
        assert 1. + mpt.FLEXOR_RELEASE_HOLD_SEC < now < 1. + mpt.ZERO_TIMEOUT_SEC
        assert node.command_matrix[thumb - 1][0] == 0.
        assert node.command_matrix[thumb - 1][2] < 0.
        assert feedback[thumb - 1].pos == 12.
    else:
        assert not any(map(any, node.command_matrix))


def test_other_finger_resume_preserves_index_stability_window():
    mpt = collector.mpt
    feedback = [mpt.MotorFeedback(pos=0., tor=0., error=0) for _ in range(28)]
    zero = mpt.FourFingerZero(feedback, 3., .5, confirm_motor_ids=(1, 11, 14, 15, 17))
    zero.extensor_windows[9] = deque(maxlen=mpt.ZERO_STABLE_FRAMES)
    matrix = [[0.] * 5 for _ in feedback]
    for _ in range(mpt.ZERO_STABLE_FRAMES):
        zero.record((fb.pos, fb.error) for fb in feedback)
        zero.integrate(matrix, .01)
    assert 9 not in zero.extensor_windows
    assert zero.consecutive == mpt.ZERO_STABLE_FRAMES


def test_right_ring_zero_confirmation_checks_only_ring_motors():
    mpt = collector.mpt
    node = SimpleNamespace(_lock=Lock(), _zero_feedback=None, last_feedback_ts=0.0)
    for name in ("_set_command_matrix_locked", "start_absolute_zero", "_update_absolute_zero_locked"):
        setattr(node, name, MethodType(getattr(mpt.MotorPositionTestNode, name), node))
    node.latest_feedback = [mpt.MotorFeedback(pos=10.0, error=1) for _ in range(mpt.MOTOR_COUNT)]
    for motor_id in ring.MOTORS:
        node.latest_feedback[motor_id - 1] = mpt.MotorFeedback(pos=3.0, error=0)

    node.start_absolute_zero(tolerance_deg=3.0, confirm_motor_ids=ring.MOTORS)
    assert node.command_matrix == [[0.0, 0.0, 0.0, mpt.ZERO_KP, mpt.ZERO_KD]] * mpt.MOTOR_COUNT
    for _ in range(mpt.ZERO_CONFIRMATIONS):
        node._update_absolute_zero_locked(node.latest_feedback)
    feedback = node._zero_feedback
    assert feedback.consecutive == mpt.ZERO_CONFIRMATIONS
    assert {line.split()[0] for line in feedback.report().splitlines()[1:]} == {"M03", "M07", "M08", "M24"}

    extensor = node.latest_feedback[ring.EXTENSOR - 1]
    for pos, error in ((3.01, 0), (0.0, 1), (None, 0)):
        extensor.pos, extensor.error = 3.0, 0
        node._update_absolute_zero_locked(node.latest_feedback)
        assert feedback.consecutive >= 1
        extensor.pos, extensor.error = pos, error
        node._update_absolute_zero_locked(node.latest_feedback)
        assert feedback.consecutive == 0

    extensor.pos, extensor.error = 3.0, 0
    node.start_absolute_zero(tolerance_deg=3.0, profile="R0")
    node._update_absolute_zero_locked(node.latest_feedback)
    assert node._zero_feedback.consecutive == 0
    assert len(node._zero_feedback.report().splitlines()) == mpt.MOTOR_COUNT + 1


@pytest.mark.parametrize("endpoint,expected", [
    (-43.5, [0, -5, -10, -15, -20, -25, -30, -35, -40, -43.5]),
    (-20, [0, -5, -10, -15, -20]),
    (21, [0, 5, 10, 15, 20, 21]),
    (4, [0, 4]),
    (0, [0]),
])
def test_targets_include_signed_boundary_without_duplicates(endpoint, expected):
    assert list(collector._sweep_targets(endpoint)) == expected


def test_reverse_sweep_starts_at_positive_boundary():
    assert list(collector._sweep_targets(25, toward_zero=True)) == [25, 20, 15, 10, 5, 0]
    assert list(collector._sweep_targets(450, toward_zero=True)) == list(range(450, -1, -5))


@pytest.mark.parametrize("boundary,expected", [
    (-500., list(range(-20, -501, -20))),
    (-190., [*range(-20, -181, -20), -190]),
    (-15.5, [-15.5]),
    (0., []),
])
def test_flexion_conditions_include_boundary(boundary, expected):
    assert list(collector._flexion_conditions(boundary)) == expected


@pytest.mark.parametrize("start,baseline,expected", [
    (138.6, 82.62, [130., 120., 110., 100., 90., 82.62]),
    (100., 80., [90., 80.]), (83., 82.62, [82.62]), (82., 82., []),
    (81., 82., []), (3.5, 0., [0.]), (42.5, 40., [40.]),
])
def test_extensor_return_ends_at_measured_group_baseline(start, baseline, expected):
    assert list(collector._extensor_return_targets(start, baseline)) == expected


def test_recorded_endpoints_use_raw_bounds_and_current_motor_ids(tmp_path):
    path = tmp_path / "boundary_models.json"
    combo = {
        "finger": "little", "status": "ok", "model_id": "little_flex", "direction": "in",
        "axes": {"x_motor": 27, "y_motor": 4, "z_motor": None},
        "stats": {"x_min": -43, "y_min": -12},
        "x_grid": [-60, 0], "y_min": [-20],
    }
    path.write_text(json.dumps({"hand": "right", "combos": {"little_flex_in": combo}}))
    assert collector._recorded_endpoints(path, "right", "little") == {27: -43.0, 4: -12.0}

    combo["axes"]["x_motor"] = 6
    path.write_text(json.dumps({"hand": "right", "combos": {"little_flex_in": combo}}))
    with pytest.raises(ValueError, match="当前映射"):
        collector._recorded_endpoints(path, "right", "little")


@pytest.mark.parametrize("combo", [False, True])
def test_collection_controller_profile(monkeypatch, combo):
    args = ["collect", "--hand", "right", "--finger", "index"]
    if combo:
        args.append("--combo-test")
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(collector.rclpy, "init", lambda **kwargs: None)

    class StopBeforeHardware(Exception):
        pass

    def inspect_node(**kwargs):
        assert kwargs["use_time_integral"] is (not combo)
        assert kwargs["zero_profile"] == "C"
        assert kwargs["zero_tolerance_deg"] == 3.
        assert kwargs["zero_extensor_kd"] == 5.
        assert kwargs["flexor_release_resume"]
        assert kwargs["four_finger_zero_limit"] == collector.mpt.zero_current_limit(PACKAGE / "config" / "motor_parameter.json")
        profile = kwargs["defaults_hand"]
        path = PACKAGE / "config" / "motor_parameter.json"
        expected = collector.mpt._load_defaults_from_json(path, single_motor=not combo)["right"]
        assert profile == expected
        original = collector.mpt._load_defaults_from_json(path)["right"]
        assert collector._auxiliary_pd(profile) == (original["kp"], original["kd"])
        raise StopBeforeHardware

    monkeypatch.setattr(collector.mpt, "MotorPositionTestNode", inspect_node)
    with pytest.raises(StopBeforeHardware):
        collector.main()


def test_collection_switches_to_all_motor_tension_and_records_post_tension_positions(tmp_path, monkeypatch):
    elapsed = 0.0
    target = 0.0
    active_ramp = None
    tension_start = None
    zero_calls = []
    moves = []
    mpt = collector.mpt

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds
        if active_ramp is not None:
            active_ramp.advance(elapsed, elapsed, max_step_sec=mpt.CONTROL_PERIOD_SEC)

    def return_to_zero(node, *, tolerance_deg, confirm_motor_ids, **kwargs):
        assert confirm_motor_ids == (4, 6, 25, 27)
        assert tolerance_deg == 3.0
        nonlocal target, tension_start
        target, tension_start = 0., None
        zero_calls.append(len(moves))
        return "reached"

    def move(motor_id, position, *, moving, ramp, overrides, antagonist_current_a, payout_limits_deg=None):
        nonlocal target, tension_start, active_ramp
        assert antagonist_current_a == .04
        assert moving is True
        assert ramp.velocity_ff_scale == 1.0
        assert ramp.release_ki == 0.15
        assert ramp.motion_ki is None and ramp.phase_ki is None
        active_ramp = ramp
        target = position
        tension_start = None
        moves.append((motor_id, position))

    def tension(overrides):
        nonlocal tension_start, active_ramp
        assert active_ramp.final_ts is not None
        active_ramp = None
        assert list(overrides) == list(range(1, 29))
        assert all(row == [0.0, 0.0, -0.05, 0.0, 0.0] for row in overrides.values())
        tension_start = elapsed

    def all_feedback():
        # The real frame after the three-second deadline contains a different position.
        position = target + 2.0 if tension_start is not None and elapsed - tension_start >= 3.0 else target
        return [mpt.MotorFeedback(pos=position, error=0) for _ in range(28)], elapsed

    clock = SimpleNamespace(monotonic=lambda: elapsed, time=lambda: elapsed, sleep=sleep)
    monkeypatch.setattr(collector, "time", clock)
    monkeypatch.setattr(mpt, "time", clock)
    monkeypatch.setattr(mpt, "_execute_all_zero", return_to_zero)
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    node = SimpleNamespace(
        hand="right", flexor_stop_reason="",
        set_watchdog_fallback_enabled=lambda _: None,
        is_feedback_stale=lambda: False,
        set_single_motor_position_target=move,
        set_idle_tension_with_overrides=tension,
        get_motor_feedback_sample=lambda _: (mpt.MotorFeedback(pos=target, error=0), elapsed),
        get_motor_feedback=lambda _: mpt.MotorFeedback(pos=target, error=0),
        get_all_motor_feedback_sample=all_feedback,
    )

    collector._collect(node, "right", "little", {25: -12.5, 27: 0, 6: 0, 4: 0}, tmp_path, hold_strategy="T0")

    assert zero_calls == [0, 3, 3, 3]
    assert moves == [(25, -5), (25, -10), (25, -12.5)]
    with next((tmp_path / "right" / "little").glob("*.csv")).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 7
    rows = [r for r in rows if r["sample_mode"] != "home_reference"]
    assert len(rows) == len(moves)
    assert [float(row["active_reached_pos_deg"]) for row in rows] == [pos for _, pos in moves]
    for motor_id in range(1, 29):
        assert [float(row[f"motor_{motor_id}_pos_before_tension_deg"]) for row in rows] == [p for _, p in moves]
        assert all(float(row[f"motor_{motor_id}_tension_delta_deg"]) == 2 for row in rows)
        assert [float(row[f"motor_{motor_id}_pos"]) for row in rows] == [pos + 2.0 for _, pos in moves]
        assert [float(row[f"motor_{motor_id}_delta_from_zero_deg"]) for row in rows] == [pos + 2. for _, pos in moves]


@pytest.mark.parametrize("hand,finger,sweeps,sample_count", [
    ("right", "index", ((1, -500, -5), (11, 450, -5), (17, -190, -5), (15, -30, -3), (14, -30, -3)), 253),
    ("right", "middle", ((16, -500, -5), (9, 430, -5), (2, -190, -5), (23, -30, -3), (10, -30, -3)), 249),
    ("left", "middle", ((2, -500, -5), (23, 430, -5), (16, -190, -5), (9, -30, -3), (24, -30, -3)), 249),
    ("right", "ring", ((3, -500, -5), (24, 430, -5), (8, -30, -3), (7, -30, -3)), 210),
    ("left", "ring", ((17, -500, -5), (10, 430, -5), (22, -30, -3), (21, -30, -3)), 210),
])
@pytest.mark.parametrize("extensor_offset", [-2.0, 15.0, -30.0])
def test_sweep_order_and_extensor_handoff(tmp_path, monkeypatch, hand, finger, sweeps, sample_count, extensor_offset):
    endpoints = collector._resolve_endpoints(
        SimpleNamespace(hand=hand, motor_endpoints="", boundary_path=""), finger, tmp_path,
    )
    assert list(endpoints.items()) == [(motor_id, end) for motor_id, end, _ in sweeps]
    (flexor_id, flexor_end, flexor_step), (extensor_id, extensor_start, extensor_step), *remaining = sweeps
    extensor_after_flex = extensor_start + extensor_offset
    events = []
    positions = [0.0] * 28
    tension_samples = []

    def reset(_node, *, tolerance_deg, confirm_motor_ids, profile, **kwargs):
        assert profile == "C"
        assert confirm_motor_ids == tuple(sorted(collector.HAND_MOTOR_MAP[hand][finger].values()))
        assert tolerance_deg == 3.0
        events.append("zero")
        positions[:] = [0.0] * 28
        return "reached"

    def move(_node, motor_id, target, *, on_reached, moving_overrides=None):
        events.append((motor_id, target))
        if motor_id == extensor_id:
            assert target <= positions[extensor_id - 1]
        positions[motor_id - 1] = target
        if motor_id == flexor_id and target == flexor_end:
            positions[extensor_id - 1] = extensor_after_flex
        on_reached()
        return {"result": "reached", "reached_pos": target, "position_error": 0.0}

    def sample(_node, *, hold):
        if hold is not None:
            assert hold.strategy == "T2"
        tension_samples.append(positions.copy())
        return tension_samples[-1], collector.time.monotonic()

    def tension(_commands):
        if hand == "right" and finger == "index":
            positions[13] += 0.25

    monkeypatch.setattr(collector.mpt, "_execute_all_zero", reset)
    monkeypatch.setattr(collector, "_move_single_motor", move)
    monkeypatch.setattr(collector, "_sample_after_tension", sample)
    node = SimpleNamespace(
        set_single_motor_position_target=lambda mid, target, overrides: tension(overrides),
        get_all_motor_feedback_sample=lambda: (
            [collector.mpt.MotorFeedback(pos=pos, error=0) for pos in positions], collector.time.monotonic()
        ),
    )

    flexor_targets = range(0, flexor_end - 1, flexor_step)

    collector._collect(node, hand, finger, endpoints, tmp_path)

    expected = ["zero", *((flexor_id, target) for target in flexor_targets[1:])]
    if extensor_offset > 3.0:
        expected.append((extensor_id, extensor_start))
    for target in range(extensor_start + extensor_step, -1, extensor_step):
        if target > extensor_after_flex:
            sample_count -= 1
        else:
            expected.append((extensor_id, target))
    for motor_id, end, step in remaining:
        expected.append("zero")
        expected.extend((motor_id, target) for target in range(step, end, step))
        expected.append((motor_id, end))
    expected.append("zero")
    assert events == expected
    assert len(tension_samples) == sample_count - 1 - len(remaining)
    with next((tmp_path / hand / finger).glob("*.csv")).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == sample_count
    transition = rows[len(flexor_targets)]
    assert float(transition["target_pos_deg"]) == extensor_start
    if extensor_offset < -3.0:
        assert transition["sample_valid"] == "0"
        assert transition["quality_flag"] == "ARRIVAL_OUT_OF_TOL|FINAL_OUT_OF_TOL"
    if extensor_offset <= 3.0:
        assert transition["sample_mode"] == "deep_flex_transition"
        assert float(transition[f"motor_{extensor_id}_delta_from_zero_deg"]) == extensor_after_flex
    else:
        assert transition["sample_mode"] == "position_move"
        assert float(transition[f"motor_{extensor_id}_pos"]) == extensor_start
    if hand == "right" and finger == "index":
        assert rows[0]["sample_mode"] == "home_reference"
        for row in rows:
            if row["sample_mode"] in ("deep_flex_transition", "home_reference"):
                assert row["motor_14_pos_before_tension_deg"] == row["motor_14_tension_delta_deg"] == ""
            else:
                assert float(row["motor_14_tension_delta_deg"]) == 0.25


@pytest.mark.parametrize("zero_results", [
    ("reached",),
    ("timeout", "reached"),
    ("timeout", "timeout"),
    ("hold_outside",),
    ("hold_unstable",),
    ("zero_stall",),
    ("guard_stop",),
    ("feedback_stale",),
])
def test_stabilized_index_applies_side_assists_and_stages_shallow_tension(monkeypatch, tmp_path, zero_results):
    positions = [0.0] * 28
    moves = {}
    holds = {}
    zero_tolerances = []
    release_delays = []
    shallow_events = []
    active_shallow_target = None

    def reset(_node, *, tolerance_deg, confirm_motor_ids, profile, **kwargs):
        assert profile == "C" and confirm_motor_ids == (1, 11, 14, 15, 17)
        zero_tolerances.append(tolerance_deg)
        stage = len(zero_tolerances) - 2
        result = zero_results[stage] if 0 <= stage < len(zero_results) else "reached"
        if result == "zero_stall":
            raise collector.mpt.MotorStall("M11 回零停滞")
        if result == "reached":
            positions[:] = [0.0] * 28
        return result

    def move(_node, motor_id, target, *, on_reached, moving_overrides=None):
        nonlocal active_shallow_target
        active_shallow_target = target if motor_id == 17 else None
        positions[motor_id - 1] = target
        if motor_id == 1:
            positions[10] = 10.0 - 2.0 * target
            positions[13] = target
            positions[14] = -2.0 * target
        if moving_overrides:
            moves[motor_id, target] = moving_overrides
        if motor_id == 17:
            assert moving_overrides is None
            shallow_events.append(("reached", target))
            positions[0] = target * 0.75
        on_reached()
        return {"result": "reached", "reached_pos": target, "position_error": 0.0}

    def hold(motor_id, target, *, overrides):
        holds[motor_id, target] = overrides
        if motor_id == 17:
            shallow_events.append(("hold", target))

    def sample(_node, *, duration_sec=3.0, hold=None):
        if duration_sec == 3.0 and hold is not None:
            assert hold.strategy == "T2"
        if active_shallow_target is not None:
            shallow_events.append(("sample", duration_sec))
            positions[0] -= 0.25
        return positions.copy(), collector.time.monotonic()

    def tension_motor(mid, current):
        shallow_events.append(("tension", mid, current))
        positions[mid - 1] -= 2.0

    def feedback(mid):
        return collector.mpt.MotorFeedback(pos=positions[mid - 1], error=0)

    node = SimpleNamespace(
        defaults_hand={"kp": [500.0] * 28, "kd": [10.0] * 28},
        get_motor_feedback=feedback,
        set_all_zero_output=lambda: None,
        get_all_motor_feedback_sample=lambda: ([feedback(i) for i in range(1, 29)], collector.time.monotonic()),
        set_idle_tension_with_overrides=lambda _: None,
        set_single_motor_position_target=hold,
        set_motor_tension_current=tension_motor,
    )
    monkeypatch.setattr(collector.mpt, "_execute_all_zero", reset)
    monkeypatch.setattr(collector, "_move_single_motor", move)
    monkeypatch.setattr(collector, "_sample_after_tension", sample)
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    monkeypatch.setattr(collector.time, "sleep", release_delays.append)
    endpoints = {1: -10.0, 11: 20.0, 17: -10.0, 15: 0.0, 14: 0.0}
    expected_tolerances = [3.0] * (1 + len(zero_results) + zero_results.count("zero_stall"))
    expected_delays = [collector.mpt.ZERO_OUTPUT_RELEASE_SEC for result in zero_results if result in collector.ZERO_FLAGS]
    if zero_results[-1] in ("guard_stop", "feedback_stale"):
        with pytest.raises(RuntimeError, match=zero_results[-1]):
            collector._collect(node, "right", "index", endpoints, tmp_path, index_stabilize=True)
        assert zero_tolerances == expected_tolerances
        assert release_delays == expected_delays
        with next((tmp_path / "right" / "index").glob("positions_stabilized_*.csv")).open() as stream:
            assert {row["active_motor_id"] for row in csv.DictReader(stream)} == {"1", "11"}
        return
    collector._collect(node, "right", "index", endpoints, tmp_path, index_stabilize=True)

    assert zero_tolerances == expected_tolerances + [3.0] * 3
    assert release_delays == expected_delays
    assert moves[11, 15.0] == {14: [-3.75, 0.0, -0.05, 100.0, 10.0],
                              15: [7.5, 0.0, -0.05, 100.0, 10.0]}
    assert moves[11, 0.0][14][0] == 0.0
    for (motor, target), assist in moves.items():
        assert motor not in holds[motor, target]
        assert all(holds[motor, target][mid] == row for mid, row in assist.items())
    expected_events = []
    for target in (-5.0, -10.0):
        expected_events.extend([("reached", target), ("hold", target), ("sample", 0.5),
                                ("tension", 1, -0.05), ("sample", 3.0)])
        first_hold = holds[17, target]
        assert 17 not in first_hold
        assert first_hold[1] == [0.0] * 5
        for mid in (11, 14, 15):
            assert first_hold[mid] == [0.0, 0.0, -0.05, 0.0, 0.0]
    assert shallow_events == expected_events
    with next((tmp_path / "right" / "index").glob("positions_stabilized_*.csv")).open() as stream:
        rows = {(int(row["active_motor_id"]), float(row["target_pos_deg"])): row
                for row in csv.DictReader(stream)}
    assert rows[11, 15.0]["motor_14_assist_target_deg"] == "-3.75"
    assert rows[11, 15.0]["hold_strategy"] == rows[1, -10.0]["hold_strategy"] == "T2"
    shallow_row = rows[17, -10.0]
    assert shallow_row["zero_status"] == rows[17, 0.]["zero_status"] == zero_results[-1]
    if zero_results[-1] != "reached":
        assert collector.ZERO_FLAGS[zero_results[-1]] in rows[17, 0.]["quality_flag"]
        assert rows[17, 0.]["sample_valid"] == "0"
        assert shallow_row["sample_valid"] == "1"
        assert rows[15, 0.]["zero_status"] == "reached"
    assert shallow_row["hold_strategy"] == "T2"
    assert shallow_row["sample_mode"] == "staged_tension"
    assert shallow_row["motor_1_assist_target_deg"] == ""
    assert float(shallow_row["motor_1_pos_before_tension_deg"]) == -7.5
    assert float(shallow_row["motor_1_pos_before_deep_tension_deg"]) == -7.75
    assert float(shallow_row["motor_1_pos"]) == -10.0
    assert rows[1, -10.0]["motor_14_assist_target_deg"] == ""
    assert rows[1, -10.0]["motor_1_pos_before_deep_tension_deg"] == ""


def test_shallow_zero_retry_stops_on_motor_fault(monkeypatch):
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    monkeypatch.setattr(collector.time, "sleep", lambda _: None)
    feedback = [collector.mpt.MotorFeedback(pos=0.0, error=0)] * 28
    feedback[13] = collector.mpt.MotorFeedback(pos=-2.0, error=7)
    node = SimpleNamespace(get_all_motor_feedback_sample=lambda: (feedback, collector.time.monotonic()))
    monkeypatch.setattr(collector.mpt, "_execute_all_zero", lambda *args, **kwargs: "timeout")
    with pytest.raises(RuntimeError, match=r"异常通道 \[14\]"):
        collector._home_for_collection(node, "right", "index", retry_shallow=True)


def test_zero_timeout_does_not_resume_without_new_feedback(monkeypatch):
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    monkeypatch.setattr(collector.time, "sleep", lambda _: None)
    monkeypatch.setattr(collector.mpt, "_execute_all_zero", lambda *args, **kwargs: "timeout")
    before = collector.time.monotonic()
    feedback = [collector.mpt.MotorFeedback(pos=1., error=0)] * 28
    node = SimpleNamespace(get_all_motor_feedback_sample=lambda: (feedback, before))
    with pytest.raises(RuntimeError, match="未收到新反馈"):
        collector._home_for_collection(node, "right", "index")


@pytest.mark.parametrize("selected_order,interrupt", [
    (None, None), (None, "flexion"), (None, "return"), (None, "timeouts"), (None, "zero"), (None, "stalls"),
    ("shallow_then_deep", None), ("deep_then_shallow", None),
    ("shallow_then_deep", "resume"), ("deep_then_shallow", "resume"),
])
def test_index_flexion_orders_use_assisted_extensor_return(tmp_path, monkeypatch, selected_order, interrupt):
    positions = [0.0] * 28
    events = []
    passive = {1: {-20: -3.0, -40: -18.0, -43: -24.5}, 17: {-20: -6.5, -40: -20.05, -44: -5.0}}

    def zero(_node, *, tolerance_deg, confirm_motor_ids, profile, **kwargs):
        assert profile == "C" and confirm_motor_ids == (1, 11, 14, 15, 17)
        assert tolerance_deg == 3.0
        events.append("zero")
        positions[:] = [0.0] * 28
        return "hold_unstable" if interrupt == "zero" else "reached"

    def move_first(_node, mid, target, *, on_reached, moving_overrides=None):
        events.append(("move", mid, target))
        if interrupt == "stalls" and (mid, target) == (1, -20.):
            return {"result": "flexor_stall", "positions": positions.copy()}
        if interrupt == "timeouts" and (mid, target) in ((1, -20.), (11, 30.)):
            return {"result": "timeout"}
        if mid == 11:
            assert moving_overrides == {
                14: [pytest.approx(target * 0.10), 0.0, -0.05, 100.0, 10.0],
                15: [pytest.approx(-target * 0.05), 0.0, -0.05, 100.0, 10.0],
            }
            if interrupt == "return" and target == 30.0:
                return {"result": "feedback_stale"}
        elif interrupt == "stalls" and mid == 17:
            assert target == -20. and moving_overrides[1][0] == -40.
            set_extensor_feedback(43.)
        else:
            assert moving_overrides is None
        on_reached()
        return {"result": "reached"}

    def hold_extensor(mid, target, *, overrides):
        assert mid == 11 and mid not in overrides
        assert overrides[1] == overrides[17] == [0.0, 0.0, -0.05, 0.0, 0.0]
        assert overrides[14][0] == pytest.approx(target * 0.10)
        assert overrides[15][0] == pytest.approx(-target * 0.05)
        set_extensor_feedback(target)
        events.append(("extensor_hold", target))

    def set_extensor_feedback(pos):
        positions[10], positions[13], positions[14] = pos, pos * 0.10, -pos * 0.05

    def command(commands, *, integral_limits, moving_flexor):
        assert set(commands) == set(range(1, 29))
        assert set(integral_limits.values()) == {collector.mpt.SINGLE_MOTOR_INTEGRAL_LIMIT_A}
        extensor_current = commands[11][2]
        assert extensor_current == (0.04 if moving_flexor else -0.05)
        assert commands[11] == [0.0, 0.0, extensor_current, 0.0, 0.0]
        for mid, row in commands.items():
            if mid in integral_limits:
                assert row[3:] == [500.0, 10.0]
                positions[mid - 1] = row[0]
            elif mid != 11:
                assert row == [0.0, 0.0, -0.05, 0.0, 0.0]
        first = next(iter(integral_limits))
        if len(integral_limits) == 1:
            second = 17 if first == 1 else 1
            positions[second - 1] = passive[first][positions[first - 1]]
            set_extensor_feedback(4.0 - positions[first - 1] * .25)
        elif not moving_flexor and 0. in (positions[0], positions[16]):
            set_extensor_feedback(18.)  # Second-axis zero differs from the passive reference.
        events.append(("hold", tuple((mid, positions[mid - 1]) for mid in integral_limits), extensor_current))

    def sample(_node, targets, *, on_reached=None):
        assert all(positions[mid - 1] == target for mid, target in targets.items())
        if interrupt == "stalls" and targets == {1: -40., 17: -10.}:
            return positions.copy(), ["FLEXOR_STALL"]
        if interrupt == "flexion" and targets == {1: -20.0, 17: -30.0}:
            raise RuntimeError("反馈超时")
        if on_reached is not None:
            set_extensor_feedback(45.0)
            on_reached(positions.copy())
            set_extensor_feedback(43.0)
        return positions.copy(), []

    node = SimpleNamespace(
        defaults_hand={"vel": [0.0] * 28, "kp": [500.0] * 28, "kd": [10.0] * 28},
        set_idle_tension_with_overrides=command,
        set_single_motor_position_target=hold_extensor,
        get_all_motor_feedback_sample=lambda: (
            [collector.mpt.MotorFeedback(pos=pos, error=0) for pos in positions], collector.time.monotonic()
        ),
    )
    monkeypatch.setattr(collector.mpt, "_execute_all_zero", zero)
    monkeypatch.setattr(collector, "_move_single_motor", move_first)
    monkeypatch.setattr(collector, "_sample_flexion_order_targets", sample)
    def sample_return(_node, *, hold):
        assert hold.motor_id == 11 and hold.strategy == "T2"
        return positions.copy(), collector.time.monotonic()

    monkeypatch.setattr(collector, "_sample_after_tension", sample_return)

    endpoints = {1: -43.0, 17: -44.0}
    if interrupt == "zero":
        monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
        monkeypatch.setattr(collector.time, "sleep", lambda _: None)
        collector._collect_flexion_orders(node, "right", "index", endpoints, tmp_path)
        with next(tmp_path.glob("right/index/positions_flexion_order_*.csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        assert {r["zero_status"] for r in rows} == {"hold_unstable"}
        assert {r["flexion_order"] for r in rows} == set(collector.FLEXION_ORDERS)
        assert {r["quality_flag"] for r in rows if r["direction"] == "reference"} == {"ZERO_HOLD_UNSTABLE"}
        assert all(r["sample_valid"] == "1" for r in rows if r["direction"] != "reference")
        assert events[-1] == "zero"
        return
    if interrupt == "resume":
        collector._collect_flexion_orders(node, "right", "index", endpoints, tmp_path,
                                          selected_order=selected_order, start_group=2)
        with next(tmp_path.glob("right/index/positions_flexion_order_*.csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        first = 17 if selected_order == "shallow_then_deep" else 1
        assert events[:2] == ["zero", ("move", first, -40.)]
        assert {r["flexion_order"] for r in rows} == {selected_order}
        assert [r["condition_index"] for r in rows if r["direction"] == "reference"] == ["2", "3"]
        assert rows[0]["condition_target_deg"] == "-40.0" and rows[1]["sweep_target_deg"] == "0.0"
        return
    if interrupt == "stalls":
        collector._collect_flexion_orders(node, "right", "index", endpoints, tmp_path, selected_order="deep_then_shallow")
        with next(tmp_path.glob("right/index/positions_flexion_order_*.csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        assert rows[0]["sample_mode"] == "condition_stall"
        assert rows[1]["condition_index"] == "2"
        assert rows[3]["sample_mode"] == "flexor_stall"
        for row in (rows[0], rows[3]):
            assert row["quality_flag"] == "FLEXOR_STALL" and row["sample_valid"] == "0"
        assert rows[4]["sweep_target_deg"] == "-20.0" and rows[4]["sample_valid"] == "1"
        return
    if interrupt == "timeouts":
        collector._collect_flexion_orders(node, "right", "index", endpoints, tmp_path, selected_order="deep_then_shallow")
        with next(tmp_path.glob("right/index/positions_flexion_order_*.csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        assert rows[0]["sample_mode"] == "condition_timeout"
        assert rows[0]["quality_flag"] == "ARRIVAL_TIMEOUT|FINAL_OUT_OF_TOL"
        assert rows[0]["sample_valid"] == "0" and rows[1]["condition_index"] == "2"
        missed = next(i for i, r in enumerate(rows) if r["sweep_target_deg"] == "30.0")
        assert "ARRIVAL_TIMEOUT" in rows[missed]["quality_flag"]
        assert rows[missed + 1]["sample_valid"] == "1"
        assert rows[-1]["condition_index"] == "3" and rows[-1]["sweep_target_deg"] == "14.75"
        return
    if interrupt:
        error = "反馈超时" if interrupt == "flexion" else "M11 伸肌回程目标 30° 未到位"
        with pytest.raises(RuntimeError, match=f"第 1 组.*{error}"):
            collector._collect_flexion_orders(node, "right", "index", endpoints, tmp_path)
        with next(tmp_path.glob("right/index/positions_flexion_order_*.csv")).open(newline="") as stream:
            expected_samples = [("reference", ""), ("flexion", "0.0"), ("flexion", "-10.0"), ("flexion", "-20.0")]
            if interrupt == "return":
                expected_samples.extend([("flexion", "-30.0"), ("flexion", "-40.0"), ("flexion", "-44.0"), ("return", "40.0")])
            assert [(r["direction"], r["sweep_target_deg"]) for r in csv.DictReader(stream)] == expected_samples
        return
    collector._collect_flexion_orders(node, "right", "index", endpoints, tmp_path, selected_order=selected_order)

    returns = {-20.: [40, 30, 20, 10, 9], -40.: [40, 30, 20, 14],
               -43.: [40, 30, 20, 14.75], -44.: [40, 30, 20, 15]}
    groups = [
        ("deep_then_shallow", 1, condition, 17, start, [0., -10., -20., -30., -40., -44.], returns[condition])
        for condition, start in [(-20., -3.), (-40., -18.), (-43., -24.5)]
    ] + [
        ("shallow_then_deep", 17, condition, 1, start, [0., -10., -20., -30., -40., -43.], returns[condition])
        for condition, start in [(-20., -6.5), (-40., -20.05), (-44., -5.)]
    ]
    expected = []
    with next(tmp_path.glob("right/index/positions_flexion_order_*.csv")).open(newline="") as stream:
        rows = iter(csv.DictReader(stream))
        for order, first, condition, second, start, forward, backward in groups:
            if selected_order and order != selected_order:
                continue
            expected.extend(["zero", ("move", first, condition), ("hold", ((first, condition),), -0.05)])
            baseline = next(rows)
            assert baseline["sample_mode"] == "condition_baseline"
            assert baseline["direction"] == "reference"
            assert baseline["flexion_order"] == order
            assert float(baseline["sweep_start_pos_deg"]) == start
            assert float(baseline["motor_11_pos"]) == backward[-1]
            for target in forward:
                releases_extensor = target < 0
                moving_current = 0.04 if releases_extensor else -0.05
                held_targets = ((first, condition), (second, target))
                expected.append(("hold", held_targets, moving_current))
                row = next(rows)
                assert float(row["motor_11_moving_cmd_current_a"]) == moving_current
                if releases_extensor:
                    expected.append(("hold", held_targets, -0.05))
                    assert float(row["motor_11_pos_before_tension_deg"]) == 45.0
                    assert float(row["motor_11_pos"]) == 43.0
                else:
                    assert row["motor_11_pos_before_tension_deg"] == ""
                assert row["sample_mode"] == "position_move"
                assert row["direction"] == "flexion"
                assert float(row["condition_target_deg"]) == condition
                assert float(row["sweep_target_deg"]) == target
                assert float(row[f"motor_{second}_delta_from_condition_deg"]) == target - start
            for step, target in enumerate(backward, start=len(forward) + 1):
                expected.extend([("move", 11, target), ("extensor_hold", target)])
                row = next(rows)
                assert row["sample_mode"] == "extensor_return"
                assert row["direction"] == "return"
                assert row["sweep_motor_id"] == "11"
                assert row["condition_error_deg"] == ""
                assert int(row["step_index"]) == step
                assert float(row["sweep_target_deg"]) == target
                assert float(row["motor_11_pos"]) == target
                assert float(row["motor_14_assist_target_deg"]) == pytest.approx(target * 0.10)
                assert float(row["motor_15_assist_target_deg"]) == pytest.approx(-target * 0.05)
        assert next(rows, None) is None
    assert events == expected + ["zero"]


@pytest.mark.parametrize("condition_offset", [0.0, 3.0, 3.01])
def test_flexion_order_requires_both_targets_to_hold_on_fresh_feedback(monkeypatch, condition_offset):
    elapsed = 0.0
    targets = {1: -10.0, 17: -20.0}
    switches = []

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds

    def feedback():
        result = [collector.mpt.MotorFeedback(pos=0.0, error=0)] * 28
        result[0] = collector.mpt.MotorFeedback(pos=-10.0 + condition_offset, error=0)
        result[16] = collector.mpt.MotorFeedback(pos=-20.0, error=0)
        return result, elapsed

    def on_reached(_positions):
        switches.append(elapsed)

    monkeypatch.setattr(collector, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep))
    monkeypatch.setattr(collector.mpt, "time", collector.time)
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    releases = []
    node = SimpleNamespace(get_all_motor_feedback_sample=feedback, flexor_stop_reason="",
                           set_all_zero_output=lambda: releases.append(elapsed))
    result, flags = collector._sample_flexion_order_targets(node, targets, on_reached=on_reached)
    assert result[0] == -10.0 + condition_offset and result[16] == -20.0
    if condition_offset > 3.0:
        assert elapsed >= collector.mpt.SINGLE_MOTOR_TIMEOUT_SEC
        assert switches == [] and releases == [elapsed]
        assert flags == ["ARRIVAL_TIMEOUT", "FINAL_OUT_OF_TOL"]
    else:
        assert flags == [] and releases == []
        arrival_time = collector.mpt.ARRIVAL_CONFIRM_FRAMES * collector.mpt.LEGACY_CONTROL_PERIOD_SEC
        assert switches == [pytest.approx(arrival_time)]
        assert elapsed - switches[0] == pytest.approx(collector.TENSION_SEC, abs=collector.mpt.LEGACY_CONTROL_PERIOD_SEC)


def test_order_hold_drift_is_flagged_without_restarting_window(monkeypatch):
    elapsed = 0.
    def tick(dt):
        nonlocal elapsed
        elapsed += dt

    def feedback():
        offset = 4. if 1. < elapsed < 2. else 0.
        return [collector.mpt.MotorFeedback(pos=offset, error=0)] * 28, elapsed

    clock = SimpleNamespace(monotonic=lambda: elapsed, sleep=tick)
    monkeypatch.setattr(collector, "time", clock)
    monkeypatch.setattr(collector.mpt, "time", clock)
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    node = SimpleNamespace(get_all_motor_feedback_sample=feedback, flexor_stop_reason="")
    positions, flags = collector._sample_flexion_order_targets(node, {1: 0., 17: 0.})
    assert positions[0] == 0. and flags == ["HOLD_OUT_OF_TOL"]
    assert elapsed == pytest.approx(3.6, abs=.021)


@pytest.mark.parametrize("age,error,message", [(2.0, 0, "反馈超时"), (0.0, 7, "故障")])
def test_arrival_timeout_still_aborts_on_invalid_feedback(tmp_path, monkeypatch, age, error, message):
    feedback = [collector.mpt.MotorFeedback(pos=0., error=0) for _ in range(28)]
    node = SimpleNamespace(get_all_motor_feedback_sample=lambda: (feedback, collector.time.monotonic()))

    def timeout(node, mid, target, **kwargs):
        feedback[27].error = error
        node.get_all_motor_feedback_sample = lambda: (feedback, collector.time.monotonic() - age)
        return {"result": "timeout"}

    monkeypatch.setattr(collector.mpt, "_execute_all_zero", lambda node, **kwargs: "reached")
    monkeypatch.setattr(collector, "_move_single_motor", timeout)
    with pytest.raises(RuntimeError, match=message):
        collector._collect(node, "right", "index", {15: -10, 14: 0}, tmp_path, side_only=True)
    with next(tmp_path.glob("right/index/positions_side_*.csv")).open() as stream:
        assert [r["sample_mode"] for r in csv.DictReader(stream)] == ["home_reference"]


@pytest.mark.parametrize("age,error,message", [(2.0, 0, "反馈超时"), (0.0, 7, "故障")])
def test_tension_rejects_bad_feedback(monkeypatch, age, error, message):
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    node = SimpleNamespace(get_all_motor_feedback_sample=lambda: (
        [collector.mpt.MotorFeedback(pos=0.0, error=error)] * 28,
        collector.time.monotonic() - age,
    ))
    with pytest.raises(RuntimeError, match=message):
        collector._sample_after_tension(node)


@pytest.mark.parametrize("zero_status", ["reached", "timeout", "hold_outside", "hold_unstable"])
def test_side_only_repeats_index_adduction_and_abduction(tmp_path, monkeypatch, zero_status):
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    monkeypatch.setattr(collector.time, "sleep", lambda _: None)
    endpoints = collector._resolve_endpoints(
        SimpleNamespace(hand="right", motor_endpoints="", boundary_path=""), "index", tmp_path, side_only=True,
    )
    assert endpoints == {15: -30, 14: -30}
    events = []

    def reset(_node, *, tolerance_deg, confirm_motor_ids, profile, **kwargs):
        assert profile == "C" and confirm_motor_ids == (1, 11, 14, 15, 17)
        assert tolerance_deg == 3.0
        events.append("zero")
        return zero_status

    def move(_node, motor_id, target, *, on_reached, moving_overrides=None):
        events.append((motor_id, target))
        on_reached()
        return {"result": "reached", "reached_pos": target, "position_error": 0.0}

    monkeypatch.setattr(collector.mpt, "_execute_all_zero", reset)
    monkeypatch.setattr(collector, "_move_single_motor", move)
    monkeypatch.setattr(collector, "_sample_after_tension", lambda _, hold: ([0.0] * 28, collector.time.monotonic()))
    node = SimpleNamespace(set_single_motor_position_target=lambda mid, target, overrides: 0., get_all_motor_feedback_sample=lambda: (
        [collector.mpt.MotorFeedback(pos=0.0, error=0)] * 28, collector.time.monotonic()))
    collector._collect(node, "right", "index", endpoints, tmp_path, side_only=True)

    assert events == ["zero", *((15, target) for target in range(-3, -31, -3)), "zero",
                      *((14, target) for target in range(-3, -31, -3)), "zero"]
    with next((tmp_path / "right" / "index").glob("positions_side_*.csv")).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 22
    assert {r["zero_status"] for r in rows} == {zero_status}
    assert rows[0]["quality_flag"] == collector.ZERO_FLAGS.get(zero_status, "")
    assert [int(row["active_motor_id"]) for row in rows] == [15] * 11 + [14] * 11


@pytest.mark.parametrize("u,v,previous_u,previous_v,leaders", [
    (-30, 0, 0, 0, {17}),
    (0, 0, -30, 0, {11}),
    (-30, -60, -30, -30, {17, 1}),
    (-30, -30, -30, -60, {17, 11}),
])
def test_index_combo_position_targets_and_directional_gains(u, v, previous_u, previous_v, leaders):
    reference = {17: 0.5, 1: -0.3, 11: 0.4}
    defaults = {"kp": [500.0] * 28, "kd": [10.0] * 28}
    commands = collector._combo_commands(reference, defaults, u, v, previous_u, previous_v)
    assert {mid for mid, row in commands.items() if row[3]} == {17, 1, 11}
    assert {mid for mid, row in commands.items() if row[3] == 500.0} == leaders
    assert [commands[mid][0] for mid in (17, 1, 11)] == pytest.approx([
        0.5 + u, -0.3 + 1.10 * u + v, 0.4 - 0.95 * u - 0.77 * v,
    ])
    assert all(row[2] == 0 for row in commands.values())


@pytest.mark.parametrize("extensor_mode", ["position", "tension"])
def test_quadratic_combo_targets_match_the_fitted_model(extensor_mode):
    reference = {17: 0.5, 1: -0.3, 11: 0.4}
    defaults = {"kp": [500.0] * 28, "kd": [10.0] * 28}
    commands = collector._combo_commands(reference, defaults, -30, -60, -30, -30,
                                         model="quadratic_interaction", extensor_mode=extensor_mode)
    assert commands[17][0] == -29.5
    assert commands[1][0] == -93.3
    if extensor_mode == "tension":
        assert commands[11] == [0.0, 0.0, -0.05, 0.0, 0.0]
    else:
        assert commands[11] == pytest.approx([97.586257787, 0.0, 0.0, 100.0, 10.0])


@pytest.mark.parametrize("model,extensor_mode", [
    ("linear", "position"),
    ("quadratic_interaction", "position"),
    ("quadratic_interaction", "tension"),
])
@pytest.mark.parametrize("zero_status", ["reached", "timeout"])
def test_index_combo_logs_hold_and_peak_feedback(tmp_path, monkeypatch, model, extensor_mode, zero_status):
    elapsed = 0.0
    started = None
    positions = [0.0] * 28
    commands_sent = []

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds

    def command(rows):
        nonlocal started
        started = elapsed
        commands_sent.append(rows)
        positions[:] = [rows[mid][0] for mid in range(1, 29)]
        if extensor_mode == "tension":
            positions[10] = 5.0 - 0.7 * (positions[0] + positions[16])

    def feedback():
        current = -0.20 if started is not None and elapsed - started < 0.5 else -0.05
        return [collector.mpt.MotorFeedback(pos=pos, tor=current, error=0) for pos in positions], elapsed

    def reset(_node, *, tolerance_deg, confirm_motor_ids, profile, **kwargs):
        assert profile == "C" and confirm_motor_ids == (1, 11, 14, 15, 17)
        assert tolerance_deg == 3.0
        return zero_status

    clock = SimpleNamespace(monotonic=lambda: elapsed, time=lambda: elapsed, sleep=sleep)
    monkeypatch.setattr(collector.mpt, "time", clock)
    monkeypatch.setattr(collector, "time", clock)
    monkeypatch.setattr(collector.mpt, "_execute_all_zero", reset)
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    node = SimpleNamespace(set_idle_tension_with_overrides=command, get_all_motor_feedback_sample=feedback)
    defaults = {"kp": [500.0] * 28, "kd": [10.0] * 28}

    collector._test_index_combo(node, defaults, tmp_path, model=model, extensor_mode=extensor_mode)

    with next((tmp_path / "right" / "index").glob("combo_*.csv")).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 11 and len(commands_sent) == 10
    assert [(float(row["u_deg"]), float(row["v_deg"])) for row in rows] == [
        (0, 0), (-30, 0), (-60, 0), (-30, 0), (0, 0),
        (-30, 0), (-30, -30), (-30, -60), (-30, -30), (-30, 0), (0, 0),
    ]
    assert 30.0 <= elapsed < 31.0
    assert {row["zero_status"] for row in rows} == {zero_status}
    assert rows[0]["quality_flag"] == collector.ZERO_FLAGS.get(zero_status, "")
    assert all(row["sample_valid"] == "1" and not row["quality_flag"] for row in rows[1:])
    assert rows[0]["direction"] == "reference"
    assert rows[7]["direction"] == "flexion"
    assert rows[8]["direction"] == "return"
    if extensor_mode == "tension":
        assert float(rows[7]["motor_11_model_pos_deg"]) == pytest.approx(97.186257787)
        assert float(rows[7]["model_residual_deg"]) == pytest.approx(-6.086257787)
    assert rows[0]["motor_11_peak_abs_current_a"] == ""
    for row in rows[1:]:
        assert row["combo_model"] == model
        assert row["extensor_mode"] == extensor_mode
        if extensor_mode == "position":
            assert float(row["model_residual_deg"]) == pytest.approx(0.0)
        for mid in (17, 1, 11):
            if mid == 11 and extensor_mode == "tension":
                assert row["motor_11_target_deg"] == row["motor_11_error_deg"] == ""
                assert float(row["motor_11_kp"]) == 0.0
            else:
                assert float(row[f"motor_{mid}_error_deg"]) == 0.0
            assert float(row[f"motor_{mid}_current_a"]) == -0.05
            assert float(row[f"motor_{mid}_peak_abs_current_a"]) == 0.20


def test_legacy_node_without_hand_zero_options_uses_r1():
    mpt = collector.mpt
    node = SimpleNamespace(hand="right", _lock=Lock(), _zero_feedback=None, last_feedback_ts=1.,
                           latest_feedback=[mpt.MotorFeedback(pos=0., error=0) for _ in range(28)])
    for name in ("_set_command_matrix_locked", "start_absolute_zero", "_update_absolute_zero_locked"):
        setattr(node, name, MethodType(getattr(mpt.MotorPositionTestNode, name), node))
    node.start_absolute_zero()
    profile = node._zero_feedback
    assert isinstance(profile, mpt.ProfiledZero) and profile.ramp is None
    assert profile.tolerance == mpt.ZERO_TOLERANCE_DEG == 7.
    assert collector.COLLECTION_ZERO_TOLERANCE_DEG == 3.

    def sample(pos):
        node.last_feedback_ts += .01
        node.latest_feedback[0].pos = pos
        node._update_absolute_zero_locked(node.latest_feedback)
        return node.command_matrix[0][2]

    assert sample(-200.) == 0.
    assert sample(-200.) == pytest.approx(.015)
    assert sample(5.) == pytest.approx(.0075)
    assert sample(30.) == 0.
    for i in range(40):
        sample(2. if i % 2 else 0.)
        assert profile.consecutive < 30
    for offset in (3.7904, 7., -7.):
        for _ in range(30):
            sample(offset)
        assert profile.consecutive >= 30
    sample(7.01)
    assert profile.consecutive == 0


@pytest.mark.parametrize("hand,finger,deep,shallow,ext,abd,add", [
    ("right", "index", 1, 17, 11, 14, 15),
    ("left", "index", 15, 3, 25, 28, 1),
    ("right", "middle", 16, 2, 9, 10, 23),
    ("left", "middle", 2, 16, 23, 24, 9),
])
def test_dual_flexor_collection_mapping(monkeypatch, tmp_path, hand, finger, deep, shallow, ext, abd, add):
    positions = [0.] * 28
    endpoints = {deep: -10., shallow: -10., ext: 20., abd: -5., add: -5.}
    joins = []
    assisted = []

    def home(node, **kwargs):
        assert set(kwargs["confirm_motor_ids"]) == set(endpoints)
        positions[:] = [0.] * 28
        return "reached"

    def move(node, mid, target, *, on_reached, moving_overrides=None):
        positions[mid - 1] = target
        if mid == deep:
            positions[ext - 1] = -2 * target
            positions[abd - 1] = target
            positions[add - 1] = -target
        if mid == ext:
            assert set(moving_overrides) == {abd, add}
            assert all(row[2:] == [-.05, 100., 10.] for row in moving_overrides.values())
            assisted.append(target)
        on_reached()
        return {"result": "reached", "reached_pos": target, "position_error": 0.}

    def hold(mid, target, *, overrides):
        if mid == shallow:
            assert overrides[deep] == [0.] * 5
        if mid == ext:
            assert overrides[abd][3] == overrides[add][3] == 100.
        return 0.

    def command(rows, *, integral_limits, moving_flexor):
        assert set(integral_limits) <= {deep, shallow}
        if len(integral_limits) == 1:
            positions[ext - 1] = 6.5 if deep in integral_limits else 8.25
        if moving_flexor:
            assert rows[ext][2] == .04
            positions[ext - 1] = 20.
        for mid in integral_limits:
            positions[mid - 1] = rows[mid][0]

    def sample(node, targets, *, on_reached=None):
        if on_reached:
            on_reached(positions.copy())
        return positions.copy(), []

    node = SimpleNamespace(
        hand=hand, defaults_hand={"kp": [500.] * 28, "kd": [10.] * 28, "vel": [0.] * 28},
        get_all_motor_feedback_sample=lambda: (
            [collector.mpt.MotorFeedback(pos=p, error=0) for p in positions], collector.time.monotonic()),
        set_single_motor_position_target=hold, set_idle_tension_with_overrides=command,
        set_motor_tension_current=lambda mid, current: joins.append((mid, current)),
    )
    monkeypatch.setattr(collector.mpt, "_execute_all_zero", home)
    monkeypatch.setattr(collector, "_move_single_motor", move)
    monkeypatch.setattr(collector, "_sample_flexion_order_targets", sample)
    monkeypatch.setattr(collector, "_sample_after_tension",
                        lambda node, **kwargs: (positions.copy(), collector.time.monotonic()))
    def run(args, selected_finger, resolved, defaults, output):
        assert args.hand == hand and selected_finger == finger and resolved == endpoints
        assert args.index_stabilize and not args.flexion_order
        collector._collect(node, args.hand, selected_finger, resolved, output, index_stabilize=True)
        collector._collect_flexion_orders(node, args.hand, selected_finger, resolved, output)

    monkeypatch.setattr(collector, "_run_ros", run)
    monkeypatch.setattr(sys, "argv", ["collect", "--hand", hand, "--finger", finger,
                                    "--motor-endpoints", json.dumps(endpoints), "--index-stabilize",
                                    "--output-dir", str(tmp_path)])
    assert collector.main() == 0
    assert joins == [(deep, -.05)] * 2
    assert assisted == [15., 10., 5., 0.] + [10., 6.5] + [10., 8.25]
    directory = tmp_path / hand / finger
    with next(directory.glob("positions_stabilized_*.csv")).open() as stream:
        rows = list(csv.DictReader(stream))
    first = next(r for r in rows if r["target_pos_deg"] == "15.0")
    assert float(first[f"motor_{abd}_assist_target_deg"]) == -7.5
    assert float(first[f"motor_{add}_assist_target_deg"]) == 7.5
    assert f"motor_{deep}_pos_before_deep_tension_deg" in first

    with next(directory.glob("positions_flexion_order_*.csv")).open() as stream:
        rows = list(csv.DictReader(stream))
    assert {(r["hand"], r["finger"]) for r in rows} == {(hand, finger)}
    assert {(int(r["condition_motor_id"]), int(r["sweep_motor_id"])) for r in rows
            if r["direction"] == "flexion"} == {(deep, shallow), (shallow, deep)}
    assert {int(r["sweep_motor_id"]) for r in rows if r["sample_mode"] == "extensor_return"} == {ext}
    assert f"motor_{ext}_moving_cmd_current_a" in rows[0]


@pytest.mark.parametrize("hand,finger,flexors,other", [
    ("left", "index", {15: -500, 3: -190}, {25: 370, 1: -30, 28: -90}),
    ("left", "little", {13: -500}, {11: -20, 20: -10, 18: -15}),
    ("right", "little", {27: -500}, {25: -20, 6: -10, 4: -15}),
])
def test_flexor_defaults_with_manual_endpoints(tmp_path, hand, finger, flexors, other):
    args = SimpleNamespace(hand=hand, motor_endpoints=json.dumps(other), boundary_path="")
    assert collector._resolve_endpoints(args, finger, tmp_path) == {**other, **flexors}
    mid = next(iter(flexors))
    args.motor_endpoints = json.dumps({**other, mid: -170})
    assert collector._resolve_endpoints(args, finger, tmp_path) == {**other, **flexors, mid: -170}

@pytest.mark.parametrize("hand", ["left", "right"])
@pytest.mark.parametrize("finger", collector.FINGER_ORDER)
def test_side_endpoints_are_fixed_for_both_sweep_modes(tmp_path, hand, finger):
    motors = collector.HAND_MOTOR_MAP[hand][finger]
    expected = {motors["adduction"]: -30., motors["abduction"]: -30.}
    args = SimpleNamespace(hand=hand, motor_endpoints="", boundary_path="")
    assert collector._resolve_endpoints(args, finger, tmp_path, side_only=True) == expected
    args.motor_endpoints = json.dumps({mid: 10. for mid in motors.values() if mid not in expected})
    resolved = collector._resolve_endpoints(args, finger, tmp_path)
    assert {mid: resolved[mid] for mid in expected} == expected


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("finger", ["index", "middle"])
def test_collection_payout_cutoff_and_rearm(hand, finger, monkeypatch):
    mpt = collector.mpt
    ids = collector.HAND_MOTOR_MAP[hand][finger]
    ext, deep, shallow = (ids[k] for k in ("extensor", "flex_deep", "flex_shallow"))
    node = SimpleNamespace(
        hand=hand, _lock=Lock(), flexor_current_limit=.5,
        defaults_hand=dict(kp=[100.] * 28, kd=[5.] * 28, vel=[0.] * 28, ki=[0.] * 28),
        latest_feedback=[mpt.MotorFeedback(pos=0., error=0) for _ in range(28)],
        _feedback_observer=None, use_time_integral=False,
    )
    for name in ("_set_command_matrix_locked", "_feedback_cb", "_apply_antagonist_release_current",
                 "_arm_flexor_locked", "_update_position_integral_locked", "set_single_motor_position_target",
                 "_build_idle_tension_matrix", "set_idle_tension_with_overrides"):
        setattr(node, name, MethodType(getattr(mpt.MotorPositionTestNode, name), node))

    def start(node, mid, target, **options):
        node.set_single_motor_position_target(
            mid, target, moving=True, overrides=options["moving_overrides"],
            antagonist_current_a=options["antagonist_current_a"],
            payout_limits_deg=options.get("payout_limits_deg"))

    monkeypatch.setattr(mpt, "_execute_single_motor_to_target", start)
    motors = [SimpleNamespace(pos=0., vel=0., tor=0., kp=0., kd=0., error=0) for _ in range(28)]
    collector._move_single_motor(node, ext, 0., on_reached=None)
    node._command_sent = True
    for pos, current in [(100., .04), (179.9, .04), (180., 0.), (179., 0.), (181., 0.)]:
        motors[shallow - 1].pos = pos
        node._feedback_cb(SimpleNamespace(motors=motors))
        assert node.command_matrix[shallow - 1][2] == current
        assert node.command_matrix[deep - 1][2] == .04
        assert node.command_matrix[ext - 1][3] == 100.
    collector._move_single_motor(node, ext, 0., on_reached=None)
    assert node.command_matrix[shallow - 1][2] == 0.
    node.latest_feedback[shallow - 1].pos = 90.
    collector._move_single_motor(node, ext, 0., on_reached=None)
    assert node.command_matrix[shallow - 1][2] == .04
    for mid in (deep, shallow):
        collector._move_single_motor(node, mid, -20., on_reached=None)
        assert node.command_matrix[ext - 1][2] == .04
        assert not node._payout_limits_deg
    node.defaults_hand["tor"] = [-.05] * 28
    collector._set_flexion_order_targets(node, {deep: -20., shallow: -30.},
                                         {ext: [0., 0., .04, 0., 0.]}, moving_flexor=shallow)
    assert node.command_matrix[ext - 1][2] == .04


def test_flexor_stall_skips_tension_and_advances(monkeypatch, tmp_path):
    mpt = collector.mpt
    feedback = [mpt.MotorFeedback(pos=0., tor=0., error=0) for _ in range(28)]
    node = SimpleNamespace(hand="right", stall_log=tmp_path / "stalls.csv",
                           set_single_motor_position_target=lambda *args, **kwargs: 0.,
                           set_all_zero_output=lambda: calls.append("release"),
                           get_all_motor_feedback_sample=lambda: (feedback, collector.time.monotonic()))
    guard = mpt.FlexorPayout(1, -5., [11], .5, 500.)
    matrix = [[0.] * 5 for _ in feedback]
    feedback[0].tor = -.49
    for i in range(51):
        reason = guard.update(matrix, feedback, i / 100.)
    assert isinstance(reason, mpt.MotorStall)
    calls = []

    def move(node, mid, target, **kwargs):
        calls.append(target)
        node.flexor_stop_reason = reason if target == -5. else ""
        mpt.check_flexor_stop(node)
        feedback[mid - 1].pos = target
        kwargs["on_reached"]()
        return {"result": "reached", "reached_pos": target, "position_error": 0.}

    monkeypatch.setattr(collector, "_sweep_roles", lambda *args: ["flex_deep"])
    monkeypatch.setattr(mpt, "_execute_all_zero", lambda *a, **kw: calls.append("home") or "reached")
    monkeypatch.setattr(mpt, "_execute_single_motor_to_target", move)
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    monkeypatch.setattr(collector.time, "sleep", lambda _: None)
    monkeypatch.setattr(collector, "_sample_after_tension",
                        lambda node, hold: collector._collection_feedback(node, "test"))
    collector._collect(node, "right", "index", {1: -10.}, tmp_path, final_home=False)
    assert calls == ["home", -5., "release", "home", -10.]
    with next(tmp_path.glob("right/index/positions_*.csv")).open() as stream:
        _, missed, following = csv.DictReader(stream)
    assert missed["sample_mode"] == "flexor_stall" and missed["hold_strategy"] == "none"
    assert "FLEXOR_STALL" in missed["quality_flag"] and "ARRIVAL_TIMEOUT" not in missed["quality_flag"]
    assert missed["sample_valid"] == "0" and following["target_pos_deg"] == "-10.0"
    assert "FLEXOR_STALL" in node.stall_log.read_text()
    node.flexor_stop_reason = reason
    _, flags = collector._sample_flexion_order_targets(node, {1: -5., 17: -10.})
    assert flags == ["FLEXOR_STALL"]
    node.flexor_stop_reason = "M01 屈曲期间反馈无效"
    with pytest.raises(RuntimeError, match="反馈无效"):
        collector._sample_flexion_order_targets(node, {1: -5., 17: -10.})

@pytest.mark.parametrize("start,expected", [(1, -20.), (10, -190.), (11, None)])
def test_shallow_first_resume_before_ros(monkeypatch, tmp_path, start, expected):
    monkeypatch.setattr(sys, "argv", ["collect", "--hand", "right", "--finger", "index",
                                    "--flexion-order", "shallow_then_deep", "--start-group", str(start),
                                    "--output-dir", str(tmp_path)])
    called = []

    def offline(args, finger, endpoints, defaults, output):
        assert not args.index_stabilize and args.flexion_order == "shallow_then_deep"
        assert endpoints[1] == -500. and endpoints[17] == -190.
        called.append(next(collector._flexion_conditions(endpoints[17], args.start_group)))

    monkeypatch.setattr(collector, "_run_ros", offline)
    assert collector.main() == (1 if expected is None else 0)
    assert called == ([] if expected is None else [expected])


def test_resume_original_stabilized_entry_appends_only_shallow_first(tmp_path, monkeypatch):
    directory = tmp_path / "right/index"
    directory.mkdir(parents=True)
    path = directory / "positions_flexion_order_old.csv"
    columns = collector._flexion_columns("right", "index")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerow(dict(hand="right", finger="index", flexion_order="deep_then_shallow",
                             condition_index=91, step_index=104, condition_target_deg=-455.))
    original = path.read_bytes()
    monkeypatch.setattr(sys, "argv", ["collect", "--hand", "right", "--finger", "index", "--index-stabilize",
                                    "--output-dir", str(tmp_path), "--resume-csv", path.name])
    calls = []

    def simulate(args, finger, endpoints, defaults, output):
        assert not args.index_stabilize and args.flexion_order == "shallow_then_deep"
        calls.append(args.start_group)
        node = SimpleNamespace(defaults_hand=dict(vel=[0.] * 28, kp=[100.] * 28, kd=[5.] * 28),
                               set_idle_tension_with_overrides=lambda *a, **kw: None,
                               set_single_motor_position_target=lambda *a, **kw: 0.)
        collector._collect_flexion_orders(node, args.hand, finger, endpoints, output,
                                         selected_order=args.flexion_order, start_group=args.start_group,
                                         resume_stream=args.resume_stream)

    monkeypatch.setattr(collector, "_run_ros", simulate)
    monkeypatch.setattr(collector, "_home_for_collection", lambda *a, **kw: "reached")
    def move(node, mid, target, *, on_reached, moving_overrides=None):
        on_reached()
        return {"result": "reached"}

    monkeypatch.setattr(collector, "_move_single_motor", move)
    positions = [0.] * 28
    positions[10] = 20.
    monkeypatch.setattr(collector, "_collection_feedback", lambda *a: ([0.] * 28, 0.))
    monkeypatch.setattr(collector, "_sample_flexion_order_targets",
                        lambda node, targets, **kw: (positions if len(targets) == 2 else [5.] * 28, []))
    monkeypatch.setattr(collector, "_sample_after_tension", lambda node, hold: ([hold.target] * 28, 0.))
    assert collector.main() == 0
    appended = path.read_bytes()
    assert appended.startswith(original)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 + 10 * (1 + 51 + 2)
    assert {r["sweep_motor_id"] for r in rows[1:] if r["direction"] == "return"} == {"11"}
    assert {r["flexion_order"] for r in rows[1:]} == {"shallow_then_deep"}
    assert rows[1]["condition_target_deg"] == "-20.0" and rows[-1]["condition_target_deg"] == "-190.0"
    assert collector.main() == 1  # Duplicate groups must be rejected before ROS starts.
    assert calls == [1] and path.read_bytes() == appended


@pytest.mark.parametrize("problem", ["header", "hand", "truncated", "missing_newline"])
def test_invalid_resume_file_is_untouched(tmp_path, problem):
    path = tmp_path / "old.csv"
    columns = collector._flexion_columns("right", "index")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        if problem != "header":
            writer.writeheader()
        writer.writerow(dict(hand="left" if problem == "hand" else "right", finger="index",
                             flexion_order="deep_then_shallow", condition_index=91))
        if problem == "truncated":
            stream.write("123,right,index\n")
    if problem == "missing_newline":
        path.write_bytes(path.read_bytes().rstrip())
    before = path.read_bytes()
    with pytest.raises(ValueError):
        with collector._resume_flexion_csv(path, "right", "index", "shallow_then_deep", 1):
            pytest.fail("invalid recording accepted")
    assert path.read_bytes() == before


@pytest.mark.parametrize("outcome", ["reached", "timeout", "hold_outside", "hold_unstable", "stall", "feedback_stale"])
def test_zero_stall_only_one_extra_home(monkeypatch, tmp_path, outcome):
    mpt = collector.mpt
    events = []
    feedback = [mpt.MotorFeedback(pos=0., tor=0., error=0) for _ in range(28)]
    node = SimpleNamespace(stall_log=tmp_path / "stalls.csv",
                           set_all_zero_output=lambda: events.append("release"),
                           get_all_motor_feedback_sample=lambda: (feedback, collector.time.monotonic()))

    def home(node, **options):
        assert options["profile"] == "C" and options["confirm_motor_ids"] == (1, 11, 14, 15, 17)
        events.append("home")
        assert events.count("home") <= 2
        if events.count("home") == 1 or outcome == "stall":
            raise mpt.MotorStall("M11 回零停滞")
        return outcome

    monkeypatch.setattr(mpt, "_execute_all_zero", home)
    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    monkeypatch.setattr(collector.time, "sleep", events.append)
    if outcome == "feedback_stale":
        with pytest.raises(RuntimeError, match="feedback_stale"):
            collector._home_for_collection(node, "right", "index", retry_shallow=True)
    else:
        status = collector._home_for_collection(node, "right", "index", retry_shallow=True)
        assert status == ("zero_stall" if outcome == "reached" else "zero_stall_failed")
        flag = "ZERO_RECOVERED" if outcome == "reached" else "ZERO_RECOVERY_FAILED"
        assert flag in node.stall_log.read_text()
    assert events[:4] == ["home", "release", mpt.ZERO_OUTPUT_RELEASE_SEC, "home"]
    assert events.count("home") == 2


@pytest.mark.parametrize("phase", ["zero", "condition", "sweep"])
def test_failed_recovery_skips_group_without_return_or_extra_home(tmp_path, monkeypatch, phase):
    calls = []
    positions = [0.] * 28
    node = SimpleNamespace(defaults_hand={"vel": [0.] * 28, "kp": [500.] * 28, "kd": [10.] * 28},
                           get_all_motor_feedback_sample=lambda: (
                               [collector.mpt.MotorFeedback(pos=p, error=0) for p in positions],
                               collector.time.monotonic()),
                           set_idle_tension_with_overrides=lambda *a, **kw: None,
                           set_all_zero_output=lambda: calls.append("release"))

    def home(node, **kwargs):
        calls.append("home")
        if calls.count("home") == 1:
            if phase == "zero":
                raise collector.mpt.MotorStall("M11 回零停滞")
            return "reached"
        positions[:] = [0.] * 28
        return "timeout"

    def move(node, mid, target, **kwargs):
        assert phase != "zero" and mid == 17
        if phase == "condition":
            return {"result": "flexor_stall", "positions": positions.copy()}
        return {"result": "reached"}

    def sample(node, targets, **kwargs):
        if targets.get(1) == -10.:
            positions[0] = -4.
            return positions.copy(), ["FLEXOR_STALL"]
        return positions.copy(), []

    monkeypatch.setattr(collector.rclpy, "ok", lambda: True)
    monkeypatch.setattr(collector.time, "sleep", lambda _: None)
    monkeypatch.setattr(collector.mpt, "_execute_all_zero", home)
    monkeypatch.setattr(collector, "_move_single_motor", move)
    monkeypatch.setattr(collector, "_sample_flexion_order_targets", sample)
    collector._collect_flexion_orders(node, "right", "index", {17: -20., 1: -30.}, tmp_path,
                                      selected_order="shallow_then_deep")
    assert calls.count("home") == 2
    with next(tmp_path.glob("right/index/positions_flexion_order_*.csv")).open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[-1]["sample_valid"] == "0" and "ZERO_RECOVERY_FAILED" in rows[-1]["quality_flag"]
    if phase == "sweep":
        assert rows[-1]["sweep_target_deg"] == "-10.0" and float(rows[-1]["motor_1_pos"]) == -4.
    else:
        assert len(rows) == 1
