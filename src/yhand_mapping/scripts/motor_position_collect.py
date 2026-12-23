#!/usr/bin/env python3
"""Collect all motor positions during single and ordered flexion sweeps."""

import argparse
import csv
import fcntl
import json
import math
import signal
import threading
import time
from bisect import bisect_left
from collections import Counter
from contextlib import contextmanager, nullcontext
from datetime import datetime
from itertools import chain, islice
from pathlib import Path

import rclpy
from rclpy.signals import SignalHandlerOptions

import motor_position_test as mpt
from motor_position_test import TENSION_CURRENT_A, TENSION_SEC
from hand_motor_map import HAND_MOTOR_MAP, MAPPING_VERSION, MOTOR_COUNT
from workspace_boundary_config import FINGER_LABELS, FINGER_ORDER, build_model_specs

STEP_DEG = 5.0
SIDE_STEP_DEG = 3.0
FLEXION_CONDITION_STEP_DEG = 20.0
FLEXION_ORDER_STEP_DEG = 10.0
EXTENSOR_TO_ZERO_STEP_DEG = 20.0
COLLECTION_PAYOUT_A = 0.04
SHALLOW_PAYOUT_LIMIT_DEG = 180.0
FLEXION_ORDERS = {
    "deep_then_shallow": ("flex_deep", "flex_shallow"),
    "shallow_then_deep": ("flex_shallow", "flex_deep"),
}
SIDE_ASSIST_KP_SCALE = 0.20
COLLECTION_ZERO_TOLERANCE_DEG = mpt.INTERACTIVE_ZERO_TOLERANCE_DEG["right"]
SHALLOW_FIRST_TENSION_SEC = 0.5
SMALL_STEP_RATIO = 0.2
LARGE_STEP_RATIO = 2.0
SIDE_SWEEP_ROLES = ("adduction", "abduction")
SIDE_ENDPOINTS = dict.fromkeys(SIDE_SWEEP_ROLES, -30.0)
FLEXOR_ENDPOINT_DEG = -500.0
SHALLOW_ENDPOINT_DEG = -190.0
EXTENSOR_HANDOFF_SWEEPS = {
    "index": {
        "flex_deep": FLEXOR_ENDPOINT_DEG,
        "extensor": 450.0,
        "flex_shallow": SHALLOW_ENDPOINT_DEG,
        **SIDE_ENDPOINTS,
    },
    "middle": {
        "flex_deep": FLEXOR_ENDPOINT_DEG,
        "extensor": 430.0,
        "flex_shallow": SHALLOW_ENDPOINT_DEG,
        **SIDE_ENDPOINTS,
    },
    "ring": {
        "flexor": FLEXOR_ENDPOINT_DEG,
        "extensor": 430.0,
        **SIDE_ENDPOINTS,
    },
}
COMBO_FOLLOWER_KP_SCALE = 0.20
COMBO_HOLD_SEC = 3.0
COMBO_SHALLOW_TO_DEEP = 1.10
COMBO_WAYPOINTS = (
    ("mcp", 0.0, 0.0), ("mcp", -30.0, 0.0), ("mcp", -60.0, 0.0),
    ("mcp", -30.0, 0.0), ("mcp", 0.0, 0.0),
    ("distal", -30.0, 0.0), ("distal", -30.0, -30.0), ("distal", -30.0, -60.0),
    ("distal", -30.0, -30.0), ("distal", -30.0, 0.0), ("return", 0.0, 0.0),
)
COMBO_MOTORS = tuple(HAND_MOTOR_MAP["right"]["index"][role] for role in ("flex_shallow", "flex_deep", "extensor"))


def _select_finger():
    for index, finger in enumerate(FINGER_ORDER, start=1):
        print(f"  {index}. {FINGER_LABELS[finger]} ({finger})")
    choices = {str(index): finger for index, finger in enumerate(FINGER_ORDER, start=1)}
    choices.update({finger: finger for finger in FINGER_ORDER})
    while True:
        choice = input("选择一根采集手指（1–5，x 退出）: ").strip().lower()
        if choice == "x":
            raise KeyboardInterrupt
        if choice in choices:
            return choices[choice]


def _recorded_endpoints(path, hand, finger):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("combos"), dict):
        raise ValueError(f"{path} 缺少有效的边界组合")
    if data.get("hand") != hand:
        raise ValueError(f"{path} 的手侧与 {hand} 不匹配")
    if data.get("motor_mapping_version", MAPPING_VERSION) != MAPPING_VERSION:
        raise ValueError(f"{path} 的电机映射版本不匹配")

    specs = {spec.model_id: spec for spec in build_model_specs(hand) if spec.finger == finger}
    positive_extensor = HAND_MOTOR_MAP[hand][finger]["extensor"] if finger in EXTENSOR_HANDOFF_SWEEPS else None
    endpoints = {}
    for name, combo in data["combos"].items():
        if combo.get("finger") != finger or combo.get("status") != "ok":
            continue
        spec = specs.get(combo.get("model_id"))
        direction = combo.get("direction")
        if spec is None or direction not in ("in", "out"):
            raise ValueError(f"{path} 中组合 {name} 与当前手指配置不匹配")
        axes = {"x": spec.x_motor, "y": spec.y_in_motor if direction == "in" else spec.y_out_motor,
                "z": spec.z_motor}
        for axis, motor_id in axes.items():
            if combo["axes"].get(f"{axis}_motor") != motor_id:
                raise ValueError(f"{path} 中组合 {name} 的电机编号与当前映射不匹配")
            if motor_id is None:
                continue
            if motor_id == positive_extensor:
                value = mpt._to_float_or_none(combo["stats"].get(f"{axis}_max"))
                if value is not None and value > 0.0:
                    endpoints[motor_id] = max(endpoints.get(motor_id, 0.0), value)
                continue
            value = mpt._to_float_or_none(combo["stats"].get(f"{axis}_min"))
            if value is not None and value < 0.0:
                endpoints[motor_id] = min(endpoints.get(motor_id, 0.0), value)
    return endpoints


def _sweep_roles(hand, finger, side_only):
    if side_only:
        return SIDE_SWEEP_ROLES
    if finger in EXTENSOR_HANDOFF_SWEEPS:
        return EXTENSOR_HANDOFF_SWEEPS[finger]
    return HAND_MOTOR_MAP[hand][finger]


def _resolve_endpoints(args, finger, script_dir, *, side_only=False):
    finger_motors = HAND_MOTOR_MAP[args.hand][finger]
    motors = {role: finger_motors[role] for role in _sweep_roles(args.hand, finger, side_only)}
    overrides = json.loads(args.motor_endpoints) if args.motor_endpoints else {}
    if not isinstance(overrides, dict) or overrides.keys() - {str(motor_id) for motor_id in motors.values()}:
        raise ValueError("motor_endpoints 必须是以本次采集电机编号为键的 JSON 对象")
    defaults = EXTENSOR_HANDOFF_SWEEPS.get(finger, SIDE_ENDPOINTS)
    if args.hand == "left" and finger == "index":
        defaults = {role: value for role, value in defaults.items() if role != "extensor"}
    elif finger == "little":
        defaults = {"flexor": FLEXOR_ENDPOINT_DEG, **SIDE_ENDPOINTS}
    settings = {str(motor_id): defaults[role] for role, motor_id in motors.items() if role in defaults}
    settings.update(overrides)

    measured = {}
    if len(settings) < len(motors):
        path = (Path(args.boundary_path).expanduser() if args.boundary_path else
                script_dir / "motor_test_logs" / "workspace_boundaries" / args.hand / "boundary_models.json")
        if args.boundary_path or path.is_file():
            measured = _recorded_endpoints(path, args.hand, finger)
            print(f"边界参考文件 {path}")

    endpoints = {}
    for role, motor_id in motors.items():
        if str(motor_id) in settings:
            value = settings[str(motor_id)]
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"电机 {motor_id} 的采集边界必须是有限的数字")
            endpoints[motor_id] = float(value)
            continue
        default = measured.get(motor_id)
        hint = f"，回车采用实测边界 {default:.2f}°" if default is not None else ""
        while True:
            raw = input(f"输入电机 {motor_id} ({role}) 的带符号采集边界{hint}，x 退出: ").strip().lower()
            if raw == "x":
                raise KeyboardInterrupt
            value = mpt._to_float_or_none(raw) if raw else default
            if value is not None:
                endpoints[motor_id] = value
                break
            print("请输入有限的位置角度。")
    if finger in EXTENSOR_HANDOFF_SWEEPS and not side_only and endpoints[motors["extensor"]] <= 0.0:
        raise ValueError(f"{FINGER_LABELS[finger]}伸肌需要正向起点，随后从起点向 0° 收线")
    return endpoints


def _sweep_targets(endpoint, *, toward_zero=False, step_deg=STEP_DEG, start_deg=0.0):
    start, end = (endpoint, 0.0) if toward_zero else (start_deg, endpoint)
    movement = end - start
    yield start
    for step in range(1, math.ceil(abs(movement) / step_deg)):
        yield start + math.copysign(step * step_deg, movement)
    if start != end:
        yield end


def _flexion_conditions(boundary, start_group=1):
    # Index zero is the home position, so the grid index equals the CSV condition_index.
    count = math.ceil(abs(boundary) / FLEXION_CONDITION_STEP_DEG)
    if start_group < 1 or start_group > max(1, count):
        raise ValueError(f"起始组号 {start_group} 无效，当前边界 {boundary:g}° 共 {count} 组，组号从 1 开始")
    return islice(_sweep_targets(boundary, step_deg=FLEXION_CONDITION_STEP_DEG), start_group, None)


def _extensor_return_targets(start, baseline):
    """Descend to the group baseline, then to zero, without revisiting a grid point."""
    for end, step in ((max(0.0, baseline), FLEXION_ORDER_STEP_DEG), (0.0, EXTENSOR_TO_ZERO_STEP_DEG)):
        if start <= end:
            continue
        first = (math.ceil(start / step) - 1) * step
        yield from _sweep_targets(end, step_deg=step, start_deg=max(first, end))
        start = end


def _collection_feedback(node, stage):
    feedback, received_at = mpt.checked_feedback(node, stage)
    return [fb.pos for fb in feedback], received_at


def _sweep_profile(hand, motor_id):
    speed, accel = mpt.single_motor_limits(hand, motor_id)
    profile = dict(speed_deg_s=speed, accel_deg_s2=accel,
                   tolerance_deg=mpt.INTERACTIVE_ARRIVAL_TOL_DEG,
                   antagonist_current_a=COLLECTION_PAYOUT_A)
    for motors in HAND_MOTOR_MAP[hand].values():
        if motors.get("extensor") == motor_id and "flex_shallow" in motors:
            profile["payout_limits_deg"] = {motors["flex_shallow"]: SHALLOW_PAYOUT_LIMIT_DEG}
    return profile


def _move_single_motor(node, motor_id, target, *, on_reached, moving_overrides=None):
    """Use C3-V100 for the active trajectory, then hand off to the collection protocol."""
    # Explicit overrides keep the flexor guard from applying the interactive current.
    if motor_id in mpt.FLEXOR_MOTOR_IDS_BY_HAND[node.hand]:
        payout = {mid: [0., 0., COLLECTION_PAYOUT_A, 0., 0.]
                  for mid in mpt._get_antagonist_motors(node.hand, motor_id)}
        moving_overrides = {**payout, **(moving_overrides or {})}
    try:
        return mpt._execute_single_motor_to_target(
            node, motor_id, target, on_reached=on_reached, moving_overrides=moving_overrides,
            check_feedback=lambda: mpt.checked_feedback(node, "采集运动"),
            **_sweep_profile(node.hand, motor_id), release_ki=mpt.INTERACTIVE_RELEASE_KI,
            velocity_ff_scale=mpt.SINGLE_MOTOR_VELOCITY_FF_SCALE,
        )
    except mpt.MotorStall as stall:
        positions, ts = _after_release(node, "FLEXOR_STALL", stall)
        return {"result": "flexor_stall", "positions": positions, "sample_ts": ts}


def _sample_after_tension(node, *, duration_sec=TENSION_SEC, hold=None):
    feedback, ts = mpt.wait_for_tension(node, hold, duration_sec=duration_sec)
    return [fb.pos for fb in feedback], ts


def _return_side_positions(reference, extensor_target):
    index = bisect_left(reference, extensor_target, key=lambda sample: sample[0])
    if index == 0:
        return reference[0][1:]
    if index == len(reference):
        return reference[-1][1:]
    start, end = reference[index - 1:index + 1]
    fraction = (extensor_target - start[0]) / (end[0] - start[0])
    return tuple(a + fraction * (b - a) for a, b in zip(start[1:], end[1:], strict=True))


def _auxiliary_pd(defaults):
    # Only the active single motor uses single_motor_pd.
    return defaults.get("replay_kp", defaults["kp"]), defaults.get("replay_kd", defaults["kd"])


def _return_side_overrides(node, side_ids, reference, target):
    kp, kd = _auxiliary_pd(node.defaults_hand)
    positions = _return_side_positions(reference, target)
    return {
        mid: [pos, 0.0, TENSION_CURRENT_A, kp[mid - 1] * SIDE_ASSIST_KP_SCALE, kd[mid - 1]]
        for mid, pos in zip(side_ids, positions, strict=True)
    }


def _log_stall(node, flag, reason):
    print(f"{flag}，{reason}", flush=True)
    log = getattr(node, "stall_log", None)
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(["wall_time_sec", "flag", "reason"])
            writer.writerow([time.time(), flag, str(reason)])


def _after_release(node, stage, stall=None):
    """Keep every channel at zero output until a fresh feedback frame arrives."""
    if stall is not None:
        node.set_all_zero_output()
        _log_stall(node, stage, f"{stall}，已释放全部 28 路输出至 0 A")
    released_at = time.monotonic()
    time.sleep(mpt.ZERO_OUTPUT_RELEASE_SEC)
    if not rclpy.ok():
        raise RuntimeError("ROS 已关闭，停止采集")
    positions, received_at = _collection_feedback(node, f"{stage}释放后")
    if received_at <= released_at:
        raise RuntimeError(f"{stage}释放后未收到新反馈，停止采集")
    return positions, received_at


def _collection_zero(node, hand, finger):
    """Drive all 28 channels, but confirm position and stability only on the sampled finger."""
    # Explicit C keeps the synchronized ramp and stall guards when selecting a subset.
    return mpt._execute_all_zero(
        node, profile=mpt.HAND_ZERO_PROFILE, raise_on_stall=True, tolerance_deg=mpt.INTERACTIVE_ZERO_TOLERANCE_DEG[hand],
        confirm_motor_ids=tuple(sorted(HAND_MOTOR_MAP[hand][finger].values())),
        check_feedback=lambda: mpt.checked_feedback(node, "采集回零"),
    )


ZERO_FLAGS = {
    "zero_stall": "ZERO_STALL",
    "zero_stall_failed": "ZERO_RECOVERY_FAILED",
    "timeout": "ZERO_TIMEOUT",
    "hold_outside": "ZERO_HOLD_OUTSIDE",
    "hold_unstable": "ZERO_HOLD_UNSTABLE",
}


def _recover_zero_once(node, hand, finger):
    """Run exactly one C home after _after_release, without nesting any retries."""
    print("停滞恢复，执行一次全手回零。", flush=True)
    try:
        result = _collection_zero(node, hand, finger)
    except mpt.MotorStall as stall:
        _after_release(node, "ZERO_STALL", stall)
        result = "zero_stall"
    else:
        if result == "reached":
            _log_stall(node, "ZERO_RECOVERED", "恢复回零成功")
            return True
        if result not in ZERO_FLAGS:
            raise RuntimeError(f"{FINGER_LABELS[finger]}恢复回零中止（{result}）")
        _after_release(node, "恢复回零")
    _log_stall(node, "ZERO_RECOVERY_FAILED", f"恢复回零未确认（{result}），跳过依赖本次回零的动作")
    return False


def _home_for_collection(node, hand, finger, *, retry_shallow=False):
    while True:
        try:
            result = _collection_zero(node, hand, finger)
        except mpt.MotorStall as stall:
            _after_release(node, "ZERO_STALL", stall)
            return "zero_stall" if _recover_zero_once(node, hand, finger) else "zero_stall_failed"
        if result == "reached":
            return result
        if result not in ZERO_FLAGS:
            raise RuntimeError(f"{FINGER_LABELS[finger]}回零中止（{result}）")
        _after_release(node, "回零")
        if retry_shallow and result == "timeout":
            print(f"浅屈前回零超时，释放输出后以 ±{mpt.INTERACTIVE_ZERO_TOLERANCE_DEG[hand]:g}° 重试一次。")
            retry_shallow = False
            continue
        print(f"{FINGER_LABELS[finger]}回零未确认（{ZERO_FLAGS[result]}），保留实测位置，继续采集流程。", flush=True)
        return result


QUALITY_FLAGS = (*ZERO_FLAGS.values(), "FLEXOR_STALL", "ARRIVAL_TIMEOUT", "ARRIVAL_OUT_OF_TOL", "FINAL_OUT_OF_TOL", "HOLD_OUT_OF_TOL",
                 "LARGE_TENSION_DELTA", "REVERSE_STEP", "SMALL_STEP", "LARGE_STEP")


def _point_quality(target, reached, final, tension_delta, previous, step_deg, *,
                   tolerance_deg=mpt.INTERACTIVE_ARRIVAL_TOL_DEG, hold_max_error_deg=None,
                   missing_flag="ARRIVAL_TIMEOUT"):
    """Compare only adjacent samples within a single monotonic sweep."""
    flags = []
    if reached is None:
        flags.append(missing_flag)
    elif abs(reached - target) > tolerance_deg:
        flags.append("ARRIVAL_OUT_OF_TOL")
    if abs(final - target) > tolerance_deg:
        flags.append("FINAL_OUT_OF_TOL")
    if hold_max_error_deg is not None and hold_max_error_deg > tolerance_deg:
        flags.append("HOLD_OUT_OF_TOL")
    planned = arrived = actual = None
    if previous is not None:
        planned = target - previous[0]
        if reached is not None and previous[1] is not None:
            arrived = reached - previous[1]
        actual = final - previous[2]
    if tension_delta is not None and abs(tension_delta) > abs(planned or step_deg):
        flags.append("LARGE_TENSION_DELTA")
    if planned:
        if actual * planned < 0:
            flags.append("REVERSE_STEP")
        if abs(actual) < SMALL_STEP_RATIO * abs(planned):
            flags.append("SMALL_STEP")
        if abs(actual) > LARGE_STEP_RATIO * abs(planned):
            flags.append("LARGE_STEP")
    return planned, arrived, actual, flags


class _SweepFrames:
    """Buffer one point in the ROS observer. Only the collection thread writes CSV."""

    def __init__(self):
        self._condition = threading.Condition()
        self._frames = None

    def observe(self, ts, command, feedback):
        with self._condition:
            if self._frames is None or (self._frames and ts <= self._frames[-1][0]):
                return
            # The node replaces each feedback object and publishes a copied matrix.
            self._frames.append((ts, command, tuple(feedback)))
            self._condition.notify()

    def start(self, motor_id, index, target, strategy):
        self.point = (motor_id, index, target, strategy)
        self.tension_start = self.deep_start = self.arrival_ts = None
        self.hold_peak = 0.
        with self._condition:
            self._frames = []

    def finish(self, writer, sample_ts=None):
        with self._condition:
            if self._frames is None:
                return
            # The node makes feedback visible immediately before calling observe().
            if sample_ts is not None and self._frames:
                self._condition.wait_for(lambda: self._frames[-1][0] >= sample_ts, timeout=0.1)
            frames, self._frames = self._frames, None
        count = 0
        for ts, (seq, cmd_ts, matrix), feedback in frames:
            if sample_ts is not None and ts > sample_ts:
                break
            valid = len(feedback) == MOTOR_COUNT and all(
                f.pos is not None and math.isfinite(f.pos) and f.error == 0 for f in feedback)
            if self.tension_start is not None and ts > self.tension_start:
                phase = "first_tension" if self.deep_start is not None and ts < self.deep_start else "tension"
                if self.point[3] == "T2" and phase == "tension":
                    elapsed = ts - (self.deep_start if self.deep_start is not None else self.tension_start)
                    if elapsed >= TENSION_SEC - mpt.FROZEN_HOLD_SEC:
                        phase = "hold"
                    elif elapsed >= mpt.SETTLE_TENSION_SEC:
                        phase = "trim"
                count += int(valid)
            else:
                phase = "arrival" if ts == self.arrival_ts else "move"
            active = feedback[self.point[0] - 1]
            if valid and phase == "hold":
                self.hold_peak = max(self.hold_peak, abs(self.point[2] - active.pos))
            writer.writerow([*self.point, phase, ts, seq, cmd_ts, int(valid), active.updated_integral_a,
                             *(f.pos for f in feedback), *(f.tor for f in feedback), *(f.error for f in feedback),
                             *chain.from_iterable(matrix)])
        return count


def _write_sweep_summary(path, stats_by_motor):
    with path.open("x", newline="", encoding="utf-8") as summary:
        writer = csv.writer(summary)
        writer.writerow(["active_motor_id", "samples", "valid", "arrival_nonprogress", "final_nonprogress",
                         "p95_abs_tension_delta_deg", "max_abs_tension_delta_deg", *QUALITY_FLAGS])
        for mid, (stats, shifts) in stats_by_motor.items():
            shifts.sort()
            p95 = shifts[math.ceil(.95 * len(shifts)) - 1] if shifts else None
            writer.writerow([mid, stats["samples"], stats["valid"], stats["arrival_nonprogress"],
                             stats["final_nonprogress"], p95, shifts[-1] if shifts else None,
                             *(stats[name] for name in QUALITY_FLAGS)])


@contextmanager
def _sweep_logs(path, frames, config):
    directory = path.with_suffix("")
    directory.mkdir()
    # Keep the original file discoverable by existing positions_*.csv readers.
    try:
        (directory / "samples.csv").hardlink_to(path)
        config["samples_file"] = "samples.csv"
    except OSError:  # Some removable drives do not support hard links.
        config["samples_file"] = f"../{path.name}"
    (directory / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    stats_by_motor = {}
    mids = range(1, MOTOR_COUNT + 1)
    with (directory / "frames.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["active_motor_id", "step_index", "target_pos_deg", "hold_strategy", "phase",
                         "feedback_ts", "command_seq", "command_ts", "feedback_valid", "active_integral_a",
                         *(f"motor_{mid}_{field}" for field in ("pos", "current_a", "error") for mid in mids),
                         *(f"motor_{mid}_cmd_{field}" for mid in mids for field in ("pos", "vel", "current_a", "kp", "kd"))])
        try:
            yield writer, stats_by_motor
        finally:
            frames.finish(writer)  # Keep the interrupted point's diagnostic frames.
            _write_sweep_summary(directory / "summary.csv", stats_by_motor)


def _collect(node, hand, finger, endpoints, output_dir, *, side_only=False, index_stabilize=False,
             hold_strategy=mpt.DEFAULT_HOLD_STRATEGY, frames=None, sweep_plan=None, final_home=True):
    zero_tol = mpt.INTERACTIVE_ZERO_TOLERANCE_DEG[hand]
    dual_flexor = finger in ("index", "middle")
    if index_stabilize and (not dual_flexor or side_only):
        raise ValueError("稳定采集仅用于左右手食指、中指完整扫描")
    if hold_strategy not in mpt.HOLD_STRATEGIES:
        raise ValueError("收线保持策略必须为 T0、T1 或 T2")
    frames = frames or _SweepFrames()
    directory = output_dir / hand / finger
    directory.mkdir(parents=True, exist_ok=True)
    prefix = "positions_stabilized" if index_stabilize else "positions_side" if side_only else "positions"
    path = directory / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    motor_ids = range(1, MOTOR_COUNT + 1)
    finger_motors = HAND_MOTOR_MAP[hand][finger]
    sweep_roles = _sweep_roles(hand, finger, side_only)
    use_extensor_handoff = finger in EXTENSOR_HANDOFF_SWEEPS and not side_only
    side_ids = tuple(finger_motors[role] for role in ("abduction", "adduction"))
    deep_id = finger_motors["flex_deep"] if index_stabilize else None
    # Retain the deep flexor assist column for readers of earlier stabilized recordings.
    assist_ids = (deep_id, *side_ids) if index_stabilize else ()
    columns = ["wall_time_sec", "hand", "finger", "active_motor_id", "active_motor_role", "step_index",
               "target_pos_deg", "active_reached_pos_deg", "position_error_deg", "sample_mode"]
    columns.extend(f"motor_{mid}_pos" for mid in motor_ids)
    columns.extend(f"motor_{mid}_delta_from_zero_deg" for mid in motor_ids)
    columns.extend(f"motor_{mid}_pos_before_tension_deg" for mid in motor_ids)
    columns.extend(f"motor_{mid}_tension_delta_deg" for mid in motor_ids)
    columns.extend(f"motor_{mid}_assist_target_deg" for mid in assist_ids)
    if index_stabilize:
        columns.append(f"motor_{deep_id}_pos_before_deep_tension_deg")
    columns.extend(["hold_strategy", "active_final_pos_deg", "arrival_error_deg", "final_error_deg",
                    "active_tension_delta_deg", "arrival_integral_a", "held_current_a", "target_step_deg",
                    "arrival_step_deg", "actual_step_deg", "arrival_feedback_ts", "before_tension_ts",
                    "sample_feedback_ts", "sample_count", "sample_valid", "quality_flag",
                    "initial_hold_current_a", "trim_delta_a", "hold_max_error_deg", "zero_status"])
    side_reference = []

    def hold_for_sample():
        nonlocal before, before_ts
        before, before_ts = _collection_feedback(node, "张紧前")
        initial = hold.start(node, hold_overrides)
        frames.tension_start = hold.started_at
        return initial

    config = dict(hand=hand, finger=finger, endpoints=endpoints, motor_mapping_version=MAPPING_VERSION,
                  side_only=side_only, index_stabilize=index_stabilize,
                  hold_strategy=hold_strategy,
                  defaults_hand=getattr(node, "defaults_hand", {}), motion_profile="C3-V100",
                  release_ki=mpt.INTERACTIVE_RELEASE_KI, velocity_ff_scale=mpt.SINGLE_MOTOR_VELOCITY_FF_SCALE,
                  speed_deg_s=mpt.SINGLE_MOTOR_SPEED_DEG_S, accel_deg_s2=mpt.SINGLE_MOTOR_ACCEL_DEG_S2,
                  motion_by_motor={mid: _sweep_profile(hand, mid) for mid in finger_motors.values()},
                  integral_limit_a=mpt.SINGLE_MOTOR_INTEGRAL_LIMIT_A,
                  flexor_arrival_tol_deg=mpt.INTERACTIVE_ARRIVAL_TOL_DEG, flexor_payout_a=COLLECTION_PAYOUT_A,
                  arrival_tol_deg=mpt.INTERACTIVE_ARRIVAL_TOL_DEG, confirm_frames=mpt.ARRIVAL_CONFIRM_FRAMES,
                  step_deg=STEP_DEG, side_step_deg=SIDE_STEP_DEG, zero_tol_deg=zero_tol,
                  zero_extensor_kd=mpt.INTERACTIVE_ZERO_EXTENSOR_KD[hand],
                  zero_flexor_release=True,
                  zero_hold_sec=mpt.FLEXOR_RELEASE_HOLD_SEC,
                  zero_profile=mpt.HAND_ZERO_PROFILE,
                  zero_confirm_motor_ids=sorted(finger_motors.values()),
                  zero_ramp_limits=mpt.C_ZERO_RAMP_LIMITS,
                  zero_confirm_frames=mpt.ZERO_STABLE_FRAMES,
                  zero_stable_span_deg=mpt.ZERO_STABLE_SPAN_DEG,
                  tension_current_a=TENSION_CURRENT_A, tension_sec=TENSION_SEC,
                  trim_start_sec=mpt.SETTLE_TENSION_SEC, frozen_hold_sec=mpt.FROZEN_HOLD_SEC,
                  trim_ki=mpt.SETTLE_KI, trim_limit_a=mpt.SETTLE_TRIM_LIMIT_A, trim_deadband_deg=mpt.SETTLE_ERROR_DEG,
                  small_step_ratio=SMALL_STEP_RATIO, large_step_ratio=LARGE_STEP_RATIO)
    if sweep_plan is not None:
        if not index_stabilize or tuple(sweep_plan) not in (
                ("flex_deep", "extensor"), ("flex_shallow",), ("flex_deep", "extensor", "flex_shallow")):
            raise ValueError("快速验证需保留深屈到伸肌的交接，或单独验证浅屈")
        for role, targets in sweep_plan.items():
            full = list(_sweep_targets(endpoints[finger_motors[role]], toward_zero=role == "extensor",
                                       step_deg=STEP_DEG))
            if not targets or targets[0] != full[0] or targets[-1] != full[-1] or list(targets) != [
                    value for value in full if value in targets]:
                raise ValueError(f"{role} 验证点必须按正式扫描顺序且包含两端")
        sweep_roles = sweep_plan
        config.update(sweep_plan=sweep_plan, step_deg=None)
    print(f"单电机采集策略 {config['hold_strategy']}，CSV 保存到 {path}")
    with path.open("x", encoding="utf-8", newline="", buffering=1) as stream, \
            _sweep_logs(path, frames, config) as (frame_writer, stats_by_motor):
        writer = csv.writer(stream)
        writer.writerow(columns)
        last_positions = None
        baseline = None
        for role in sweep_roles:
            motor_id = finger_motors[role]
            endpoint = endpoints[motor_id]
            profile = config["motion_by_motor"][motor_id]
            score_tol = profile["tolerance_deg"]
            toward_zero = use_extensor_handoff and role == "extensor"
            staged_tension = index_stabilize and role == "flex_shallow"
            start, end = (endpoint, 0.0) if toward_zero else (0.0, endpoint)
            print(f"电机 {motor_id} ({role}) 采集范围 {start:g}° → {end:g}°，"
                  f"限速 {profile['speed_deg_s']:g}°/s，加速度 {profile['accel_deg_s2']:g}°/s²")
            if toward_zero and last_positions is None:
                print("屈肌未完成有效交接，跳过伸肌回程。", flush=True)
                continue
            if not toward_zero:
                zero_result = _home_for_collection(node, hand, finger, retry_shallow=staged_tension)
                baseline = None
            if index_stabilize and role == "extensor":
                side_reference.sort(key=lambda sample: sample[0])
            step_deg = SIDE_STEP_DEG if role in SIDE_SWEEP_ROLES else STEP_DEG
            previous = None
            targets = (sweep_plan[role] if sweep_plan is not None else
                       _sweep_targets(endpoint, toward_zero=toward_zero, step_deg=step_deg))
            for index, target in enumerate(targets):
                # A short handoff must never drive the extensor outward to catch up with the grid.
                if toward_zero and index and target > 0 and target > last_positions[motor_id - 1]:
                    print(f"M{motor_id:02d} 已低于 {target:g}°，跳过该点以免反向运动")
                    continue
                before, before_ts = [None] * MOTOR_COUNT, None
                hold = None
                result = {}
                assist = {}
                deep_before_tension = None
                sample_mode = "staged_tension" if staged_tension else "position_move"
                if toward_zero and index == 0:
                    extensor_pos = last_positions[motor_id - 1]
                    if extensor_pos <= target + score_tol:
                        sample_mode = "deep_flex_transition"
                if index == 0 and not toward_zero:
                    sample_mode = "home_reference"
                    strategy = "none"
                    positions, sample_ts = _collection_feedback(node, "回零基准")
                    reached_pos = positions[motor_id - 1]
                    error = abs(reached_pos - target)
                    sample_count = 0
                elif sample_mode == "deep_flex_transition":
                    strategy = "inherited"
                    frames.start(motor_id, index, target, strategy)
                    frames.tension_start = time.monotonic()
                    reached_pos = extensor_pos
                    error = abs(reached_pos - target)
                else:
                    if index_stabilize and role == "extensor":
                        assist = _return_side_overrides(node, side_ids, side_reference, target)
                    hold_overrides = {deep_id: [0.0] * 5} if staged_tension else assist
                    strategy = hold_strategy
                    hold = mpt.SingleMotorHold(motor_id, target, strategy, profile["tolerance_deg"])
                    frames.start(motor_id, index, target, strategy)
                    result = _move_single_motor(
                        node, motor_id, target,
                        on_reached=hold_for_sample,
                        moving_overrides=assist or None,
                    )
                    if result["result"] in ("timeout", "flexor_stall"):
                        # No position hold or staged tension after the guard releases output.
                        strategy, hold = "none", None
                        if result["result"] == "flexor_stall":
                            sample_mode = "flexor_stall"
                            positions, sample_ts = result["positions"], result["sample_ts"]
                        else:
                            sample_mode = "arrival_timeout"
                            positions, sample_ts = _collection_feedback(node, "到位超时")
                        reached_pos = error = None
                        sample_count = frames.finish(frame_writer, sample_ts)
                    elif result["result"] == "reached":
                        reached_pos = result["reached_pos"]
                        error = result["position_error"]
                        frames.arrival_ts = result.get("arrival_feedback_ts")
                    else:
                        raise RuntimeError(f"电机 {motor_id} 的目标 {target:g}° 未到位（{result['result']}）")
                if sample_mode == "staged_tension":
                    before_deep, _ = _sample_after_tension(node, duration_sec=SHALLOW_FIRST_TENSION_SEC)
                    deep_before_tension = before_deep[deep_id - 1]
                    node.set_motor_tension_current(deep_id, TENSION_CURRENT_A)
                    hold.start_window()
                    frames.deep_start = hold.started_at
                if sample_mode not in ("home_reference", "arrival_timeout", "flexor_stall"):
                    positions, sample_ts = _sample_after_tension(node, hold=hold)
                    sample_count = frames.finish(frame_writer, sample_ts)
                wall_time = time.time()
                if baseline is None:
                    baseline = positions
                deltas = [pos - zero for pos, zero in zip(positions, baseline, strict=True)]
                tension_deltas = [None if pos is None else positions[mid - 1] - pos
                                  for mid, pos in zip(motor_ids, before, strict=True)]
                final = positions[motor_id - 1]
                delta = tension_deltas[motor_id - 1]
                worst = None
                if hold and strategy == "T2":
                    worst = max(frames.hold_peak, hold.hold_max_error_deg, abs(final - target))
                planned, arrived, actual, flags = _point_quality(
                    target, reached_pos, final, delta, previous, step_deg,
                    tolerance_deg=score_tol, hold_max_error_deg=worst,
                    missing_flag="FLEXOR_STALL" if sample_mode == "flexor_stall" else "ARRIVAL_TIMEOUT")
                skip_segment = zero_result == "zero_stall_failed"
                if sample_mode == "home_reference" and zero_result in ZERO_FLAGS:
                    if skip_segment:
                        flags.append("ZERO_STALL")
                    flags.append(ZERO_FLAGS[zero_result])
                if sample_mode == "flexor_stall":
                    skip_segment = not _recover_zero_once(node, hand, finger)
                    if skip_segment:
                        flags.append("ZERO_RECOVERY_FAILED")
                if index_stabilize and role == "flex_deep" and (sample_mode == "home_reference" or not flags):
                    side_reference.append((positions[finger_motors["extensor"] - 1],
                                           *(positions[mid - 1] for mid in side_ids)))
                previous = target, reached_pos, final
                assist_targets = [assist[mid][0] if mid in assist else None for mid in assist_ids]
                stage_positions = [deep_before_tension] if index_stabilize else []
                initial = hold.initial if hold else None
                current = hold.current if hold else None
                writer.writerow([wall_time, hand, finger, motor_id, role, index, target,
                                 reached_pos, error, sample_mode, *positions, *deltas, *before, *tension_deltas,
                                 *assist_targets, *stage_positions, strategy, final, error, abs(final - target),
                                 delta, result.get("arrival_integral_a"), current,
                                 planned, arrived, actual, result.get("arrival_feedback_ts"), before_ts, sample_ts, sample_count,
                                 int(not flags), "|".join(flags), initial,
                                 None if initial is None else current - initial, worst, zero_result])
                stats, shifts = stats_by_motor.setdefault(motor_id, (Counter(), []))
                stats.update(flags)
                stats["samples"] += 1
                stats["valid"] += int(not flags)
                if delta is not None:
                    shifts.append(abs(delta))
                if planned:
                    if arrived is not None:
                        stats["arrival_nonprogress"] += int(arrived * planned <= 0)
                    stats["final_nonprogress"] += int(actual * planned <= 0)
                last_positions = None if skip_segment or sample_mode == "flexor_stall" else positions
                print(f"已记录 M{motor_id:02d} 目标 {target:g}°，{sample_mode} 实测 {final:.2f}° {'|'.join(flags)}")
                if skip_segment:
                    break
        if final_home and last_positions is not None and (side_only or use_extensor_handoff):
            _home_for_collection(node, hand, finger)
    print(f"采集完成，CSV 已保存到 {path}")


def _set_flexion_order_targets(node, targets, tension, *, moving_flexor=None):
    commands = dict(tension)
    kp, kd = _auxiliary_pd(node.defaults_hand)
    for mid, target in targets.items():
        commands[mid] = [target, node.defaults_hand["vel"][mid - 1], 0.0,
                         kp[mid - 1], kd[mid - 1]]
    limits = {mid: mpt.SINGLE_MOTOR_INTEGRAL_LIMIT_A for mid in targets}
    node.set_idle_tension_with_overrides(commands, integral_limits=limits, moving_flexor=moving_flexor)


def _sample_flexion_order_targets(node, targets, *, on_reached=None):
    """Wait for confirmation once, then sample a fixed window even if the motors drift."""
    last_sample = time.monotonic()
    move_deadline = last_sample + mpt.SINGLE_MOTOR_TIMEOUT_SEC
    confirmed = 0
    hold_deadline = None
    flags = []
    while rclpy.ok():
        positions, received_at = _collection_feedback(node, "顺序屈曲")
        try:
            mpt.check_flexor_stop(node)
        except mpt.MotorStall as stall:
            positions, _ = _after_release(node, "FLEXOR_STALL", stall)
            return positions, ["FLEXOR_STALL"]
        if received_at > last_sample:
            last_sample = received_at
            in_range = all(abs(positions[mid - 1] - target) <= mpt.INTERACTIVE_ARRIVAL_TOL_DEG
                           for mid, target in targets.items())
            if hold_deadline is None:
                confirmed = confirmed + 1 if in_range else 0
                if confirmed == mpt.ARRIVAL_CONFIRM_FRAMES:
                    if on_reached is not None:
                        on_reached(positions)
                    hold_deadline = time.monotonic() + TENSION_SEC
                elif received_at >= move_deadline:
                    node.set_all_zero_output()
                    flags.append("ARRIVAL_TIMEOUT")
                    if not in_range:
                        flags.append("FINAL_OUT_OF_TOL")
                    return positions, flags
            else:
                if not in_range and not flags:
                    flags.append("HOLD_OUT_OF_TOL")
                if received_at >= hold_deadline:
                    if not in_range:
                        flags.append("FINAL_OUT_OF_TOL")
                    return positions, flags
        time.sleep(mpt.LEGACY_CONTROL_PERIOD_SEC)
    raise RuntimeError("ROS 已关闭，停止采集")


def _resume_flexion_point(node, held, second, target, tension, *, retension):
    first, condition = next(iter(held.items()))
    result = _move_single_motor(
        node, first, condition, on_reached=lambda: _set_flexion_order_targets(node, held, tension))
    if result["result"] == "reached":
        kp, kd = _auxiliary_pd(node.defaults_hand)
        first_hold = [condition, node.defaults_hand["vel"][first - 1], 0., kp[first - 1], kd[first - 1]]
        point = {**held, second: target}

        def hold_point():
            positions, _ = _collection_feedback(node, "恢复组合位置")
            retension(positions)

        result = _move_single_motor(node, second, target, moving_overrides={first: first_hold},
                                    on_reached=hold_point)
        if result["result"] == "reached":
            return _sample_flexion_order_targets(node, point)
    if result["result"] == "flexor_stall":
        return result["positions"], ["FLEXOR_STALL"]
    if result["result"] == "timeout":
        positions, _ = _collection_feedback(node, "恢复组合位置超时")
        return positions, ["ARRIVAL_TIMEOUT"]
    raise RuntimeError(f"恢复组合位置中止（{result['result']}）")


def _sample_extensor_return(node, extensor, side_ids, reference, start, baseline):
    reference.sort(key=lambda sample: sample[0])
    for target in _extensor_return_targets(start, baseline):
        assist = _return_side_overrides(node, side_ids, reference, target)
        hold = mpt.SingleMotorHold(extensor, target, "T2", tolerance_deg=mpt.INTERACTIVE_ARRIVAL_TOL_DEG)
        result = _move_single_motor(
            node, extensor, target, moving_overrides=assist,
            on_reached=lambda: hold.start(node, assist)
        )
        flags = []
        if result["result"] == "timeout":
            positions, _ = _collection_feedback(node, "伸肌回程超时")
            flags.append("ARRIVAL_TIMEOUT")
        elif result["result"] == "reached":
            positions, _ = _sample_after_tension(node, hold=hold)
            if hold.hold_max_error_deg > hold.tolerance_deg:
                flags.append("HOLD_OUT_OF_TOL")
        else:
            raise RuntimeError(f"M{extensor:02d} 伸肌回程目标 {target:g}° 未到位（{result['result']}）")
        if abs(target - positions[extensor - 1]) > hold.tolerance_deg:
            flags.append("FINAL_OUT_OF_TOL")
        yield target, positions, assist, flags


def _flexion_columns(hand, finger):
    motors = HAND_MOTOR_MAP[hand][finger]
    extensor = motors["extensor"]
    side_ids = (motors["abduction"], motors["adduction"])
    motor_ids = range(1, MOTOR_COUNT + 1)
    columns = ["wall_time_sec", "hand", "finger", "flexion_order", "condition_index", "step_index", "sample_mode",
               "condition_motor_id", "condition_target_deg", "condition_error_deg", "sweep_motor_id",
               "sweep_start_pos_deg", "sweep_target_deg", "sweep_delta_from_start_deg", "sweep_error_deg"]
    columns.extend(f"motor_{mid}_pos" for mid in motor_ids)
    columns.extend(f"motor_{mid}_delta_from_condition_deg" for mid in motor_ids)
    columns.extend(("direction", f"motor_{extensor}_moving_cmd_current_a",
                    f"motor_{extensor}_pos_before_tension_deg"))
    columns.extend(f"motor_{mid}_assist_target_deg" for mid in side_ids)
    columns.extend(("sample_valid", "quality_flag", "zero_status"))
    return columns


@contextmanager
def _resume_flexion_csv(path, hand, finger, order, start_group):
    """Validate and lock the existing recording before starting ROS. Never truncate it."""
    if path.suffix.lower() != ".csv" or not path.is_file():
        raise ValueError(f"续写需要已有的顺序屈曲 CSV 文件，收到 {path}")
    columns = _flexion_columns(hand, finger)
    with path.open("r+", encoding="utf-8", newline="", buffering=1) as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != columns:
            raise ValueError("续写文件表头与当前手指的顺序屈曲格式不匹配")
        count = 0
        for row in reader:
            if len(row) != len(columns) or row[1:3] != [hand, finger] or row[3] not in FLEXION_ORDERS:
                raise ValueError(f"续写文件第 {reader.line_num} 行不完整或采集对象不匹配")
            if row[3] == order and int(row[4]) >= start_group:
                raise ValueError(f"已有 {order} 第 {row[4]} 组数据，拒绝重复续写，请检查 start_group")
            count += 1
        if not count:
            raise ValueError("续写文件没有历史采样数据")
        stream.seek(0, 2)
        stream.seek(stream.tell() - 1)
        if stream.read(1) != "\n":
            raise ValueError("续写文件末行未正常结束，请检查文件完整性")
        stream.seek(0, 2)
        print(f"续写 {path}，保留已有 {count} 条记录。", flush=True)
        yield stream


def _collect_flexion_orders(node, hand, finger, endpoints, output_dir, *, selected_order=None, start_group=1,
                            resume_stream=None):
    finger_motors = HAND_MOTOR_MAP[hand][finger]
    extensor = finger_motors["extensor"]
    side_ids = tuple(finger_motors[role] for role in ("abduction", "adduction"))
    orders = (selected_order,) if selected_order else FLEXION_ORDERS
    directory = output_dir / hand / finger
    directory.mkdir(parents=True, exist_ok=True)
    path = Path(resume_stream.name) if resume_stream else directory / f"positions_flexion_order_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    motor_ids = range(1, MOTOR_COUNT + 1)
    tension = {mid: [0.0, 0.0, TENSION_CURRENT_A, 0.0, 0.0] for mid in motor_ids}
    release = dict(tension)
    release[extensor] = [0.0, 0.0, COLLECTION_PAYOUT_A, 0.0, 0.0]

    def side_sample(positions):
        return (positions[extensor - 1], *(positions[mid - 1] for mid in side_ids))

    print(f"顺序屈曲 CSV 保存到 {path}", flush=True)
    destination = nullcontext(resume_stream) if resume_stream else path.open("x", encoding="utf-8", newline="", buffering=1)
    with destination as stream:
        writer = csv.writer(stream)
        if resume_stream is None:
            writer.writerow(_flexion_columns(hand, finger))
        # A just-completed recovery also satisfies the next group or final home.
        recovery_home = None
        for order in orders:
            first_role, second_role = FLEXION_ORDERS[order]
            first, second = finger_motors[first_role], finger_motors[second_role]
            condition_side_reference = []
            conditions = _flexion_conditions(endpoints[first], start_group)
            for condition_index, condition in enumerate(conditions, start=start_group):
                label = f"{order} 第 {condition_index} 组，M{first:02d} 条件 {condition:g}°"
                print(label, flush=True)
                zero_result = "reached" if recovery_home else _home_for_collection(node, hand, finger)
                recovery_home = None
                zero_positions, _ = _collection_feedback(node, "顺序屈曲回零")
                if zero_result == "zero_stall_failed":
                    recovery_home = False
                    writer.writerow([time.time(), hand, finger, order, condition_index, 0,
                                     "zero_stall_failed", first, condition, condition - zero_positions[first - 1],
                                     second, zero_positions[second - 1], None, None, None, *zero_positions,
                                     *([None] * MOTOR_COUNT), "reference", None, None, None, None,
                                     0, "ZERO_STALL|ZERO_RECOVERY_FAILED", zero_result])
                    print(f"{label} 恢复回零失败，跳过本组。", flush=True)
                    continue
                held = {first: condition}
                try:
                    result = _move_single_motor(
                        node, first, condition, on_reached=lambda: _set_flexion_order_targets(node, held, tension)
                    )
                    if result["result"] == "flexor_stall":
                        baseline = result["positions"]
                        baseline_flags = ["FLEXOR_STALL"]
                        recovery_home = _recover_zero_once(node, hand, finger)
                        if not recovery_home:
                            baseline_flags.append("ZERO_RECOVERY_FAILED")
                    elif result["result"] == "timeout":
                        baseline, _ = _collection_feedback(node, "条件定位超时")
                        baseline_flags = ["ARRIVAL_TIMEOUT"]
                        if abs(condition - baseline[first - 1]) > mpt.INTERACTIVE_ARRIVAL_TOL_DEG:
                            baseline_flags.append("FINAL_OUT_OF_TOL")
                    elif result["result"] == "reached":
                        baseline, baseline_flags = _sample_flexion_order_targets(node, held)
                    else:
                        raise RuntimeError(f"未到位（{result['result']}）")
                    # A valid measured condition still supplies the return trajectory after a missed home.
                    if not baseline_flags:
                        condition_side_reference.append(side_sample(baseline))
                    if zero_result in ZERO_FLAGS:
                        baseline_flags.append(ZERO_FLAGS[zero_result])
                    if "ARRIVAL_TIMEOUT" in baseline_flags or "FLEXOR_STALL" in baseline_flags:
                        # No held condition to build a two-motor sweep on. Resume at the next home.
                        mode = "condition_stall" if "FLEXOR_STALL" in baseline_flags else "condition_timeout"
                        writer.writerow([time.time(), hand, finger, order, condition_index, 0,
                                         mode, first, condition, condition - baseline[first - 1],
                                         second, baseline[second - 1], None, None, None, *baseline,
                                         *([None] * MOTOR_COUNT), "reference", None, None, None, None,
                                         0, "|".join(baseline_flags), zero_result])
                        print(f"{label} 条件定位失败（{mode}），已记录，继续下一组", flush=True)
                        continue
                    side_reference = [side_sample(zero_positions), *condition_side_reference]
                    extensor_baseline = baseline[extensor - 1]
                    start = baseline[second - 1]
                    boundary = endpoints[second]
                    # Preserve the passive reference separately from the commanded zero sample.
                    forward_targets = _sweep_targets(boundary, step_deg=FLEXION_ORDER_STEP_DEG)
                    restore_condition = False
                    skip_return = False
                    for step, target in enumerate(chain((None,), forward_targets)):
                        direction = "reference" if target is None else "flexion"
                        positions = baseline
                        mode = "condition_baseline"
                        flags = baseline_flags
                        sweep_delta = sweep_error = None
                        extensor_moving_current = extensor_before_tension = None
                        if target is not None:
                            mode = "position_move"
                            point = {first: condition, second: target}
                            motion_commands = tension
                            on_reached = None
                            # When unwinding to zero, keep the extensor tensioned.
                            if target < 0 or start > 0:
                                motion_commands = release

                                def retension(reached_positions):
                                    nonlocal extensor_before_tension
                                    extensor_before_tension = reached_positions[extensor - 1]
                                    _set_flexion_order_targets(node, point, tension)

                                on_reached = retension
                            extensor_moving_current = motion_commands[extensor][2]
                            if restore_condition:
                                # The home released both axes. Approach the next point with ramps.
                                positions, flags = _resume_flexion_point(
                                    node, held, second, target, tension, retension=on_reached)
                                restore_condition = False
                                if "FLEXOR_STALL" in flags or "ARRIVAL_TIMEOUT" in flags:
                                    skip_return = True
                            else:
                                _set_flexion_order_targets(node, point, motion_commands,
                                                         moving_flexor=second if on_reached else None)
                                positions, flags = _sample_flexion_order_targets(node, point, on_reached=on_reached)
                            if "FLEXOR_STALL" in flags:
                                mode = "flexor_stall"
                                recovery_home = _recover_zero_once(node, hand, finger)
                                if not recovery_home:
                                    flags.append("ZERO_RECOVERY_FAILED")
                                    skip_return = True
                                elif target == boundary or skip_return:
                                    skip_return = True  # Already homed, no extensor sweep to perform.
                                else:
                                    recovery_home = None
                                    restore_condition = True
                            if not flags:
                                side_reference.append(side_sample(positions))
                            sweep_delta = target - start
                            sweep_error = target - positions[second - 1]
                        deltas = [pos - ref for pos, ref in zip(positions, baseline, strict=True)]
                        writer.writerow([time.time(), hand, finger, order, condition_index, step, mode,
                                         first, condition, condition - positions[first - 1], second,
                                         start, target, sweep_delta, sweep_error, *positions, *deltas, direction,
                                         extensor_moving_current, extensor_before_tension, None, None,
                                         int(not flags), "|".join(flags), zero_result])
                        if target is not None:
                            print(f"已记录 去程 M{second:02d} 目标 {target:.2f}°，反馈 {positions[second - 1]:.2f}° "
                                  f"{'|'.join(flags)}",
                                  flush=True)
                        if skip_return:
                            break
                    if skip_return:
                        continue
                    extensor_start = positions[extensor - 1]
                    if extensor_start <= 0.0:
                        print(f"M{extensor:02d} 反馈 {extensor_start:.2f}° 已到或低于 0°，跳过主动回程。", flush=True)
                        continue
                    if 0.0 < extensor_baseline < extensor_start:
                        plan = (f"按 {FLEXION_ORDER_STEP_DEG:g}° 网格至本组基准 {extensor_baseline:.2f}°，"
                                f"再按 {EXTENSOR_TO_ZERO_STEP_DEG:g}° 网格至 0°")
                    else:
                        step_deg = EXTENSOR_TO_ZERO_STEP_DEG if extensor_start <= extensor_baseline else FLEXION_ORDER_STEP_DEG
                        plan = f"按 {step_deg:g}° 网格至 0°"
                    print(f"M{extensor:02d} 主动回程，起点反馈 {extensor_start:.2f}°，{plan}", flush=True)
                    samples = _sample_extensor_return(
                        node, extensor, side_ids, side_reference, extensor_start, extensor_baseline
                    )
                    for return_step, (target, positions, assist, flags) in enumerate(samples, start=step + 1):
                        deltas = [pos - ref for pos, ref in zip(positions, baseline, strict=True)]
                        position = positions[extensor - 1]
                        writer.writerow([time.time(), hand, finger, order, condition_index, return_step,
                                         "extensor_return", first, condition, None, extensor, extensor_start,
                                         target, target - extensor_start, target - position, *positions, *deltas,
                                         "return", None, None, *(assist[mid][0] for mid in side_ids),
                                         int(not flags), "|".join(flags), zero_result])
                        print(f"已记录伸肌回程 M{extensor:02d} 目标 {target:g}°，反馈 {position:.2f}° "
                              f"{'|'.join(flags)}", flush=True)
                except RuntimeError as exc:
                    raise RuntimeError(f"{label}，{exc}") from exc
        if recovery_home is None:
            _home_for_collection(node, hand, finger)
    print(f"顺序屈曲采集完成，CSV 已保存到 {path}", flush=True)


def _combo_extensor_delta(shallow_delta, deep_delta, model):
    if model == "linear":
        return -0.95 * shallow_delta - 0.77 * (deep_delta - COMBO_SHALLOW_TO_DEEP * shallow_delta)

    # Model from the right index M01/M17 flexion sweeps. Inputs are signed
    # changes in motor position. The fitted coordinates use positive take-up.
    shallow = -shallow_delta / 200.0
    deep = -deep_delta / 650.0
    return (-18.30663 * shallow + 739.19261 * deep - 87.11444 * shallow**2
            + 294.39105 * shallow * deep - 503.54927 * deep**2 + 39.40475 * shallow * deep**2)


def _combo_commands(reference, defaults_hand, u, v, previous_u, previous_v, *,
                    model="linear", extensor_mode="position"):
    shallow, deep, extensor = COMBO_MOTORS
    deep_delta = COMBO_SHALLOW_TO_DEEP * u + v
    increments = (u, deep_delta, _combo_extensor_delta(u, deep_delta, model))
    if extensor_mode == "tension":
        leaders = (shallow, deep)
    elif v != previous_v:
        leaders = (shallow, deep if v < previous_v else extensor)
    else:
        leaders = (extensor,) if u > previous_u else (shallow,)

    commands = {mid: [0.0] * 5 for mid in range(1, MOTOR_COUNT + 1)}
    for mid, increment in zip(COMBO_MOTORS, increments, strict=True):
        idx = mid - 1
        kp_scale = 1.0 if mid in leaders else COMBO_FOLLOWER_KP_SCALE
        commands[mid] = [reference[mid] + increment, 0.0, 0.0,
                         defaults_hand["kp"][idx] * kp_scale, defaults_hand["kd"][idx]]
    if extensor_mode == "tension":
        commands[extensor] = [0.0, 0.0, TENSION_CURRENT_A, 0.0, 0.0]
    return commands


def _measure_combo_hold(node):
    start = time.monotonic()
    last_sample = start
    peak_current = {mid: 0.0 for mid in COMBO_MOTORS}
    while rclpy.ok():
        feedback, received_at = node.get_all_motor_feedback_sample()
        if time.monotonic() - received_at > mpt.FEEDBACK_STALE_SEC:
            raise RuntimeError("组合位控期间反馈超时")
        samples = {mid: feedback[mid - 1] for mid in COMBO_MOTORS}
        invalid = [mid for mid, sample in samples.items()
                   if sample.pos is None or sample.tor is None or sample.error != 0]
        if invalid:
            raise RuntimeError(f"组合位控期间反馈无效或有故障，通道 {invalid}")
        if received_at > last_sample:
            last_sample = received_at
            for mid, sample in samples.items():
                peak_current[mid] = max(peak_current[mid], abs(sample.tor))
            if received_at - start >= COMBO_HOLD_SEC:
                return samples, peak_current
        time.sleep(mpt.LEGACY_CONTROL_PERIOD_SEC)
    raise RuntimeError("ROS 已关闭，停止组合位控测试")


def _test_index_combo(node, defaults_hand, output_dir, *, model="linear", extensor_mode="position"):
    zero_result = _home_for_collection(node, "right", "index")
    if zero_result == "zero_stall_failed":
        return
    feedback, _ = mpt.checked_feedback(node, "组合零位")
    reference = {mid: feedback[mid - 1].pos for mid in COMBO_MOTORS}

    directory = output_dir / "right" / "index"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"combo_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    columns = ["wall_time_sec", "phase", "step_index", "u_deg", "v_deg", "model_residual_deg"]
    for mid in COMBO_MOTORS:
        columns.extend(f"motor_{mid}_{field}" for field in
                       ("target_deg", "pos", "error_deg", "kp", "current_a", "peak_abs_current_a"))
    columns.extend(("combo_model", "extensor_mode", "direction", "motor_11_model_pos_deg",
                    "sample_valid", "quality_flag", "zero_status"))

    print(f"组合位控模型 {model}，伸肌模式 {extensor_mode}")
    print(f"组合位控 CSV 保存到 {path}")
    extensor_id = COMBO_MOTORS[-1]
    residuals = {"flexion": [], "return": []}
    previous_u, previous_v = 0.0, 0.0
    with path.open("x", encoding="utf-8", newline="", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for index, (phase, u, v) in enumerate(COMBO_WAYPOINTS):
            print(f"组合测试第 {index + 1} 点，{phase}，u={u:g}°，v={v:g}°")
            if index == 0:
                samples = {mid: feedback[mid - 1] for mid in COMBO_MOTORS}
                peaks = dict.fromkeys(COMBO_MOTORS)
                commands = {mid: [0., 0., 0., mpt.ZERO_KP, mpt.ZERO_KD] for mid in COMBO_MOTORS}
            else:
                commands = _combo_commands(reference, defaults_hand, u, v, previous_u, previous_v,
                                           model=model, extensor_mode=extensor_mode)
                node.set_idle_tension_with_overrides(commands)
                samples, peaks = _measure_combo_hold(node)
            shallow, deep = (samples[mid].pos - reference[mid] for mid in COMBO_MOTORS[:2])
            predicted = reference[extensor_id] + _combo_extensor_delta(shallow, deep, model)
            residual = samples[extensor_id].pos - predicted
            movement = v - previous_v if v != previous_v else u - previous_u
            direction = "flexion" if movement < 0 else "return" if movement > 0 else "reference"
            if direction in residuals:
                residuals[direction].append(residual)
            row = [time.time(), phase, index, u, v, residual]
            valid = True
            for mid in COMBO_MOTORS:
                target, _, _, kp, _ = commands[mid]
                sample = samples[mid]
                if index and mid == extensor_id and extensor_mode == "tension":
                    target, error = None, None
                else:
                    error = target - sample.pos
                    if abs(error) > mpt.INTERACTIVE_ARRIVAL_TOL_DEG:
                        valid = False
                row.extend([target, sample.pos, error, kp, sample.tor, peaks[mid]])
            flags = [] if valid else ["FINAL_OUT_OF_TOL"]
            if index == 0 and zero_result in ZERO_FLAGS:
                flags.append(ZERO_FLAGS[zero_result])
            row.extend((model, extensor_mode, direction, predicted, int(not flags), "|".join(flags), zero_result))
            writer.writerow(row)
            previous_u, previous_v = u, v
    for direction, errors in residuals.items():
        if errors:
            rmse = math.sqrt(sum(error**2 for error in errors) / len(errors))
            print(f"M11 {direction} 模型残差，RMSE={rmse:.2f}°，最大绝对误差={max(map(abs, errors)):.2f}°")
    print(f"组合位控测试完成，CSV 已保存到 {path}")


def _run_ros(args, finger, endpoints, defaults_hand, output_dir, *, sweep_plan=None):
    cmd_topic, feedback_topic = mpt._topics_for_hand(args.hand)
    frames = _SweepFrames() if not (args.combo_test or args.flexion_order) else None
    current_limit = mpt.zero_current_limit(Path(args.defaults_path)) if args.defaults_path else .5
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = mpt.MotorPositionTestNode(
        hand=args.hand, cmd_topic=args.cmd_topic or cmd_topic,
        feedback_topic=args.feedback_topic or feedback_topic, defaults_hand=defaults_hand,
        node_name=f"motor_position_collect_{args.hand}", use_time_integral=not args.combo_test,
        feedback_observer=frames.observe if frames else None,
        flexor_current_limit=current_limit,
        **mpt.hand_zero_options(args.hand, current_limit),
    )
    node.stall_log = output_dir / args.hand / finger / "stalls.csv"
    node.publish_timer.cancel()
    node.set_all_zero_output()
    spin_thread = threading.Thread(target=mpt._spin_node, args=(node,), daemon=True)
    spin_thread.start()
    publishing = False
    try:
        ok, message = node.check_topic_safety(timeout_sec=12.0)
        if not ok:
            raise RuntimeError(message)
        node.publish_timer.reset()
        publishing = True
        if not node.wait_feedback(timeout_sec=6.0):
            raise RuntimeError("未收到电机反馈")
        if sweep_plan is not None:
            for repeat in range(1, args.repeats + 1):
                print(f"数采快速验证 第 {repeat}/{args.repeats} 轮")
                # The next sweep starts with its own full home.
                _collect(node, args.hand, finger, endpoints, output_dir / f"round_{repeat:03d}",
                         index_stabilize=True, frames=frames, sweep_plan=sweep_plan,
                         final_home=repeat == args.repeats)
        elif args.combo_test:
            _test_index_combo(node, defaults_hand, output_dir, model=args.combo_model,
                              extensor_mode=args.combo_extensor_mode)
        elif args.flexion_order:
            _collect_flexion_orders(node, args.hand, finger, endpoints, output_dir,
                                    selected_order=args.flexion_order, start_group=args.start_group,
                                    resume_stream=args.resume_stream)
        else:
            _collect(node, args.hand, finger, endpoints, output_dir, side_only=args.side_only,
                     index_stabilize=args.index_stabilize, hold_strategy=args.hold_strategy, frames=frames)
            if args.index_stabilize:
                _collect_flexion_orders(node, args.hand, finger, endpoints, output_dir)
    finally:
        try:
            if publishing and rclpy.ok():
                node.set_all_zero_output()
                time.sleep(mpt.ZERO_OUTPUT_RELEASE_SEC)
        finally:
            rclpy.try_shutdown()
            spin_thread.join(timeout=1.0)
            node.destroy_node()


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand", required=True, choices=HAND_MOTOR_MAP)
    parser.add_argument("--finger", choices=FINGER_ORDER, help="Finger to sweep. Prompt when omitted.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--side-only", action="store_true", help="Collect only adduction and abduction.")
    mode.add_argument("--combo-test", action="store_true", help="Validate the right index flexion/extension combo.")
    mode.add_argument("--index-stabilize", action="store_true",
                      help="Run stabilized index or middle finger sweeps followed by both flexor orders.")
    mode.add_argument("--flexion-order", choices=FLEXION_ORDERS,
                      help="Collect only this index or middle finger flexor order, in both motion directions.")
    parser.add_argument("--resume-csv", type=Path, help="Append to a matching existing flexion-order CSV.")
    parser.add_argument("--start-group", type=int, default=1,
                        help="First condition group to collect in the selected flexion order (1-based).")
    parser.add_argument("--hold-strategy", choices=mpt.HOLD_STRATEGIES, type=str.upper,
                        help="Single sweeps: T0 pure current, T1 frozen integral, T2 bounded trim (default).")
    parser.add_argument("--combo-model", default="linear", choices=("linear", "quadratic_interaction"),
                        help="Extensor position model for --combo-test.")
    parser.add_argument("--combo-extensor-mode", default="position", choices=("position", "tension"),
                        help="Drive M11 to the model target or measure it under tension for --combo-test.")
    parser.add_argument("--defaults-path", default="")
    parser.add_argument("--cmd-topic", default="")
    parser.add_argument("--feedback-topic", default="")
    parser.add_argument("--boundary-path", default="", help="Workspace boundary_models.json for this hand.")
    parser.add_argument("--motor-endpoints", default="", help='JSON map of signed endpoints, e.g. {"6": -40}.')
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()
    if args.resume_csv and args.index_stabilize:
        args.index_stabilize = False
        args.flexion_order = "shallow_then_deep"
    if args.resume_csv and not args.flexion_order:
        parser.error("--resume-csv requires --flexion-order or --index-stabilize")
    if args.start_group < 1 or (args.start_group != 1 and not args.flexion_order):
        parser.error("--start-group must be positive and requires --flexion-order when not 1")
    if args.hold_strategy and (args.index_stabilize or args.flexion_order or args.combo_test):
        parser.error("--hold-strategy is only available for ordinary and side-only single sweeps")
    if args.hold_strategy is None:
        args.hold_strategy = mpt.DEFAULT_HOLD_STRATEGY
    return args


def main():
    args = _parse_args()
    script_dir = Path(__file__).resolve().parent
    defaults_path = (Path(args.defaults_path).expanduser() if args.defaults_path else
                     script_dir.parent / "config" / "motor_parameter.json")
    output_dir = (Path(args.output_dir).expanduser() if args.output_dir else
                  script_dir / "motor_test_logs" / "motor_position_collection")
    try:
        args.defaults_path = defaults_path
        defaults_hand = mpt._load_defaults_from_json(defaults_path, single_motor=not args.combo_test)[args.hand]
        violations = mpt._validate_tor_pair_safety(args.hand, defaults_hand["tor"])
        if violations:
            mpt._print_tor_safety_violations(args.hand, violations)
            return 1
        if args.combo_test:
            finger = args.finger or "index"
            if args.hand != "right" or finger != "index":
                raise ValueError("组合位控测试仅使用右手食指的实测系数")
            endpoints = None
        else:
            if args.combo_model != "linear" or args.combo_extensor_mode != "position":
                raise ValueError("组合模型和伸肌模式仅用于 --combo-test")
            finger = args.finger or ("index" if args.flexion_order else _select_finger())
            ordered_sweep = args.index_stabilize or args.flexion_order
            if ordered_sweep and finger not in ("index", "middle"):
                raise ValueError("稳定采集和顺序屈曲采集适用于左右手食指、中指")
            endpoints = _resolve_endpoints(args, finger, script_dir, side_only=args.side_only)
            if ordered_sweep:
                flexors = HAND_MOTOR_MAP[args.hand][finger]
                if any(endpoints[flexors[role]] > 0.0 for role in ("flex_deep", "flex_shallow")):
                    raise ValueError("顺序屈曲采集需要深屈和浅屈的收线边界为非正值")
                if args.flexion_order:
                    first_role = FLEXION_ORDERS[args.flexion_order][0]
                    first = flexors[first_role]
                    target = next(_flexion_conditions(endpoints[first], args.start_group), None)
                    if target is None:
                        raise ValueError("所选组合的条件边界为 0°，没有可采集的组")
                    print(f"{args.flexion_order} 从第 {args.start_group} 组开始，M{first:02d} 条件 {target:g}°", flush=True)
        destination = nullcontext()
        if args.resume_csv:
            path = args.resume_csv.expanduser()
            if path.parent == Path("."):
                path = output_dir / args.hand / finger / path
            destination = _resume_flexion_csv(path, args.hand, finger, args.flexion_order, args.start_group)
        with destination as stream:
            args.resume_stream = stream
            _run_ros(args, finger, endpoints, defaults_hand, output_dir)
    except (KeyboardInterrupt, EOFError):
        print("已停止采集")
        return 130
    except (OSError, KeyError, ValueError, RuntimeError, csv.Error) as exc:
        print(f"采集停止：{exc}")
        return 1
    return 0


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _interrupt)
    raise SystemExit(main())
