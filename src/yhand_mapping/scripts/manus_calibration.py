#!/usr/bin/env python3
import argparse
import importlib.util
import select
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Sequence, Tuple

import rclpy
import motor_position_test as mpt
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

try:
    from muscle_adjustment_defaults import DEFAULTS as MUSCLE_ADJUSTMENT_DEFAULTS
except ImportError as exc:
    MUSCLE_ADJUSTMENT_DEFAULTS = None
    MUSCLE_DEFAULTS_IMPORT_ERROR = exc
else:
    MUSCLE_DEFAULTS_IMPORT_ERROR = None

try:
    from devices_pkg.msg import Motor, YHandMsg
except ImportError as exc:
    Motor = None
    YHandMsg = None
    DEVICES_MSG_IMPORT_ERROR = exc
else:
    DEVICES_MSG_IMPORT_ERROR = None

# 发布频率 50 Hz.
from hand_motor_map import (
    named_motors,
)

PUBLISH_PERIOD_SEC = 0.02
DEFAULT_KD = 0.0
DEFAULT_KP = 0.0
# 非主动电机的保底张紧电流
DEFAULT_HOLD_CURRENT = -0.01
# 初始阶段默认电流（使用张紧电流）
INIT_HOLD_CURRENT = DEFAULT_HOLD_CURRENT
# Pretighten is disabled
PRETIGHTEN_FLAG = False
PRETIGHTEN_TORQUE = 0.0
PRETIGHTEN_MS = 0
MOTOR_COUNT = 28

# Action 1: 四指屈肌绝对位置（度）
ACTION1_TARGETS = {"index_deep": -400., "middle_deep": -420., "ring": -400., "pinky": -380.}

# Action 2: 先回零后直接进入位控“张开-闭合”循环（持续循环，手动停止）
ACTION2_TOGGLE_INTERVAL_SEC = 2
ACTION2_CYCLE_SEC = 2.0 * ACTION2_TOGGLE_INTERVAL_SEC
ACTION2_OPEN_EXT_CURRENT = -0.20
ACTION2_OPEN_FLEX_CURRENT = 0.20
ACTION2_CLOSE_EXT_CURRENT = 0.20
ACTION2_CLOSE_FLEX_CURRENT = -0.15

# Action 3: 拇指两路绝对位置（度）
ACTION3_OPPOSITION_DEG = -250.
ACTION3_LONG_FLEX_DEG = -400.

WAIT_LOG_INTERVAL_SEC = 2.0

ZERO_POSITION = 0.0

# 位控阶段无名指参数放大系数（基于 muscle_adjustment_defaults 默认值）
RING_POS_CTRL_VEL_SCALE = 1.15
RING_POS_CTRL_KP_SCALE = 1.45
RING_POS_CTRL_KD_SCALE = 1.30
RING_POS_CTRL_TOR_SCALE = 1.45

# Action 2 额外无名指位控增强（在位控基准增强后再次放大）
ACTION2_RING_CLOSE_VEL_EXTRA_SCALE = 1.25
ACTION2_RING_CLOSE_KP_EXTRA_SCALE = 1.20
ACTION2_RING_CLOSE_KD_EXTRA_SCALE = 1.15
ACTION2_RING_CLOSE_TOR_EXTRA_SCALE = 1.20

# 小拇指位控轻微降档（避免运动过快/过硬）
PINKY_POS_CTRL_VEL_SCALE = 0.92
PINKY_POS_CTRL_KP_SCALE = 0.90
PINKY_POS_CTRL_KD_SCALE = 0.92
PINKY_POS_CTRL_TOR_SCALE = 0.90


def _topics_for_hand(hand: str) -> Tuple[str, str]:
    if hand == "left":
        return "/yhand_left_cmd", "/yhand_left_feedback"
    if hand == "right":
        return "/yhand_right_cmd", "/yhand_right_feedback"
    raise ValueError(f"Unsupported hand={hand}, expected 'left' or 'right'.")


# 左手电机编号
LEFT_HAND_MOTORS = named_motors('left')

# 右手电机编号（与 right.py 的 CONTROL_MAP 对齐）
RIGHT_HAND_MOTORS = named_motors('right')

HAND_MOTORS_BY_SIDE = {
    "left": LEFT_HAND_MOTORS,
    "right": RIGHT_HAND_MOTORS,
}


def _action_motors(hand_motors: Dict[str, int]):
    active_flexion = {
        "index_deep": hand_motors["index_flex_deep"],
        "middle_deep": hand_motors["middle_flex_deep"],
        "ring": hand_motors["ring_flex"],
        "pinky": hand_motors["pinky_flex"],
    }
    active_extension = {
        "index": hand_motors["index_ext"],
        "middle": hand_motors["middle_ext"],
        "ring": hand_motors["ring_ext"],
        "pinky": hand_motors["pinky_ext"],
    }

    return active_flexion, active_extension


def _load_position_control_defaults(hand: str) -> Dict[str, list[float]]:
    defaults_map = MUSCLE_ADJUSTMENT_DEFAULTS
    if defaults_map is None:
        defaults_path = Path(__file__).resolve().with_name("muscle_adjustment_defaults.py")
        if defaults_path.exists():
            spec = importlib.util.spec_from_file_location(
                "muscle_adjustment_defaults_dynamic",
                str(defaults_path),
            )
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                defaults_map = getattr(mod, "DEFAULTS", None)

    if defaults_map is None:
        raise RuntimeError(
            "Cannot import muscle_adjustment_defaults.DEFAULTS. "
            "Please check scripts/muscle_adjustment_defaults.py."
        ) from MUSCLE_DEFAULTS_IMPORT_ERROR

    hand_defaults = defaults_map.get(hand)
    if not isinstance(hand_defaults, dict):
        raise RuntimeError(
            f"Cannot find hand defaults in muscle_adjustment_defaults.py: hand={hand}"
        )

    out: Dict[str, list[float]] = {}
    for key, fallback in (
        ("vel", 0.0),
        ("kp", 500.0),
        ("kd", 10.0),
        ("tor", DEFAULT_HOLD_CURRENT),
    ):
        values = list(hand_defaults.get(key, []))
        if len(values) < MOTOR_COUNT:
            values += [fallback] * (MOTOR_COUNT - len(values))
        elif len(values) > MOTOR_COUNT:
            values = values[:MOTOR_COUNT]

        normalized: list[float] = []
        for value in values:
            try:
                normalized.append(float(value))
            except (TypeError, ValueError):
                normalized.append(float(fallback))
        out[key] = normalized
    return out


class ManusCalibrationNode(mpt.MotorPositionTestNode):
    def __init__(
        self,
        hand: str,
        command_topic: str,
        feedback_topic: str,
        feedback_timeout_sec: float,
    ):
        defaults_path = Path(__file__).resolve().parent.parent / "config" / "motor_parameter.json"
        defaults = mpt._load_defaults_from_json(defaults_path, single_motor=True)[hand]
        violations = mpt._validate_tor_pair_safety(hand, defaults["tor"])
        if violations:
            mpt._print_tor_safety_violations(hand, violations)
            raise RuntimeError("全手回零参数检查失败")
        limit = mpt.zero_current_limit(defaults_path)
        super().__init__(
            hand, command_topic, feedback_topic, defaults,
            node_name=f"manus_calibration_{hand}",
            use_time_integral=True, flexor_current_limit=limit,
            **mpt.hand_zero_options(hand, limit),
        )
        self.set_all_zero_output()
        self.publish_timer.timer_period_ns = round(PUBLISH_PERIOD_SEC * 1e9)
        self.command_topic = command_topic
        self.feedback_topic = feedback_topic
        self.feedback_timeout_sec = float(feedback_timeout_sec)

        hand_motors = HAND_MOTORS_BY_SIDE[self.hand]
        self.thumb_opposition_motor = int(hand_motors["thumb_opposition"])
        self.thumb_long_flex_motor = int(hand_motors["thumb_long_flex"])
        self.action3_lock_motors = {
            int(hand_motors[name])
            for name in (
                "index_ext",
                "index_flex_superficial",
                "index_flex_deep",
                "index_abd",
                "index_add",
                "middle_ext",
                "middle_flex_superficial",
                "middle_flex_deep",
                "middle_abd",
                "middle_add",
                "ring_ext",
                "ring_flex",
                "ring_abd",
                "ring_add",
                "pinky_ext",
                "pinky_flex",
                "pinky_abd",
                "pinky_add",
            )
        }
        self.active_flexion, self.active_extension = _action_motors(hand_motors)
        self.action1_targets = {self.active_flexion[key]: pos for key, pos in ACTION1_TARGETS.items()}
        self.thumb_ids = tuple(mpt.HAND_MOTOR_MAP[hand]["thumb"].values())
        self.action3_targets = {
            self.thumb_opposition_motor: ACTION3_OPPOSITION_DEG,
            self.thumb_long_flex_motor: ACTION3_LONG_FLEX_DEG,
        }
        self.position_ctrl_defaults = _load_position_control_defaults(self.hand)
        self.position_ctrl_vel = [float(v) for v in self.position_ctrl_defaults["vel"]]
        self.position_ctrl_kp = [float(v) for v in self.position_ctrl_defaults["kp"]]
        self.position_ctrl_kd = [float(v) for v in self.position_ctrl_defaults["kd"]]
        self.position_ctrl_tor = [float(v) for v in self.position_ctrl_defaults["tor"]]
        self.ring_position_ctrl_motors = {
            int(hand_motors["ring_ext"]),
            int(hand_motors["ring_flex"]),
            int(hand_motors["ring_abd"]),
            int(hand_motors["ring_add"]),
        }
        self.pinky_position_ctrl_motors = {
            int(hand_motors["pinky_ext"]),
            int(hand_motors["pinky_flex"]),
            int(hand_motors["pinky_abd"]),
            int(hand_motors["pinky_add"]),
        }
        self._boost_ring_position_control_params()
        self._attenuate_pinky_position_control_params()
        self.action2_position_ctrl_vel = [float(v) for v in self.position_ctrl_vel]
        self.action2_position_ctrl_kp = [float(v) for v in self.position_ctrl_kp]
        self.action2_position_ctrl_kd = [float(v) for v in self.position_ctrl_kd]
        self.action2_position_ctrl_tor = [float(v) for v in self.position_ctrl_tor]
        self._boost_action2_ring_close_params()
        self.action2_open_position_ctrl_tor = list(self.position_ctrl_tor)
        for motor_id in self.active_extension.values():
            self.action2_open_position_ctrl_tor[motor_id - 1] = ACTION2_OPEN_EXT_CURRENT
            self.action2_position_ctrl_tor[motor_id - 1] = ACTION2_CLOSE_EXT_CURRENT
        for motor_id in (
            *self.active_flexion.values(),
            hand_motors["index_flex_superficial"],
            hand_motors["middle_flex_superficial"],
        ):
            self.action2_open_position_ctrl_tor[motor_id - 1] = ACTION2_OPEN_FLEX_CURRENT
        for motor_id in self.active_flexion.values():
            self.action2_position_ctrl_tor[motor_id - 1] = ACTION2_CLOSE_FLEX_CURRENT
        self.action1_recorded_positions = [0.0] * MOTOR_COUNT
        self.has_action1_recorded_positions = False
        self.action3_hold_positions = [0.0] * MOTOR_COUNT

        self.current_positions = [0.0] * MOTOR_COUNT
        self.current_velocities = [0.0] * MOTOR_COUNT
        self.has_feedback = False
        self._state_lock = threading.Lock()
        self.current_action = None
        self.idle_mode = "idle"
        self.action_done_event = threading.Event()
        self.action_done_message = ""
        self.phase = "init"
        self.phase_start_time = time.monotonic()
        self.last_logged_phase = ""
        self.stop_requested = False
        self.feedback_wait_start_ts = time.monotonic()
        self.last_wait_log_ts = 0.0
        self.bootstrap_send_count = 0

        self.get_logger().info(f"hand={self.hand}")
        self.get_logger().info(f"Command topic: {self.command_topic}")
        self.get_logger().info(f"Feedback topic: {self.feedback_topic}")
        self.get_logger().info(
            "Strategy: action-dependent control. "
            "Current-loop actions use kp/kd=0; position-control actions use per-motor defaults."
        )
        self.get_logger().info(
            f"Active flexion motors: {self.active_flexion}, active extension motors: {self.active_extension}"
        )
        self.get_logger().info(
            f"Action 3 thumb targets (deg): {self.action3_targets}"
        )
        self.get_logger().info(
            "Position-control params loaded from muscle_adjustment_defaults.py "
            "(per-motor vel/kp/kd/tor)."
        )
        self.get_logger().info(
            f"Ring-finger boost enabled: motors={sorted(self.ring_position_ctrl_motors)}, "
            f"vel_scale={RING_POS_CTRL_VEL_SCALE:.2f}, "
            f"kp_scale={RING_POS_CTRL_KP_SCALE:.2f}, kd_scale={RING_POS_CTRL_KD_SCALE:.2f}, "
            f"tor_scale={RING_POS_CTRL_TOR_SCALE:.2f}"
        )
        self.get_logger().info(
            f"Action2 ring extra boost: vel={ACTION2_RING_CLOSE_VEL_EXTRA_SCALE:.2f}, "
            f"kp={ACTION2_RING_CLOSE_KP_EXTRA_SCALE:.2f}, "
            f"kd={ACTION2_RING_CLOSE_KD_EXTRA_SCALE:.2f}, "
            f"tor={ACTION2_RING_CLOSE_TOR_EXTRA_SCALE:.2f}"
        )
        self.get_logger().info(
            f"Pinky-finger attenuation enabled: motors={sorted(self.pinky_position_ctrl_motors)}, "
            f"vel_scale={PINKY_POS_CTRL_VEL_SCALE:.2f}, "
            f"kp_scale={PINKY_POS_CTRL_KP_SCALE:.2f}, kd_scale={PINKY_POS_CTRL_KD_SCALE:.2f}, "
            f"tor_scale={PINKY_POS_CTRL_TOR_SCALE:.2f}"
        )

    def _boost_ring_position_control_params(self):
        for motor_id in self.ring_position_ctrl_motors:
            idx = motor_id - 1
            self.position_ctrl_vel[idx] = float(self.position_ctrl_vel[idx]) * RING_POS_CTRL_VEL_SCALE
            self.position_ctrl_kp[idx] = float(self.position_ctrl_kp[idx]) * RING_POS_CTRL_KP_SCALE
            self.position_ctrl_kd[idx] = float(self.position_ctrl_kd[idx]) * RING_POS_CTRL_KD_SCALE
            self.position_ctrl_tor[idx] = float(self.position_ctrl_tor[idx]) * RING_POS_CTRL_TOR_SCALE

    def _attenuate_pinky_position_control_params(self):
        for motor_id in self.pinky_position_ctrl_motors:
            idx = motor_id - 1
            self.position_ctrl_vel[idx] = float(self.position_ctrl_vel[idx]) * PINKY_POS_CTRL_VEL_SCALE
            self.position_ctrl_kp[idx] = float(self.position_ctrl_kp[idx]) * PINKY_POS_CTRL_KP_SCALE
            self.position_ctrl_kd[idx] = float(self.position_ctrl_kd[idx]) * PINKY_POS_CTRL_KD_SCALE
            self.position_ctrl_tor[idx] = float(self.position_ctrl_tor[idx]) * PINKY_POS_CTRL_TOR_SCALE

    def _boost_action2_ring_close_params(self):
        for motor_id in self.ring_position_ctrl_motors:
            idx = motor_id - 1
            self.action2_position_ctrl_vel[idx] = (
                float(self.action2_position_ctrl_vel[idx]) * ACTION2_RING_CLOSE_VEL_EXTRA_SCALE
            )
            self.action2_position_ctrl_kp[idx] = (
                float(self.action2_position_ctrl_kp[idx]) * ACTION2_RING_CLOSE_KP_EXTRA_SCALE
            )
            self.action2_position_ctrl_kd[idx] = (
                float(self.action2_position_ctrl_kd[idx]) * ACTION2_RING_CLOSE_KD_EXTRA_SCALE
            )
            self.action2_position_ctrl_tor[idx] = (
                float(self.action2_position_ctrl_tor[idx]) * ACTION2_RING_CLOSE_TOR_EXTRA_SCALE
            )

    def start_action(self, action_index: str):
        if action_index not in {"0", "1", "2", "3"}:
            raise ValueError(f"Unsupported action index: {action_index}")
        with self._state_lock:
            if self.current_action is not None:
                raise RuntimeError("Previous action is still running.")
            if self.idle_mode == "motor_control":
                self.set_all_zero_output()
                self.publish_timer.timer_period_ns = round(PUBLISH_PERIOD_SEC * 1e9)
            if action_index == "1":
                self.has_action1_recorded_positions = False
            self.current_action = action_index
            self.phase = "init"
            self.phase_start_time = time.monotonic()
            self.last_logged_phase = ""
            self.stop_requested = False
            self.action_done_message = ""
            self.action_done_event.clear()
        self.get_logger().info(f"Action {action_index} started.")

        if action_index in ("0", "1"):
            # Run the blocking motion routine on the terminal thread. ROS keeps spinning.
            while rclpy.ok() and not self.has_feedback:
                time.sleep(mpt.CONTROL_PERIOD_SEC)
            if not rclpy.ok():
                return
            self.publish_timer.timer_period_ns = round(mpt.CONTROL_PERIOD_SEC * 1e9)
            try:
                result = mpt._execute_all_zero(self) if action_index == "0" else self._run_action_one()
            except RuntimeError as exc:
                self.set_all_zero_output()
                result = f"动作中止，已释放输出（{exc}）"
            self._finish_action("motor_control", f"Action {action_index}: {result}")

    def _finish_action(self, idle_mode: str, message: str):
        with self._state_lock:
            self.current_action = None
            self.stop_requested = False
            self.idle_mode = idle_mode
            self.action_done_message = message
            self.action_done_event.set()
        self.get_logger().info(message)

    def request_stop_for_loop_actions(self) -> bool:
        with self._state_lock:
            if self.current_action not in {"2", "3"}:
                return False
            self.stop_requested = True
            return True

    def _is_stop_requested_for(self, action_index: str) -> bool:
        with self._state_lock:
            return self.current_action == action_index and self.stop_requested

    def wait_action_done(self, timeout_sec: float | None = None) -> bool:
        return self.action_done_event.wait(timeout=timeout_sec)

    def consume_action_done_message(self) -> str:
        with self._state_lock:
            msg = self.action_done_message
            self.action_done_message = ""
            return msg

    def _record_action1_positions(self, positions=None):
        with self._state_lock:
            self.action1_recorded_positions = list(self.current_positions if positions is None else positions)
            self.has_action1_recorded_positions = True
        self.get_logger().info(
            "Action 1 final motor positions recorded for Action 2 position control."
        )

    def _feedback_cb(self, msg: YHandMsg):
        super()._feedback_cb(msg)
        if len(msg.motors) < MOTOR_COUNT:
            return
        self.current_positions = [float(msg.motors[i].pos) for i in range(MOTOR_COUNT)]
        self.current_velocities = [float(msg.motors[i].vel) for i in range(MOTOR_COUNT)]
        if not self.has_feedback:
            # Start action timing from the first valid feedback frame.
            self.phase = "init"
            self.phase_start_time = time.monotonic()
            self.last_logged_phase = ""
            self.get_logger().info("Received first feedback frame, current commands enabled.")
        self.has_feedback = True

    def _log_waiting_state(self):
        cmd_sub_count = self.count_subscribers(self.command_topic)
        fb_pub_count = self.count_publishers(self.feedback_topic)
        self.get_logger().info(
            "Waiting for feedback before sending current commands. "
            f"cmd_subscribers={cmd_sub_count}, feedback_publishers={fb_pub_count}"
        )

    def _publish_idle(self):
        if self.idle_mode == "hold_action1_pose":
            self.publish_action1_recorded_position()
        elif self.idle_mode == "hold_zero_pos":
            self.publish_all_zero_position()
        elif self.idle_mode == "hold_action2_zero_pos":
            self.publish_action2_zero_position()
        else:
            self.publish_currents({}, default_current=INIT_HOLD_CURRENT)

    def _publish_cb(self):
        now = time.monotonic()
        if not self.has_feedback:
            # Important: Y_Hand_Node only publishes feedback after receiving a command.
            # So we must send a safe bootstrap command to break startup deadlock.
            self.publish_currents({}, default_current=INIT_HOLD_CURRENT)
            self.bootstrap_send_count += 1
            if (now - self.last_wait_log_ts) >= WAIT_LOG_INTERVAL_SEC:
                self.last_wait_log_ts = now
                self._log_waiting_state()
                self.get_logger().info(
                    f"Bootstrap command sent while waiting for first feedback, "
                    f"count={self.bootstrap_send_count}"
                )
            if self.feedback_timeout_sec > 0.0 and (now - self.feedback_wait_start_ts) >= self.feedback_timeout_sec:
                self.get_logger().error(
                    "Feedback wait timeout. Please check hand selection/topics/driver state. "
                    f"hand={self.hand}, cmd_topic={self.command_topic}, feedback_topic={self.feedback_topic}"
                )
                rclpy.shutdown()
            return

        with self._state_lock:
            action = self.current_action
            # Keep the motor controller's hold or released output until the next action.
            if action in ("0", "1") or (action is None and self.idle_mode == "motor_control"):
                super()._publish_cb()
                return

        if action is None:
            self._publish_idle()
            return

        elapsed = now - self.phase_start_time
        if action == "2":
            self._run_action_two(now, elapsed)
        elif action == "3":
            try:
                self._run_action_three(now)
            except RuntimeError as exc:
                self.set_all_zero_output()
                self._finish_action("motor_control", f"Action 3 中止，已释放全部输出（{exc}）")
            super()._publish_cb()
        else:
            self._publish_idle()

    def _start_flexion(self, feedback):
        ramps = {}
        matrix = [[0.] * 5 for _ in range(MOTOR_COUNT)]
        for mid, target in self.action1_targets.items():
            idx = mid - 1
            speed, accel = mpt.single_motor_limits(self.hand, mid)
            ramp = mpt.PositionRamp(feedback[idx].pos, target, speed_deg_s=speed, accel_deg_s2=accel,
                                    release_ki=mpt.INTERACTIVE_RELEASE_KI)
            ramps[mid] = ramp
            matrix[idx] = [ramp.start, 0., 0., self.defaults_hand["kp"][idx], self.defaults_hand["kd"][idx]]
            self._apply_antagonist_release_current(matrix, mid, mpt.INTERACTIVE_RELEASE_CURRENT_A[self.hand])
        with self._lock:
            self._set_command_matrix_locked(matrix)
            for mid, ramp in ramps.items():
                self._parallel_ramps[mid - 1] = ramp
                self._position_integral_limits[mid] = mpt.SINGLE_MOTOR_INTEGRAL_LIMIT_A
                self._arm_flexor_locked(mid, ramp.target)
        return ramps

    def _hold_flexor(self, mid):
        # Freeze this channel's arrival compensation without resetting the other ramps.
        hold = mpt.SingleMotorHold(mid, self.action1_targets[mid], tolerance_deg=mpt.INTERACTIVE_ARRIVAL_TOL_DEG)
        with self._lock:
            mpt.check_flexor_stop(self)
            del self._parallel_ramps[mid - 1]
            del self._position_integral_limits[mid]
            self._flexor_payouts = [guard for guard in self._flexor_payouts if guard.mid != mid]
            for ext in mpt._get_antagonist_motors(self.hand, mid):
                self.command_matrix[ext - 1][2] = mpt.TENSION_CURRENT_A
            if not self._parallel_ramps:
                for channel, row in enumerate(self.command_matrix, 1):
                    if channel not in self.action1_targets:
                        row[2] = mpt.TENSION_CURRENT_A
            hold.initial = hold.current = self.command_matrix[mid - 1][2]
            hold.start_window()
        return hold

    def _run_action_one(self):
        feedback, previous = mpt.checked_feedback(self, "四指屈曲前")
        ramps = self._start_flexion(feedback)
        started = time.monotonic()
        counts = dict.fromkeys(ramps, 0)
        holds = {}
        while rclpy.ok():
            feedback, ts = mpt.checked_feedback(self, "四指屈曲")
            mpt.check_flexor_stop(self)
            for mid, ramp in ramps.items():
                error = ramp.target - feedback[mid - 1].pos
                if mid in holds:
                    holds[mid].update(self, ts, error)
                    continue
                if time.monotonic() - started > ramp.duration + mpt.SINGLE_MOTOR_TIMEOUT_SEC:
                    raise RuntimeError(f"M{mid:02d} 到位超时")
                if ts <= previous:
                    continue
                arrived = (ramp.final_ts is not None and ts >= ramp.final_ts
                           and abs(error) <= mpt.INTERACTIVE_ARRIVAL_TOL_DEG)
                counts[mid] = counts[mid] + 1 if arrived else 0
                if counts[mid] >= mpt.ARRIVAL_CONFIRM_FRAMES:
                    holds[mid] = self._hold_flexor(mid)
            previous = ts
            if len(holds) == len(ramps) and all(ts >= h.started_at + mpt.TENSION_SEC for h in holds.values()):
                drift = [mid for mid, h in holds.items() if abs(h.target - feedback[mid - 1].pos) > h.tolerance_deg]
                if drift:
                    raise RuntimeError(f"保持结束时电机 {drift} 超差")
                self._record_action1_positions([fb.pos for fb in feedback])
                return "四指到位并保持，已记录 28 路实测位置"
            time.sleep(mpt.CONTROL_PERIOD_SEC)
        raise RuntimeError("ROS 已关闭")

    def _run_action_two(self, now: float, elapsed: float):
        if self.phase == "init":
            with self._state_lock:
                has_recorded = self.has_action1_recorded_positions
            if not has_recorded:
                self.publish_all_zero_position()
                self._finish_action(
                    "hold_zero_pos",
                    "Action 2 aborted: Action 1 positions not recorded. Please run Action 1 first.",
                )
                return
            # No startup waiting: immediately enter open/close oscillation.
            self.phase = "oscillate_open_close"
            self.phase_start_time = now
            self._log_phase_once("Action 2: start immediate open/close loop (position control).")
            return

        if self.phase == "oscillate_open_close":
            if self._is_stop_requested_for("2"):
                self.publish_action2_zero_position()
                self._finish_action(
                    "hold_action2_zero_pos",
                    "Action 2 stopped by user. Returned to initial position (zero).",
                )
                return

            cycle_elapsed = elapsed % ACTION2_CYCLE_SEC
            if cycle_elapsed < ACTION2_TOGGLE_INTERVAL_SEC:
                self._log_phase_once("Action 2: open/close loop - open (position control).")
                self.publish_action2_zero_position()
            else:
                self._log_phase_once("Action 2: open/close loop - close (position control).")
                self.publish_action1_recorded_position()
            return

        self.publish_all_zero_position()
        self._finish_action(
            "hold_zero_pos",
            "Action 2 finished. Holding initial position (zero) in position control.",
        )

    def _start_thumb_leg(self, feedback, now, returning):
        # Rebuild from the original four-finger pose, even after many cycles.
        matrix = [[0., 0., DEFAULT_HOLD_CURRENT, 0., 0.] for _ in range(MOTOR_COUNT)]
        for mid in self.action3_lock_motors:
            i = mid - 1
            matrix[i] = [self.action3_hold_positions[i], self.position_ctrl_vel[i],
                         self.position_ctrl_tor[i], self.position_ctrl_kp[i], self.position_ctrl_kd[i]]
        self.phase = "thumb_return" if returning else "thumb_opposition"
        if returning:
            zero = mpt.ProfiledZero("R1", feedback, self.zero_tolerance_deg, hand=self.hand,
                                    ramp_limits=mpt.C_ZERO_RAMP_LIMITS, confirm_motor_ids=self.thumb_ids,
                                    control_only_confirmed=True)
            for mid in self.thumb_ids:
                kd = self.zero_extensor_kd if mid in mpt.ASSIST_DURATION_CATEGORY[self.hand]["extensor"] else mpt.ZERO_KD
                matrix[mid - 1] = [zero.starts[mid - 1], 0., 0., mpt.ZERO_KP, kd]
            self.thumb_deadline = now + mpt.ZERO_TIMEOUT_SEC
            with self._lock:
                self._set_command_matrix_locked(matrix)
                self._zero_feedback = zero
                self._arm_thumb_guards_locked(dict.fromkeys(self.thumb_ids, 0.))
            return

        with self._lock:
            self._set_command_matrix_locked(matrix)
            self._start_thumb_axis_locked(self.thumb_opposition_motor, feedback, now)

    def _start_thumb_axis_locked(self, mid, feedback, now):
        i = mid - 1
        goal = self.action3_targets[mid]
        speed, accel = mpt.single_motor_limits(self.hand, mid)
        ramp = mpt.PositionRamp(feedback[i].pos, goal, speed_deg_s=speed,
                                accel_deg_s2=accel, release_ki=mpt.INTERACTIVE_RELEASE_KI)
        # Clear the previous payout before selecting this axis's antagonists.
        # Long flexion is free during opposition. Preserve M28/M14 during flexion.
        for channel in self.thumb_ids:
            if channel != self.thumb_opposition_motor:
                self.command_matrix[channel - 1] = [0.] * 5
        self._apply_antagonist_release_current(
            self.command_matrix, mid, mpt.INTERACTIVE_RELEASE_CURRENT_A[self.hand])
        self.command_matrix[i] = [ramp.start, 0., 0., self.defaults_hand["kp"][i], self.defaults_hand["kd"][i]]
        self._parallel_ramps[i] = ramp
        self._position_integral_limits[mid] = mpt.SINGLE_MOTOR_INTEGRAL_LIMIT_A
        if mid == self.thumb_long_flex_motor:
            self._arm_flexor_locked(mid, goal)
        else:
            self._arm_thumb_guards_locked({mid: goal})
        self.thumb_deadline = now + ramp.duration + mpt.SINGLE_MOTOR_TIMEOUT_SEC

    def _arm_thumb_guards_locked(self, targets):
        # Monitor stalls independently of antagonist payout.
        for mid, target in targets.items():
            self._flexor_payouts.append(mpt.FlexorPayout(
                mid, target, (), self.flexor_current_limit, float("inf")))

    def _run_action_three(self, now):
        feedback, _ = mpt.checked_feedback(self, "拇指循环")
        mpt.check_flexor_stop(self)
        stopping = self._is_stop_requested_for("3")
        if self.phase == "init":
            self.publish_timer.timer_period_ns = round(mpt.CONTROL_PERIOD_SEC * 1e9)
            self.action3_hold_positions = [fb.pos for fb in feedback]
            self._start_thumb_leg(feedback, now, returning=stopping)
            return
        returning = self.phase == "thumb_return"
        if stopping and not returning:
            self._start_thumb_leg(feedback, now, returning=True)
            return
        # The preceding publish tick sent the endpoint when final_ts was set.
        # Tracking error does not gate the next leg. Keep the motion watchdog.
        if returning:
            zero = self.absolute_zero_feedback()
            if zero is None:
                raise RuntimeError("拇指回零控制已中断")
            pending = zero.ramp is not None and zero.ramp.final_ts is None
        else:
            pending = any(r.final_ts is None for r in self._parallel_ramps.values())
        if pending:
            if now >= self.thumb_deadline:
                raise RuntimeError(f"拇指轨迹执行超时（{self.phase}）")
            return
        if returning:
            if stopping:
                self._finish_action("motor_control", "Action 3 已停止，拇指 6 路继续下发零位目标。")
            else:
                self._start_thumb_leg(feedback, now, returning=False)
            return
        if self.phase == "thumb_opposition":
            # Keep the completed opposition trajectory and its compensation active.
            with self._lock:
                self._start_thumb_axis_locked(self.thumb_long_flex_motor, feedback, now)
            self.phase = "thumb_flexion"
        else:
            self._start_thumb_leg(feedback, now, returning=True)

    def _log_phase_once(self, message: str):
        if self.phase != self.last_logged_phase:
            self.get_logger().info(message)
            self.last_logged_phase = self.phase

    def publish_currents(self, motor_current: Dict[int, float], default_current: float):
        msg = YHandMsg()
        motors = []
        for motor_id in range(1, MOTOR_COUNT + 1):
            current = motor_current.get(motor_id, default_current)
            motors.append(
                Motor(
                    pos=float(self.current_positions[motor_id - 1]),
                    vel=float(self.current_velocities[motor_id - 1]),
                    tor=float(current),
                    kp=float(DEFAULT_KP),
                    kd=float(DEFAULT_KD),
                )
            )
        msg.motors = motors
        msg.pretightenforce.flag = PRETIGHTEN_FLAG
        msg.pretightenforce.torque = PRETIGHTEN_TORQUE
        msg.pretightenforce.ms = PRETIGHTEN_MS
        self.publisher.publish(msg)

    def _normalize_control_vector(
        self,
        values: float | Sequence[float],
        fallback_values: Sequence[float],
    ) -> list[float]:
        if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
            normalized = list(values)
            if len(normalized) < MOTOR_COUNT:
                normalized += list(fallback_values[len(normalized) : MOTOR_COUNT])
            elif len(normalized) > MOTOR_COUNT:
                normalized = normalized[:MOTOR_COUNT]

            out: list[float] = []
            for idx, value in enumerate(normalized):
                try:
                    out.append(float(value))
                except (TypeError, ValueError):
                    out.append(float(fallback_values[idx]))
            return out

        try:
            scalar = float(values)
        except (TypeError, ValueError):
            scalar = float(fallback_values[0]) if fallback_values else 0.0
        return [scalar] * MOTOR_COUNT

    def publish_position_targets(
        self,
        target_positions: list[float],
        kp: float | Sequence[float],
        kd: float | Sequence[float],
        tor: float | Sequence[float],
        target_vel: float | Sequence[float],
    ):
        if len(target_positions) < MOTOR_COUNT:
            target_positions = target_positions + [ZERO_POSITION] * (MOTOR_COUNT - len(target_positions))
        elif len(target_positions) > MOTOR_COUNT:
            target_positions = target_positions[:MOTOR_COUNT]

        kp_values = self._normalize_control_vector(kp, self.position_ctrl_kp)
        kd_values = self._normalize_control_vector(kd, self.position_ctrl_kd)
        tor_values = self._normalize_control_vector(tor, self.position_ctrl_tor)
        vel_values = self._normalize_control_vector(target_vel, self.position_ctrl_vel)

        msg = YHandMsg()
        motors = []
        for idx in range(MOTOR_COUNT):
            motors.append(
                Motor(
                    pos=float(target_positions[idx]),
                    vel=float(vel_values[idx]),
                    tor=float(tor_values[idx]),
                    kp=float(kp_values[idx]),
                    kd=float(kd_values[idx]),
                )
            )
        msg.motors = motors
        msg.pretightenforce.flag = PRETIGHTEN_FLAG
        msg.pretightenforce.torque = PRETIGHTEN_TORQUE
        msg.pretightenforce.ms = PRETIGHTEN_MS
        self.publisher.publish(msg)

    def publish_all_zero_position(self):
        self.publish_position_targets(
            target_positions=[ZERO_POSITION] * MOTOR_COUNT,
            kp=self.position_ctrl_kp,
            kd=self.position_ctrl_kd,
            tor=self.position_ctrl_tor,
            target_vel=self.position_ctrl_vel,
        )

    def publish_action1_recorded_position(self):
        with self._state_lock:
            has_recorded = self.has_action1_recorded_positions
            recorded = [float(v) for v in self.action1_recorded_positions]
        if not has_recorded:
            self.publish_all_zero_position()
            return
        self.publish_position_targets(
            target_positions=recorded,
            kp=self.action2_position_ctrl_kp,
            kd=self.action2_position_ctrl_kd,
            tor=self.action2_position_ctrl_tor,
            target_vel=self.action2_position_ctrl_vel,
        )

    def publish_action2_zero_position(self):
        self.publish_position_targets(
            target_positions=[ZERO_POSITION] * MOTOR_COUNT,
            kp=self.position_ctrl_kp,
            kd=self.position_ctrl_kd,
            tor=self.action2_open_position_ctrl_tor,
            target_vel=self.position_ctrl_vel,
        )


def select_action() -> str:
    print("Select action:")
    print("  0: 全手回零（与 motor_position_test 的 z 相同，C 组同步轨迹）")
    print("  1: 四指同步屈曲（食指深屈 -400°，中指深屈 -420°，无名指屈 -400°，小指屈 -380°）")
    print(f"  2: 位控循环张开-闭合（开合间隔{ACTION2_TOGGLE_INTERVAL_SEC:.1f}s，运行中输入o停止并回初始位）")
    print(f"  3: 先对掌 {ACTION3_OPPOSITION_DEG:g}°，保持对掌再长屈 {ACTION3_LONG_FLEX_DEG:g}°，拇指 6 路 z 回零循环，输入 o 回零停止")
    print("  x: 退出")
    while True:
        choice = input("Input action index (0/1/2/3/x): ").strip().lower()
        if choice in {"0", "1", "2", "3", "x"}:
            return choice
        print("Invalid input. Please enter 0, 1, 2, 3 or x.")


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Current-loop calibration actions for Y-Hand.")
    parser.add_argument("--hand", choices=["left", "right"], default="left", help="Target hand.")
    parser.add_argument(
        "--action",
        choices=["0", "1", "2", "3"],
        default="",
        help="Calibration action index. If omitted, interactive selection is used.",
    )
    parser.add_argument(
        "--cmd-topic",
        default="",
        help="Command topic override. Defaults by hand: left=/yhand_left_cmd, right=/yhand_right_cmd.",
    )
    parser.add_argument(
        "--feedback-topic",
        default="",
        help="Feedback topic override. Defaults by hand: left=/yhand_left_feedback, right=/yhand_right_feedback.",
    )
    parser.add_argument(
        "--feedback-timeout-sec",
        type=float,
        default=12.0,
        help="Wait timeout for first feedback. <=0 means wait forever.",
    )
    return parser.parse_known_args(argv)


def _spin_node(node: Node):
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        return
    except KeyboardInterrupt:
        return


def _read_terminal_command_nonblocking() -> str | None:
    try:
        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
    except (OSError, ValueError):
        return None
    if not ready:
        return None
    line = sys.stdin.readline()
    if not line:
        return None
    return line.strip().lower()


def main(args=None):
    cli_args, ros_args = _parse_args(args)

    command_topic, feedback_topic = _topics_for_hand(cli_args.hand)
    if cli_args.cmd_topic:
        command_topic = cli_args.cmd_topic
    if cli_args.feedback_topic:
        feedback_topic = cli_args.feedback_topic

    rclpy.init(args=ros_args)
    node = ManusCalibrationNode(
        hand=cli_args.hand,
        command_topic=command_topic,
        feedback_topic=feedback_topic,
        feedback_timeout_sec=cli_args.feedback_timeout_sec,
    )
    spin_thread = threading.Thread(target=_spin_node, args=(node,), daemon=True)
    spin_thread.start()

    try:
        next_action = cli_args.action if cli_args.action else select_action()
        while rclpy.ok():
            if next_action == "x":
                print("Exit requested by user.")
                break

            try:
                node.start_action(next_action)
            except RuntimeError as exc:
                print(f"Action start skipped: {exc}")
                time.sleep(0.2)
                continue

            if next_action in {"2", "3"}:
                print("Action running. Input 'o' then Enter to stop and return to zero.")

            while rclpy.ok():
                if next_action in {"2", "3"}:
                    cmd = _read_terminal_command_nonblocking()
                    if cmd == "o":
                        if node.request_stop_for_loop_actions():
                            print("Stop requested. Returning to zero...")
                    elif cmd:
                        print(f"Unknown runtime command: {cmd}. Use 'o' to stop current loop action.")
                if node.wait_action_done(timeout_sec=0.2):
                    break

            if not rclpy.ok():
                break

            done_msg = node.consume_action_done_message()
            if done_msg:
                print(done_msg)

            next_action = select_action()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=1.0)


if __name__ == "__main__":
    if DEVICES_MSG_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Cannot import devices_pkg.msg (YHandMsg/Motor). "
            "Please source the ROS2 workspace before running this script."
        ) from DEVICES_MSG_IMPORT_ERROR
    main()
