#!/usr/bin/env python3
import argparse
import copy
from collections import deque
import csv
import importlib.util
import json
import math
import os
import signal
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions

try:
    from devices_pkg.msg import Motor, YHandMsg
except ImportError as exc:  # pragma: no cover
    Motor = None
    YHandMsg = None
    DEVICES_MSG_IMPORT_ERROR = exc
else:
    DEVICES_MSG_IMPORT_ERROR = None


from hand_motor_map import (
    FLEXOR_MOTOR_IDS_BY_HAND, FINGER_MOTOR_IDS_BY_HAND, HAND_MOTOR_MAP, MAPPING_VERSION, MOTOR_COUNT,
    WRIST_MOTOR_MAP, finger_assist_motor_layout,
)
from yhand_pretighten import ZERO_CONFIRMATIONS, ZERO_TIMEOUT_SEC, ZERO_TOLERANCE_DEG, ZeroFeedback

CONTROL_PERIOD_SEC = 0.01
SINGLE_MOTOR_SPEED_DEG_S = 200.0
SINGLE_MOTOR_ACCEL_DEG_S2 = 500.0
RIGHT_FLEXOR_SPEED_DEG_S = 300.0
RIGHT_FLEXOR_ACCEL_DEG_S2 = 750.0
LEGACY_CONTROL_PERIOD_SEC = 0.02
ARRIVAL_POS_TOL = 7.0
INTERACTIVE_ARRIVAL_TOL_DEG = 3.0
INTERACTIVE_RELEASE_KI = 0.15  # C3. Set to None for the symmetric baseline.
SINGLE_MOTOR_VELOCITY_FF_SCALE = 1.0
ARRIVAL_CONFIRM_FRAMES = 30
SINGLE_MOTOR_TIMEOUT_SEC = 5.0
POSITION_INTEGRAL_GAIN = 0.001
# Existing motor profiles specify gain per feedback frame at 50 Hz.
INTEGRAL_REFERENCE_HZ = 50.0
ZERO_KI = POSITION_INTEGRAL_GAIN * INTEGRAL_REFERENCE_HZ
INTEGRAL_FULL_ERROR_DEG = 10.0
INTEGRAL_MIN_WEIGHT = 0.30
INTEGRAL_MAX_INTERVAL_SEC = 0.1
SINGLE_MOTOR_INTEGRAL_ERROR_LIMIT_DEG = 30.0
SINGLE_MOTOR_INTEGRAL_LIMIT_A = 0.50
SETTLE_KI = 0.01
SETTLE_TRIM_LIMIT_A = 0.05
SETTLE_TENSION_SEC = 0.2
SETTLE_ERROR_DEG = 1.0
SETTLE_SPAN_DEG = 0.2
SETTLE_STABLE_SEC = 0.4
SETTLE_TIMEOUT_SEC = 3.0
RETURN_ZERO_TIMEOUT_SEC = 6.0
REPLAY_SNAPSHOT_TIMEOUT_SEC = 6.0
FEEDBACK_STALE_SEC = 1.0
TOPIC_CONFLICT_CONFIRM_SEC = 2.0
TOR_PAIR_MAX_DIFF_A = 0.1
FLEXOR_PAYOUT_A = 0.05
# Absolute extensor feedback angle. Single-flexor fingers use the deep limit.
PAYOUT_LIMITS_DEG = {
    hand: {motors[role]: limit
           for motors in fingers.values()
           for role, limit in (("flex_deep", 500.), ("flex_shallow", 200.), ("flexor", 500.))
           if role in motors}
    for hand, fingers in HAND_MOTOR_MAP.items()
}
ANTAGONIST_RELEASE_CURRENT_A = 0.02
INTERACTIVE_RELEASE_CURRENT_A = {"left": ANTAGONIST_RELEASE_CURRENT_A, "right": FLEXOR_PAYOUT_A}
ARRIVED_TENSION_CURRENT_A = -0.08  # Paired motion and historical tuning protocols.
HOLD_STRATEGIES = ("T0", "T1", "T2")
DEFAULT_HOLD_STRATEGY = "T2"
TENSION_CURRENT_A = -0.05
TENSION_SEC = 3.0
FROZEN_HOLD_SEC = 1.0
ZERO_SWAY_RELEASE_TOR_A = 0.1
ZERO_SWAY_RELEASE_SEC = 0.0
ZERO_FLEXOR_RELEASE_TOR_A = 0.2
ZERO_FLEXOR_RELEASE_SEC = 0.5
DEFAULT_ZERO_PROFILE = "R1"
C_ZERO_RAMP_LIMITS = (500., 1250.)  # deg/s, deg/s²
HAND_ZERO_PROFILE = "C"
INTERACTIVE_ZERO_TOLERANCE_DEG = {"right": 3., "left": 3.}
ZERO_STABLE_SPAN_DEG = 1.0
ZERO_STABLE_FRAMES = 30
FLEXOR_RELEASE_HOLD_SEC = 2.0
ZERO_RELEASE_KI = 0.15
# M2 Demo zero-position gains, integral limit, and release time.
ZERO_KP = 500.0
ZERO_KD = 10.0
INTERACTIVE_ZERO_EXTENSOR_KD = {"left": 5., "right": 5.0}
ZERO_INTEGRAL_LIMIT = 1.0
ZERO_OUTPUT_RELEASE_SEC = 0.5
SNAPSHOT_FILE_SCHEMA = "motor_position_test.snapshot.v1"
MOTOR_FEEDBACK_RECORD_IDS_BY_HAND = dict(FINGER_MOTOR_IDS_BY_HAND)

# Antagonist-assist modes and default release current.
ASSIST_MODE_OFF = "off"
ASSIST_MODE_RELEASE = "release_tor"
ASSIST_RELEASE_TOR = 0.5
# Thumb opposition <-> sway cross-release current (A).
ASSIST_RELEASE_TOR_THUMB_OPPOSITION_SWAY = 0.5
# Thumb opposition <-> sway cross-release duration (sec).
ASSIST_RELEASE_SEC_THUMB_OPPOSITION_SWAY = 0.2
# Fallback assist release duration used only when motor category is unknown.
ASSIST_RELEASE_SEC = 0.5
# Legacy fixed sway release duration.
# Kept only as last-resort fallback when sway per-degree config is unavailable.
ASSIST_RELEASE_SEC_SWAY_FIXED = 0.3
# Delta-based release scaling:
# release_sec = delta_deg * per_deg * scale(delta_deg)
ASSIST_RELEASE_DELTA_SWITCH_DEG = 20.0
ASSIST_RELEASE_PER_DEG_SCALE_SMALL_DELTA = 0.3
ASSIST_RELEASE_PER_DEG_SCALE_LARGE_DELTA = 1.0

# Finger-centric assist configuration (keep each finger's parameters together).
FINGER_ASSIST_CONFIG = {'left': {'index': {'ext_release_per_deg': {'deep': {'per_deg': 0.0015, 'release_tor': 0.5},
                                            'superficial': {'per_deg': 0.0027, 'release_tor': 0.5}},
                    'flex_release_per_deg': {'deep': {'per_deg': 0.001, 'release_tor': 0.5},
                                             'superficial': {'per_deg': 0.001, 'release_tor': 0.5}},
                    'sway_pair_release_per_deg_on_extflex': {'ext': {'abd': 0.00018,
                                                                     'add': 0.00018,
                                                                     'release_tor': 0.5},
                                                             'flex': {'abd': 0.0001,
                                                                      'add': 5e-05,
                                                                      'release_tor': 0.5}}},
          'middle': {'ext_release_per_deg': {'deep': {'per_deg': 0.0015, 'release_tor': 0.45},
                                             'superficial': {'per_deg': 0.0019,
                                                             'release_tor': 0.45}},
                     'flex_release_per_deg': {'deep': {'per_deg': 0.0008, 'release_tor': 0.5},
                                              'superficial': {'per_deg': 0.0008,
                                                              'release_tor': 0.5}},
                     'sway_pair_release_per_deg_on_extflex': {'ext': {'abd': 0.00015,
                                                                      'abd_release_tor': 0.5,
                                                                      'add': 0.0001,
                                                                      'add_release_tor': 0.4},
                                                              'flex': {'abd': 0.0,
                                                                       'add': 0.0,
                                                                       'release_tor': 0.5}}},
          'ring': {'ext_release_per_deg': {'deep': {'per_deg': 0.0015, 'release_tor': 0.5},
                                           'superficial': {'per_deg': 0.0015, 'release_tor': 0.5}},
                   'flex_release_per_deg': {'deep': {'per_deg': 0.001, 'release_tor': 0.5},
                                            'superficial': {'per_deg': 0.001, 'release_tor': 0.5}},
                   'sway_pair_release_per_deg_on_extflex': {'ext': {'abd': 0.00015,
                                                                    'add': 0.00013,
                                                                    'release_tor': 0.5},
                                                            'flex': {'abd': 0.00015,
                                                                     'add': 8e-05,
                                                                     'release_tor': 0.5}}},
          'little': {'ext_release_per_deg': {'deep': {'per_deg': 0.0015, 'release_tor': 0.5},
                                             'superficial': {'per_deg': 0.0015,
                                                             'release_tor': 0.5}},
                     'flex_release_per_deg': {'deep': {'per_deg': 0.001, 'release_tor': 0.5},
                                              'superficial': {'per_deg': 0.001,
                                                              'release_tor': 0.5}},
                     'sway_pair_release_per_deg_on_extflex': {'ext': {'abd': 0.0001,
                                                                      'add': 0.00015,
                                                                      'release_tor': 0.5},
                                                              'flex': {'abd': 5e-05,
                                                                       'add': 0.00015,
                                                                       'release_tor': 0.5}}},
          'thumb': {'ext_release_per_deg': 0.0015,
                    'flex_release_per_deg': {'short_ext': 0.002, 'long_ext': 0.0005},
                    'sway_pair_release_per_deg_on_extflex': {'ext': {'abd': 0.0,
                                                                     'add': 0.0,
                                                                     'release_tor': 0.5},
                                                             'flex': {'abd': 0.0,
                                                                      'add': 0.0,
                                                                      'release_tor': 0.5}}}},
 'right': {'index': {'ext_release_per_deg': {'deep': {'per_deg': 0.0015, 'release_tor': 0.5},
                                             'superficial': {'per_deg': 0.0027,
                                                             'release_tor': 0.5}},
                     'flex_release_per_deg': {'deep': {'per_deg': 0.005, 'release_tor': 0.5},
                                              'superficial': {'per_deg': 0.001,
                                                              'release_tor': 0.5}},
                     'sway_pair_release_per_deg_on_extflex': {'ext': {'abd': 0.00018,
                                                                      'add': 0.00018,
                                                                      'release_tor': 0.5},
                                                              'flex': {'abd': 0.0001,
                                                                       'add': 5e-05,
                                                                       'release_tor': 0.5}}},
           'middle': {'ext_release_per_deg': {'deep': {'per_deg': 0.0015, 'release_tor': 0.45},
                                              'superficial': {'per_deg': 0.0019,
                                                              'release_tor': 0.45}},
                      'flex_release_per_deg': {'deep': {'per_deg': 0.0008, 'release_tor': 0.5},
                                               'superficial': {'per_deg': 0.0008,
                                                               'release_tor': 0.5}},
                      'sway_pair_release_per_deg_on_extflex': {'ext': {'abd': 0.00015,
                                                                       'abd_release_tor': 0.5,
                                                                       'add': 0.0001,
                                                                       'add_release_tor': 0.4},
                                                               'flex': {'abd': 0.0,
                                                                        'add': 0.0,
                                                                        'release_tor': 0.5}}},
           'ring': {'ext_release_per_deg': {'deep': {'per_deg': 0.0015, 'release_tor': 0.5},
                                            'superficial': {'per_deg': 0.0015, 'release_tor': 0.5}},
                    'flex_release_per_deg': {'deep': {'per_deg': 0.001, 'release_tor': 0.5},
                                             'superficial': {'per_deg': 0.001, 'release_tor': 0.5}},
                    'sway_pair_release_per_deg_on_extflex': {'ext': {'abd': 0.00015,
                                                                     'add': 0.00013,
                                                                     'release_tor': 0.5},
                                                             'flex': {'abd': 0.00015,
                                                                      'add': 8e-05,
                                                                      'release_tor': 0.5}}},
           'little': {'ext_release_per_deg': {'deep': {'per_deg': 0.0015, 'release_tor': 0.5},
                                              'superficial': {'per_deg': 0.0015,
                                                              'release_tor': 0.5}},
                      'flex_release_per_deg': {'deep': {'per_deg': 0.001, 'release_tor': 0.5},
                                               'superficial': {'per_deg': 0.001,
                                                               'release_tor': 0.5}},
                      'sway_pair_release_per_deg_on_extflex': {'ext': {'abd': 0.0001,
                                                                       'add': 0.00015,
                                                                       'release_tor': 0.5},
                                                               'flex': {'abd': 5e-05,
                                                                        'add': 0.00015,
                                                                        'release_tor': 0.5}}},
           'thumb': {'ext_release_per_deg': 0.0015,
                     'flex_release_per_deg': {'short_ext': 0.002, 'long_ext': 0.0005},
                     'sway_pair_release_per_deg_on_extflex': {'ext': {'abd': 0.0,
                                                                      'add': 0.0,
                                                                      'release_tor': 0.5},
                                                              'flex': {'abd': 0.0,
                                                                       'add': 0.0,
                                                                       'release_tor': 0.5}}}}}
FINGER_ASSIST_CONFIG = {
    hand: {finger: {**params, **finger_assist_motor_layout(hand, finger)}
           for finger, params in fingers.items()}
    for hand, fingers in FINGER_ASSIST_CONFIG.items()
}


def _extract_axis_per_deg_from_cfg(axis_cfg, default_per_deg: float):
    if isinstance(axis_cfg, dict):
        return float(
            axis_cfg.get(
                "per_deg",
                axis_cfg.get(
                    "sec_per_deg",
                    axis_cfg.get("release_per_deg", default_per_deg),
                ),
            )
        )
    if axis_cfg is None:
        return float(default_per_deg)
    return float(axis_cfg)


def _normalize_abd_add_cfg(cfg_value, default_abd: float = 0.0, default_add: float | None = None):
    if default_add is None:
        default_add = default_abd
    if isinstance(cfg_value, dict):
        abd_raw = cfg_value.get("abd", cfg_value.get("out", default_abd))
        abd_v = _extract_axis_per_deg_from_cfg(abd_raw, default_abd)
        add_raw = cfg_value.get("add", cfg_value.get("in", abd_raw))
        add_v = _extract_axis_per_deg_from_cfg(add_raw, abd_v)
        return {"abd": abd_v, "add": add_v}
    if cfg_value is None:
        return {"abd": float(default_abd), "add": float(default_add)}
    scalar_v = float(cfg_value)
    return {"abd": scalar_v, "add": scalar_v}


def _normalize_sway_extflex_cfg(cfg_value):
    # New format:
    # {"ext": {"abd": x, "add": y}, "flex": {"abd": u, "add": v}}
    # Legacy format keeps one set for both ext/flex:
    # {"abd": x, "add": y} or scalar.
    if isinstance(cfg_value, dict) and any(
        key in cfg_value
        for key in ("ext", "flex", "extensor", "flexor", "on_ext", "on_flex")
    ):
        ext_raw = cfg_value.get(
            "ext",
            cfg_value.get("extensor", cfg_value.get("on_ext", None)),
        )
        ext_cfg = _normalize_abd_add_cfg(ext_raw, 0.0, 0.0)
        flex_raw = cfg_value.get(
            "flex",
            cfg_value.get("flexor", cfg_value.get("on_flex", None)),
        )
        flex_cfg = _normalize_abd_add_cfg(
            flex_raw,
            default_abd=float(ext_cfg["abd"]),
            default_add=float(ext_cfg["add"]),
        )
        return {"ext": ext_cfg, "flex": flex_cfg}

    shared_cfg = _normalize_abd_add_cfg(cfg_value, 0.0, 0.0)
    return {
        "ext": dict(shared_cfg),
        "flex": dict(shared_cfg),
    }


def _extract_release_tor_from_role_cfg(role_cfg, default_tor: float):
    if isinstance(role_cfg, dict):
        if "release_tor" in role_cfg:
            return float(role_cfg["release_tor"])
        if "tor" in role_cfg:
            return float(role_cfg["tor"])
        if "current" in role_cfg:
            return float(role_cfg["current"])
        return float(default_tor)
    if role_cfg is None:
        return float(default_tor)
    return float(role_cfg)


def _extract_axis_release_tor_from_cfg(axis_cfg, default_tor: float, allow_numeric_axis: bool = False):
    if isinstance(axis_cfg, dict):
        if "release_tor" in axis_cfg:
            return float(axis_cfg["release_tor"])
        if "tor" in axis_cfg:
            return float(axis_cfg["tor"])
        if "current" in axis_cfg:
            return float(axis_cfg["current"])
        return float(default_tor)
    if axis_cfg is None:
        return float(default_tor)
    if not allow_numeric_axis:
        return float(default_tor)
    return float(axis_cfg)


def _normalize_abd_add_release_tor_cfg(
    cfg_value,
    default_abd_tor: float = ASSIST_RELEASE_TOR,
    default_add_tor: float | None = None,
    allow_numeric_axis: bool = False,
):
    if default_add_tor is None:
        default_add_tor = default_abd_tor
    if isinstance(cfg_value, dict):
        shared_tor = _extract_release_tor_from_role_cfg(cfg_value, default_abd_tor)
        abd_raw = cfg_value.get(
            "abd_release_tor",
            cfg_value.get(
                "abd_tor",
                cfg_value.get(
                    "out_release_tor",
                    cfg_value.get("out_tor", cfg_value.get("abd", cfg_value.get("out", None))),
                ),
            ),
        )
        abd_tor = _extract_axis_release_tor_from_cfg(
            abd_raw,
            shared_tor,
            allow_numeric_axis=allow_numeric_axis,
        )
        add_raw = cfg_value.get(
            "add_release_tor",
            cfg_value.get(
                "add_tor",
                cfg_value.get(
                    "in_release_tor",
                    cfg_value.get("in_tor", cfg_value.get("add", cfg_value.get("in", None))),
                ),
            ),
        )
        add_tor = _extract_axis_release_tor_from_cfg(
            add_raw,
            abd_tor,
            allow_numeric_axis=allow_numeric_axis,
        )
        return {"abd": float(abd_tor), "add": float(add_tor)}
    if cfg_value is None:
        return {"abd": float(default_abd_tor), "add": float(default_add_tor)}
    scalar_tor = float(cfg_value)
    return {"abd": scalar_tor, "add": scalar_tor}


def _normalize_sway_extflex_release_tor_cfg(
    cfg_value,
    default_tor: float = ASSIST_RELEASE_TOR,
    allow_numeric_axis: bool = False,
):
    # New format:
    # {"ext": {"abd_release_tor": x, "add_release_tor": y}, "flex": {...}}
    # or {"ext": {"abd": {"release_tor": x}, "add": {"release_tor": y}}, "flex": {...}}
    # Legacy/shared format:
    # {"release_tor": x} or scalar x
    if isinstance(cfg_value, dict) and any(
        key in cfg_value
        for key in ("ext", "flex", "extensor", "flexor", "on_ext", "on_flex")
    ):
        top_default = float(
            cfg_value.get(
                "release_tor",
                cfg_value.get("tor", cfg_value.get("current", default_tor)),
            )
        )
        ext_raw = cfg_value.get(
            "ext",
            cfg_value.get("extensor", cfg_value.get("on_ext", None)),
        )
        ext_cfg = _normalize_abd_add_release_tor_cfg(
            ext_raw,
            default_abd_tor=top_default,
            default_add_tor=top_default,
            allow_numeric_axis=allow_numeric_axis,
        )
        flex_raw = cfg_value.get(
            "flex",
            cfg_value.get("flexor", cfg_value.get("on_flex", None)),
        )
        flex_cfg = _normalize_abd_add_release_tor_cfg(
            flex_raw,
            default_abd_tor=float(ext_cfg["abd"]),
            default_add_tor=float(ext_cfg["add"]),
            allow_numeric_axis=allow_numeric_axis,
        )
        return {"ext": ext_cfg, "flex": flex_cfg}

    shared_cfg = _normalize_abd_add_release_tor_cfg(
        cfg_value,
        default_abd_tor=default_tor,
        default_add_tor=default_tor,
        allow_numeric_axis=allow_numeric_axis,
    )
    return {"ext": dict(shared_cfg), "flex": dict(shared_cfg)}


def _normalize_extflex_release_tor_cfg(cfg_value, default_tor: float = ASSIST_RELEASE_TOR):
    # New format:
    # {"ext": {"release_tor": x, ...}, "flex": {"release_tor": y, ...}}
    # or {"ext": x, "flex": y}
    # Legacy/shared format:
    # {"release_tor": x} or scalar x
    if isinstance(cfg_value, dict) and any(
        key in cfg_value
        for key in ("ext", "flex", "extensor", "flexor", "on_ext", "on_flex")
    ):
        top_default = float(
            cfg_value.get(
                "release_tor",
                cfg_value.get("tor", cfg_value.get("current", default_tor)),
            )
        )
        ext_raw = cfg_value.get(
            "ext",
            cfg_value.get("extensor", cfg_value.get("on_ext", None)),
        )
        ext_tor = _extract_release_tor_from_role_cfg(ext_raw, top_default)
        flex_raw = cfg_value.get(
            "flex",
            cfg_value.get("flexor", cfg_value.get("on_flex", None)),
        )
        flex_tor = _extract_release_tor_from_role_cfg(flex_raw, ext_tor)
        return {"ext": float(ext_tor), "flex": float(flex_tor)}

    shared_tor = _extract_release_tor_from_role_cfg(cfg_value, default_tor)
    return {"ext": float(shared_tor), "flex": float(shared_tor)}


def _normalize_ext_flexor_split_cfg(cfg_value, default_per_deg: float = 0.0015):
    # New format for extensor release on fingers with deep/superficial flexors:
    # {"deep": x, "superficial": y}
    # Legacy scalar keeps both equal.
    if isinstance(cfg_value, dict):
        deep_v = float(
            cfg_value.get(
                "deep",
                cfg_value.get("fdp", cfg_value.get("deep_flexor", default_per_deg)),
            )
        )
        superficial_v = float(
            cfg_value.get(
                "superficial",
                cfg_value.get(
                    "shallow",
                    cfg_value.get(
                        "fds",
                        cfg_value.get("superficial_flexor", cfg_value.get("superficialFlexor", deep_v)),
                    ),
                ),
            )
        )
        return {"deep": deep_v, "superficial": superficial_v}
    scalar_v = float(default_per_deg if cfg_value is None else cfg_value)
    return {"deep": scalar_v, "superficial": scalar_v}


def _normalize_muscle_side_cfg(side_value, default_per_deg: float, default_tor: float):
    if isinstance(side_value, dict):
        per_deg = float(
            side_value.get(
                "per_deg",
                side_value.get(
                    "sec_per_deg",
                    side_value.get("release_per_deg", default_per_deg),
                ),
            )
        )
        release_tor = _extract_release_tor_from_role_cfg(side_value, default_tor)
        return {"per_deg": per_deg, "release_tor": float(release_tor)}
    if side_value is None:
        return {"per_deg": float(default_per_deg), "release_tor": float(default_tor)}
    return {"per_deg": float(side_value), "release_tor": float(default_tor)}


def _normalize_muscle_split_cfg(cfg_value, default_per_deg: float, default_tor: float):
    # Flexible format for non-thumb deep/superficial muscles:
    # 1) scalar: 0.0015
    # 2) split scalar: {"deep": 0.0014, "superficial": 0.0020}
    # 3) split full:
    #    {"deep": {"per_deg": 0.0014, "release_tor": 0.45},
    #     "superficial": {"per_deg": 0.0020, "release_tor": 0.55}}
    # 4) shared full: {"per_deg": 0.0015, "release_tor": 0.5}
    if isinstance(cfg_value, dict):
        has_split = any(
            key in cfg_value
            for key in (
                "deep",
                "superficial",
                "fdp",
                "fds",
                "deep_flexor",
                "superficial_flexor",
                "superficialFlexor",
                "shallow",
            )
        )
        shared_default = _normalize_muscle_side_cfg(cfg_value, default_per_deg, default_tor)
        if has_split:
            deep_raw = cfg_value.get(
                "deep",
                cfg_value.get("fdp", cfg_value.get("deep_flexor", None)),
            )
            superficial_raw = cfg_value.get(
                "superficial",
                cfg_value.get(
                    "shallow",
                    cfg_value.get(
                        "fds",
                        cfg_value.get("superficial_flexor", cfg_value.get("superficialFlexor", None)),
                    ),
                ),
            )
            deep_cfg = _normalize_muscle_side_cfg(
                deep_raw,
                float(shared_default["per_deg"]),
                float(shared_default["release_tor"]),
            )
            superficial_cfg = _normalize_muscle_side_cfg(
                superficial_raw,
                float(deep_cfg["per_deg"]),
                float(deep_cfg["release_tor"]),
            )
            return {"deep": deep_cfg, "superficial": superficial_cfg}
        return {"deep": dict(shared_default), "superficial": dict(shared_default)}

    shared_cfg = _normalize_muscle_side_cfg(cfg_value, default_per_deg, default_tor)
    return {"deep": dict(shared_cfg), "superficial": dict(shared_cfg)}

def _build_assist_derived_maps(finger_cfg):
    extensor_assist_map = {"left": {}, "right": {}}
    assist_duration_category = {
        "left": {"extensor": set(), "flexor": set(), "sway": set()},
        "right": {"extensor": set(), "flexor": set(), "sway": set()},
    }
    motor_to_finger = {"left": {}, "right": {}}
    finger_sway_pair = {"left": {}, "right": {}}
    thumb_extensor_ids = {"left": {}, "right": {}}
    thumb_sway_pair_for_cross = {"left": [], "right": []}
    thumb_opposition_motor = {}
    extensor_split_flexor_targets = {"left": {}, "right": {}}
    flexor_role_by_motor = {"left": {}, "right": {}}

    ext_per_deg_by_finger = {"left": {}, "right": {}}
    ext_split_per_deg_by_finger = {"left": {}, "right": {}}
    ext_split_release_tor_by_finger = {"left": {}, "right": {}}
    flex_per_deg_by_finger = {"left": {}, "right": {}}
    flex_split_per_deg_by_finger = {"left": {}, "right": {}}
    flex_split_release_tor_by_finger = {"left": {}, "right": {}}
    release_tor_on_extflex_by_finger = {"left": {}, "right": {}}
    sway_pair_release_tor_on_extflex_by_finger = {"left": {}, "right": {}}
    sway_pair_release_per_deg_on_extflex_by_finger = {"left": {}, "right": {}}
    thumb_short_per_deg = {}
    thumb_long_per_deg = {}

    for hand, hand_cfg in finger_cfg.items():
        for finger, cfg in hand_cfg.items():
            ext_raw = cfg.get("extensors", [])
            if isinstance(ext_raw, dict):
                short_id = int(ext_raw["short"])
                long_id = int(ext_raw["long"])
                ext_ids = [short_id, long_id]
                thumb_extensor_ids[hand] = {"short": short_id, "long": long_id}
            else:
                ext_ids = [int(mid) for mid in ext_raw]

            flex_ids = [int(mid) for mid in cfg.get("flexors", [])]
            sway_pair = [int(mid) for mid in cfg.get("sway_pair", [])]

            for ext_id in ext_ids:
                extensor_assist_map[hand][ext_id] = {"flexors": list(flex_ids)}
            if len(sway_pair) >= 2:
                # out -> in
                extensor_assist_map[hand][sway_pair[0]] = {"flexors": [sway_pair[1]]}
                assist_duration_category[hand]["sway"].update(sway_pair[:2])

            assist_duration_category[hand]["extensor"].update(ext_ids)
            assist_duration_category[hand]["flexor"].update(flex_ids)

            for mid in ext_ids + flex_ids:
                motor_to_finger[hand][mid] = finger
            if len(sway_pair) >= 2:
                for mid in sway_pair[:2]:
                    motor_to_finger[hand][int(mid)] = finger

            if finger == "thumb":
                if len(sway_pair) >= 2:
                    thumb_sway_pair_for_cross[hand] = [int(sway_pair[0]), int(sway_pair[1])]
                opp_id = cfg.get("opposition")
                if opp_id is not None:
                    thumb_opposition_motor[hand] = int(opp_id)
                    motor_to_finger[hand][int(opp_id)] = finger

            if finger != "thumb" and len(sway_pair) >= 2:
                finger_sway_pair[hand][finger] = list(sway_pair[:2])

            # Value semantics: seconds per degree.
            # Supports:
            # 1) new split format: {"ext": {"abd": x, "add": y}, "flex": {...}}
            # 2) legacy shared format: {"abd": x, "add": y} or scalar
            sway_pair_release_cfg = cfg.get(
                "sway_pair_release_per_deg_on_extflex",
                cfg.get(
                    "sway_pair_release_sec_on_extflex",
                    {"abd": 0.0, "add": 0.0},
                ),
            )
            sway_pair_release_tor_cfg_raw = cfg.get("sway_pair_release_tor_on_extflex")
            if sway_pair_release_tor_cfg_raw is not None:
                sway_pair_release_tor_cfg = _normalize_sway_extflex_release_tor_cfg(
                    sway_pair_release_tor_cfg_raw,
                    default_tor=ASSIST_RELEASE_TOR,
                    allow_numeric_axis=True,
                )
            else:
                sway_pair_release_tor_cfg = _normalize_sway_extflex_release_tor_cfg(
                    cfg.get("release_tor_on_extflex", sway_pair_release_cfg),
                    default_tor=ASSIST_RELEASE_TOR,
                    allow_numeric_axis=False,
                )

            release_tor_role_cfg_raw = cfg.get("release_tor_on_extflex")
            if release_tor_role_cfg_raw is not None:
                release_tor_role_cfg = _normalize_extflex_release_tor_cfg(
                    release_tor_role_cfg_raw,
                    default_tor=ASSIST_RELEASE_TOR,
                )
            else:
                ext_tor_cfg = sway_pair_release_tor_cfg.get(
                    "ext",
                    {"abd": ASSIST_RELEASE_TOR, "add": ASSIST_RELEASE_TOR},
                )
                flex_tor_cfg = sway_pair_release_tor_cfg.get("flex", ext_tor_cfg)
                release_tor_role_cfg = {
                    "ext": max(
                        float(ext_tor_cfg.get("abd", ASSIST_RELEASE_TOR)),
                        float(ext_tor_cfg.get("add", ASSIST_RELEASE_TOR)),
                    ),
                    "flex": max(
                        float(flex_tor_cfg.get("abd", ASSIST_RELEASE_TOR)),
                        float(flex_tor_cfg.get("add", ASSIST_RELEASE_TOR)),
                    ),
                }
            ext_release_cfg = cfg.get("ext_release_per_deg", 0.0015)
            ext_split_cfg = _normalize_muscle_split_cfg(
                ext_release_cfg,
                default_per_deg=0.0015,
                default_tor=float(release_tor_role_cfg.get("ext", ASSIST_RELEASE_TOR)),
            )
            ext_per_deg_by_finger[hand][finger] = max(
                float(ext_split_cfg["deep"]["per_deg"]),
                float(ext_split_cfg["superficial"]["per_deg"]),
            )
            ext_split_per_deg_by_finger[hand][finger] = {
                "deep": float(ext_split_cfg["deep"]["per_deg"]),
                "superficial": float(ext_split_cfg["superficial"]["per_deg"]),
            }
            ext_split_release_tor_by_finger[hand][finger] = {
                "deep": float(ext_split_cfg["deep"]["release_tor"]),
                "superficial": float(ext_split_cfg["superficial"]["release_tor"]),
            }
            # Role mapping for fingers that have both deep/superficial flexors.
            # Convention: flexors[0]=deep, flexors[1]=superficial.
            if len(flex_ids) >= 2:
                for ext_id in ext_ids:
                    extensor_split_flexor_targets[hand][int(ext_id)] = {
                        "deep": int(flex_ids[0]),
                        "superficial": int(flex_ids[1]),
                    }
                flexor_role_by_motor[hand][int(flex_ids[0])] = "deep"
                flexor_role_by_motor[hand][int(flex_ids[1])] = "superficial"
            elif len(flex_ids) == 1:
                flexor_role_by_motor[hand][int(flex_ids[0])] = "deep"

            sway_pair_release_per_deg_on_extflex_by_finger[hand][finger] = _normalize_sway_extflex_cfg(
                sway_pair_release_cfg
            )
            release_tor_on_extflex_by_finger[hand][finger] = dict(release_tor_role_cfg)
            sway_pair_release_tor_on_extflex_by_finger[hand][finger] = _normalize_sway_extflex_release_tor_cfg(
                sway_pair_release_tor_cfg,
                default_tor=ASSIST_RELEASE_TOR,
                allow_numeric_axis=True,
            )

            flex_release_cfg = cfg.get("flex_release_per_deg")
            if finger == "thumb":
                short_v = float(flex_release_cfg["short_ext"])
                long_v = float(flex_release_cfg["long_ext"])
                thumb_short_per_deg[hand] = short_v
                thumb_long_per_deg[hand] = long_v
            else:
                flex_split_cfg = _normalize_muscle_split_cfg(
                    flex_release_cfg,
                    default_per_deg=0.001,
                    default_tor=float(release_tor_role_cfg.get("flex", ASSIST_RELEASE_TOR)),
                )
                flex_per_deg_by_finger[hand][finger] = max(
                    float(flex_split_cfg["deep"]["per_deg"]),
                    float(flex_split_cfg["superficial"]["per_deg"]),
                )
                flex_split_per_deg_by_finger[hand][finger] = {
                    "deep": float(flex_split_cfg["deep"]["per_deg"]),
                    "superficial": float(flex_split_cfg["superficial"]["per_deg"]),
                }
                flex_split_release_tor_by_finger[hand][finger] = {
                    "deep": float(flex_split_cfg["deep"]["release_tor"]),
                    "superficial": float(flex_split_cfg["superficial"]["release_tor"]),
                }

    for hand in ("left", "right"):
        thumb_short_per_deg.setdefault(hand, 0.001)
        thumb_long_per_deg.setdefault(hand, 0.001)
        thumb_opposition_motor.setdefault(hand, None)

    return (
        extensor_assist_map,
        assist_duration_category,
        motor_to_finger,
        finger_sway_pair,
        thumb_extensor_ids,
        thumb_sway_pair_for_cross,
        thumb_opposition_motor,
        ext_per_deg_by_finger,
        ext_split_per_deg_by_finger,
        ext_split_release_tor_by_finger,
        extensor_split_flexor_targets,
        flexor_role_by_motor,
        flex_per_deg_by_finger,
        flex_split_per_deg_by_finger,
        flex_split_release_tor_by_finger,
        release_tor_on_extflex_by_finger,
        sway_pair_release_tor_on_extflex_by_finger,
        sway_pair_release_per_deg_on_extflex_by_finger,
        thumb_short_per_deg,
        thumb_long_per_deg,
    )


# Assist duration categories (by active motor id):
# extensor: |delta_pos| * ASSIST_RELEASE_SEC_EXT_PER_DEG_BY_FINGER[finger]
# flexor:   non-thumb => |delta_pos| * ASSIST_RELEASE_SEC_FLEX_PER_DEG_BY_FINGER[finger]
#           thumb => split to short/long extensor with dedicated params
# sway(abd/add): fixed ASSIST_RELEASE_SEC_SWAY_FIXED
(
    EXTENSOR_ASSIST_MAP,
    ASSIST_DURATION_CATEGORY,
    MOTOR_TO_FINGER,
    FINGER_SWAY_PAIR,
    THUMB_EXTENSOR_IDS,
    THUMB_SWAY_PAIR_FOR_OPPOSITION_CROSS,
    THUMB_OPPOSITION_MOTOR_ID,
    ASSIST_RELEASE_SEC_EXT_PER_DEG_BY_FINGER,
    ASSIST_RELEASE_SEC_EXT_SPLIT_PER_DEG_BY_FINGER,
    ASSIST_RELEASE_TOR_EXT_SPLIT_BY_FINGER,
    EXTENSOR_SPLIT_FLEXOR_TARGETS,
    FLEXOR_ROLE_BY_MOTOR,
    ASSIST_RELEASE_SEC_FLEX_PER_DEG_BY_FINGER,
    ASSIST_RELEASE_SEC_FLEX_SPLIT_PER_DEG_BY_FINGER,
    ASSIST_RELEASE_TOR_FLEX_SPLIT_BY_FINGER,
    ASSIST_RELEASE_TOR_ON_EXTFLEX_BY_FINGER,
    ASSIST_RELEASE_TOR_SWAY_PAIR_ON_EXTFLEX_BY_FINGER,
    ASSIST_RELEASE_SEC_SWAY_PAIR_ON_EXTFLEX_PER_DEG_BY_FINGER,
    ASSIST_RELEASE_SEC_FLEX_THUMB_SHORT_EXT_PER_DEG,
    ASSIST_RELEASE_SEC_FLEX_THUMB_LONG_EXT_PER_DEG,
) = _build_assist_derived_maps(FINGER_ASSIST_CONFIG)


@dataclass
class MotorFeedback:
    pos: float | None = None
    vel: float | None = None
    tor: float | None = None
    kp: float | None = None
    kd: float | None = None
    error: int | None = None
    # Controller diagnostics for this feedback sample, not driver fields.
    ramp_phase: str | None = None
    planned_vel_deg_s: float | None = None
    effective_ki: float | None = None
    fast_release: bool = False
    release_clamped: bool = False
    updated_integral_a: float | None = None


@dataclass
class MotorSnapshot:
    created_ts: float
    source: str
    feedback_rows: list[MotorFeedback]


def _to_float_or_none(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def _format_wall_time(ts: float | None) -> str:
    ts_v = _to_float_or_none(ts)
    if ts_v is None or ts_v <= 0.0:
        return "unknown"
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(ts_v)))
    except Exception:
        return "unknown"


def _serialize_feedback_row(fb: MotorFeedback):
    return {
        "pos": _to_float_or_none(fb.pos),
        "vel": _to_float_or_none(fb.vel),
        "tor": _to_float_or_none(fb.tor),
        "kp": _to_float_or_none(fb.kp),
        "kd": _to_float_or_none(fb.kd),
    }


def _deserialize_feedback_row(data):
    if not isinstance(data, dict):
        return MotorFeedback()
    return MotorFeedback(
        pos=_to_float_or_none(data.get("pos")),
        vel=_to_float_or_none(data.get("vel")),
        tor=_to_float_or_none(data.get("tor")),
        kp=_to_float_or_none(data.get("kp")),
        kd=_to_float_or_none(data.get("kd")),
    )


def _serialize_snapshot(snapshot: MotorSnapshot):
    return {
        "created_ts": float(_to_float_or_none(snapshot.created_ts) or time.time()),
        "source": str(snapshot.source),
        "feedback_rows": [_serialize_feedback_row(fb) for fb in snapshot.feedback_rows],
    }


def _deserialize_snapshot(data):
    if not isinstance(data, dict):
        return None
    created_ts = _to_float_or_none(data.get("created_ts"))
    if created_ts is None:
        created_ts = time.time()
    source = str(data.get("source", "unknown"))
    rows_raw = data.get("feedback_rows", [])
    if not isinstance(rows_raw, list):
        rows_raw = []
    rows = [_deserialize_feedback_row(row) for row in rows_raw]
    return MotorSnapshot(
        created_ts=float(created_ts),
        source=source,
        feedback_rows=rows,
    )


def _is_manual_snapshot_source(source: str) -> bool:
    return str(source).strip().lower().startswith("manual_h")


def _load_snapshot_history(snapshot_path: Path):
    if not snapshot_path.exists():
        return []
    try:
        raw = snapshot_path.read_text(encoding="utf-8")
    except Exception as exc:
        print(f"警告: 快照文件读取失败 {snapshot_path}: {exc}")
        return []
    if not raw.strip():
        return []
    try:
        payload = json.loads(raw)
    except Exception as exc:
        print(f"警告: 快照文件JSON解析失败 {snapshot_path}: {exc}")
        return []

    if isinstance(payload, dict):
        snapshots_raw = payload.get("snapshots", [])
    elif isinstance(payload, list):
        snapshots_raw = payload
    else:
        print(f"警告: 快照文件格式不支持 {snapshot_path}，将忽略旧内容。")
        return []
    if not isinstance(snapshots_raw, list):
        print(f"警告: 快照文件中的 snapshots 字段不是列表 {snapshot_path}。")
        return []

    history = []
    for item in snapshots_raw:
        snapshot = _deserialize_snapshot(item)
        if snapshot is not None:
            history.append(snapshot)
    manual_history = [snapshot for snapshot in history if _is_manual_snapshot_source(snapshot.source)]
    ignored_count = len(history) - len(manual_history)
    if ignored_count > 0:
        print(f"提示: 已忽略 {ignored_count} 条非手动快照记录，仅保留按 h 记录的快照。")
    return manual_history


def _save_snapshot_history(snapshot_path: Path, snapshot_history: list[MotorSnapshot]):
    payload = {
        "schema": SNAPSHOT_FILE_SCHEMA,
        "motor_mapping_version": MAPPING_VERSION,
        "snapshots": [_serialize_snapshot(snapshot) for snapshot in snapshot_history],
    }
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _build_tor_safety_pairs(hand: str):
    hand_map = EXTENSOR_ASSIST_MAP.get(hand, {})
    pairs = []
    seen = set()
    for source_id, info in hand_map.items():
        sid = int(source_id)
        for target_id in info.get("flexors", []):
            tid = int(target_id)
            if not (1 <= sid <= MOTOR_COUNT and 1 <= tid <= MOTOR_COUNT):
                continue
            key = (min(sid, tid), max(sid, tid))
            if key in seen:
                continue
            seen.add(key)
            pairs.append((sid, tid))
    return pairs


def _validate_tor_pair_safety(hand: str, tor_values: list[float], threshold_a: float = TOR_PAIR_MAX_DIFF_A):
    violations = []
    for a_id, b_id in _build_tor_safety_pairs(hand):
        a_tor = float(tor_values[a_id - 1])
        b_tor = float(tor_values[b_id - 1])
        diff = abs(a_tor - b_tor)
        if diff > float(threshold_a):
            violations.append(
                {
                    "a_id": int(a_id),
                    "b_id": int(b_id),
                    "a_tor": float(a_tor),
                    "b_tor": float(b_tor),
                    "diff": float(diff),
                }
            )
    return violations


def _print_tor_safety_violations(hand: str, violations: list[dict], threshold_a: float = TOR_PAIR_MAX_DIFF_A):
    print(
        f"安全保护触发: hand={hand}, 发现对侧肌肉默认 tor 差值超过 {float(threshold_a):.3f}A，"
        "禁止执行任何动作并将全部电流置0。"
    )
    for item in violations:
        print(
            "  "
            f"m{int(item['a_id']):02d}(tor={float(item['a_tor']):.3f}) <-> "
            f"m{int(item['b_id']):02d}(tor={float(item['b_tor']):.3f}), "
            f"diff={float(item['diff']):.3f}A"
        )


def _topics_for_hand(hand: str):
    if hand == "left":
        return "/yhand_left_cmd", "/yhand_left_feedback"
    return "/yhand_right_cmd", "/yhand_right_feedback"


def _ensure_defaults_shape(defaults_map, hand: str):
    if hand not in defaults_map:
        raise RuntimeError(f"hand={hand} not found in defaults file")
    hand_map = defaults_map[hand]
    for key, fallback in (("vel", 0.0), ("kp", 500.0), ("kd", 10.0), ("tor", -0.01)):
        arr = list(hand_map.get(key, []))
        if len(arr) < MOTOR_COUNT:
            arr += [fallback] * (MOTOR_COUNT - len(arr))
        elif len(arr) > MOTOR_COUNT:
            arr = arr[:MOTOR_COUNT]
        hand_map[key] = [fallback if _to_float_or_none(v) is None else float(v) for v in arr]

    tor_active = list(hand_map.get("tor_active", hand_map["tor"]))
    if len(tor_active) < MOTOR_COUNT:
        for i in range(len(tor_active), MOTOR_COUNT):
            tor_active.append(hand_map["tor"][i])
    elif len(tor_active) > MOTOR_COUNT:
        tor_active = tor_active[:MOTOR_COUNT]
    hand_map["tor_active"] = [
        hand_map["tor"][i] if _to_float_or_none(v) is None else float(v)
        for i, v in enumerate(tor_active)
    ]
    hand_map["ki"] = [POSITION_INTEGRAL_GAIN] * MOTOR_COUNT


def _load_defaults_from_py(defaults_path: Path):
    spec = importlib.util.spec_from_file_location("muscle_adjustment_defaults_dynamic", str(defaults_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load defaults file: {defaults_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    defaults = getattr(mod, "DEFAULTS", None)
    if not isinstance(defaults, dict):
        raise RuntimeError(f"DEFAULTS not found in {defaults_path}")
    defaults = copy.deepcopy(defaults)
    _ensure_defaults_shape(defaults, "left")
    _ensure_defaults_shape(defaults, "right")
    return defaults


def _load_defaults_from_json(defaults_path: Path, *, single_motor=False):
    config = json.loads(defaults_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("motor_mapping_version") != MAPPING_VERSION:
        raise ValueError(f"{defaults_path}: expected motor_mapping_version={MAPPING_VERSION}")
    tor_active_mode = config.get("tor_active_mode", "feedforward_current")
    if tor_active_mode not in ("feedforward_current", "integral_gain"):
        raise ValueError(f"{defaults_path}: unknown tor_active_mode={tor_active_mode!r}")

    fields = ("kp", "kd", "vel", "tor", "tor_active")
    defaults = {}
    for hand, fingers in HAND_MOTOR_MAP.items():
        motor_groups = {**fingers, "wrist": WRIST_MOTOR_MAP[hand]}
        groups = config.get(hand)
        if not isinstance(groups, dict) or groups.keys() != motor_groups.keys():
            raise ValueError(f"{defaults_path}: {hand} must contain {', '.join(motor_groups)}")

        profile = {field: [0.0] * MOTOR_COUNT for field in fields}
        profile["ki"] = [POSITION_INTEGRAL_GAIN] * MOTOR_COUNT
        for group, motors in motor_groups.items():
            entries = groups[group]
            if not isinstance(entries, dict) or entries.keys() != motors.keys():
                raise ValueError(f"{defaults_path}: {hand}.{group} must contain {', '.join(motors)}")

            for role, motor_id in motors.items():
                entry = entries[role]
                location = f"{defaults_path}: {hand}.{group}.{role}"
                configured_id = entry.get("motor_id") if isinstance(entry, dict) else None
                if type(configured_id) is not int or configured_id != motor_id:
                    raise ValueError(f"{location}: expected motor_id={motor_id}, got {configured_id!r}")
                idx = motor_id - 1
                for field in fields:
                    value = entry.get(field)
                    if type(value) not in (float, int) or not math.isfinite(value):
                        raise ValueError(f"{location}.{field}: expected a finite number, got {value!r}")
                    profile[field][idx] = float(value)
                if tor_active_mode == "integral_gain":
                    gain = profile["tor_active"][idx]
                    if gain < 0.0:
                        raise ValueError(f"{location}.tor_active: integral gain must be nonnegative, got {gain}")
                    profile["ki"][idx] = gain
                    # Snapshot replay reads the normalized feedforward field.
                    profile["tor_active"][idx] = 0.0
        if single_motor and "single_motor_pd" in config:
            pd = config["single_motor_pd"]
            for field in ("kp", "kd"):
                value = pd.get(field) if isinstance(pd, dict) else None
                if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{defaults_path}: invalid single_motor_pd.{field}")
                profile["replay_" + field] = profile[field]
                profile[field] = [float(value)] * MOTOR_COUNT
        defaults[hand] = profile
    return defaults


class PositionRamp:
    """Rest-to-rest trapezoid, triangular for short moves. Advance only on fresh feedback."""

    def __init__(self, start, target, *, speed_deg_s=SINGLE_MOTOR_SPEED_DEG_S,
                 accel_deg_s2=SINGLE_MOTOR_ACCEL_DEG_S2, motion_ki=None, release_ki=None,
                 velocity_ff_scale=SINGLE_MOTOR_VELOCITY_FF_SCALE, phase_ki=None, direct_position=False):
        if not math.isfinite(speed_deg_s) or speed_deg_s <= 0:
            raise ValueError("轨迹速度上限必须为正有限值")
        if not math.isfinite(accel_deg_s2) or accel_deg_s2 <= 0:
            raise ValueError("轨迹加速度必须为正有限值")
        if motion_ki is not None and (not math.isfinite(motion_ki) or motion_ki < 0):
            raise ValueError("运动 Ki 必须为非负有限值")
        if release_ki is not None:
            if motion_ki is not None or not math.isfinite(release_ki) or release_ki <= 0:
                raise ValueError("方案 C 释放 Ki 必须为正有限值，且不能与方案 B 同时使用")
        if not 0.0 <= velocity_ff_scale <= 1.0:
            raise ValueError("速度前馈比例必须在 0 到 1 之间")
        if phase_ki is not None:
            if (motion_ki is not None or set(phase_ki) != {"accel", "cruise", "decel"}
                    or any(not math.isfinite(v) or v < 0 for v in phase_ki.values())):
                raise ValueError("分阶段 Ki 需要三个非负有限值，且不能与方案 B 同用")
        self.phase_ki = phase_ki
        self.direct_position = direct_position
        self.first_command_ts = None
        self.velocity_ff_scale = velocity_ff_scale
        self.release_ki = release_ki
        self.motion_ki = motion_ki
        self.accel = accel_deg_s2
        self.start = start
        self.target = target
        self.direction = math.copysign(1.0, target - start)
        distance = abs(target - start)
        self.speed = min(speed_deg_s, math.sqrt(distance * self.accel))
        self.rise = self.speed / self.accel
        self.duration = self.rise + distance / self.speed if distance else 0.0
        self.elapsed = 0.0
        self.planned_vel_deg_s = 0.0
        self.last_tick = None
        self.last_sample = None
        self.final_ts = None

    def position(self, t):
        if t >= self.duration:
            return self.target
        if t < self.rise:
            return self.start + self.direction * 0.5 * self.accel * t ** 2
        if t < self.duration - self.rise:
            return self.start + self.direction * self.speed * (t - self.rise / 2)
        return self.target - self.direction * 0.5 * self.accel * (self.duration - t) ** 2

    def velocity(self, t):
        """Signed derivative of position(t), in degrees per second."""
        if t <= 0.0 or t >= self.duration:
            return 0.0
        return self.direction * min(self.accel * t, self.speed, self.accel * (self.duration - t))

    def phase(self):
        if self.final_ts is not None or self.elapsed >= self.duration:
            return "confirm"
        if self.elapsed < self.rise:
            return "accel"
        if self.elapsed < self.duration - self.rise:
            return "cruise"
        return "decel"

    def scheduled_ki(self, final_ki):
        """Restore Ki only on the braking leg, including for triangular profiles."""
        if self.phase() == "confirm":
            return final_ki
        remaining = min(1.0, (self.duration - self.elapsed) / self.rise)
        return self.motion_ki + (final_ki - self.motion_ki) * (1.0 - remaining)

    def advance(self, now, sample_ts, *, max_step_sec=CONTROL_PERIOD_SEC):
        previous_elapsed = self.elapsed
        if self.last_tick is not None and sample_ts != self.last_sample:
            # Do not catch up in a single jump after a delayed callback.
            self.elapsed += min(max_step_sec, max(0.0, now - self.last_tick))
        self.last_tick = now
        self.last_sample = sample_ts
        command = self.position(self.elapsed)
        if command == self.target and self.final_ts is None:
            self.final_ts = now
        # Use the same unscaled reference for the MIT command and tuning log.
        advancing = self.elapsed > previous_elapsed and self.final_ts is None
        self.planned_vel_deg_s = self.velocity(self.elapsed) if advancing else 0.0
        # The direct test keeps the same timed velocity reference, but steps position immediately.
        if self.first_command_ts is None:
            self.first_command_ts = now
        return self.target if self.direct_position else command


ZERO_GROUPS_BY_HAND = {
    hand: {
        motors["extensor"]: frozenset(motors[role] for role in ("flex_deep", "flex_shallow", "flexor")
                                      if role in motors)
        for finger, motors in fingers.items() if finger != "thumb"
    }
    for hand, fingers in HAND_MOTOR_MAP.items()
}
RIGHT_ZERO_GROUPS = ZERO_GROUPS_BY_HAND["right"]
RIGHT_ZERO_FLEXORS = frozenset().union(*RIGHT_ZERO_GROUPS.values())


def crossed_zero(previous, current, dt):
    """A sign change can trigger release, never a successful arrival."""
    if not 0 < dt <= INTEGRAL_MAX_INTERVAL_SEC:
        return False
    before, before_fault = previous
    after, after_fault = current
    return (before_fault == after_fault == 0 and before is not None and after is not None
            and math.isfinite(before) and math.isfinite(after)
            and (before < 0 < after or after < 0 < before))


class ProfiledZero(ZeroFeedback):
    """PD, R1 and R2 share arrival criteria. Only R1 and R2 integrate."""

    def __init__(self, mode, feedback, tolerance_deg=ZERO_TOLERANCE_DEG, *, ramp_limits=None, hand="right",
                 confirm_motor_ids=None, control_only_confirmed=False):
        super().__init__(tolerance_deg, motor_ids=confirm_motor_ids)
        # Collection normally confirms a subset while moving the whole hand.
        self.control_ids = frozenset(self.motor_ids) if control_only_confirmed else None
        if mode not in ("PD", "R1", "R2") or len(feedback) != MOTOR_COUNT or any(
                f.error != 0 or f.pos is None or not math.isfinite(f.pos) for f in feedback):
            raise RuntimeError("回零方案或起始反馈无效")
        self.mode = mode
        self.zero_groups = ZERO_GROUPS_BY_HAND[hand]
        self.release_on_arrival = False
        self.pd_on_arrival = set()
        self.pd_holding = set()
        self.resumed_at_zero = set()
        self.extensor_windows = {}
        if mode == "R2":
            ramp_limits = (SINGLE_MOTOR_SPEED_DEG_S, SINGLE_MOTOR_ACCEL_DEG_S2)
        self.starts = tuple(f.pos if ramp_limits and (self.control_ids is None or mid in self.control_ids)
                            else 0. for mid, f in enumerate(feedback, 1))
        self.distance = max(map(abs, self.starts))
        self.ramp = (PositionRamp(self.distance, 0., speed_deg_s=ramp_limits[0],
                                  accel_deg_s2=ramp_limits[1]) if self.distance else None)
        self.window = deque(maxlen=ZERO_STABLE_FRAMES)
        self.delay_deep_flexion = False
        self.deep_resume_ts = None

    def advance(self, matrix, now, sample_ts):
        if self.delay_deep_flexion and not getattr(self, "stop_reason", ""):
            if self.deep_resume_ts is None:
                self.deep_resume_ts = now + 1.0
            self.delay_deep_flexion = now < self.deep_resume_ts
            for mid in PAIR_IDS:
                pos, fault = self.motors[mid - 1]
                row = matrix[mid - 1]
                # Allow payout from negative positions, but do not pull back during the delay.
                if self.delay_deep_flexion and (fault != 0 or pos is None or not math.isfinite(pos) or pos >= 0.):
                    row[:] = [0.] * 5
                elif not row[3]:
                    row[:] = [0., 0., 0., ZERO_KP, ZERO_KD]
        if self.ramp is None or getattr(self, "stop_reason", ""):
            return
        remaining = self.ramp.advance(now, sample_ts)
        for mid, (cmd, start) in enumerate(zip(matrix, self.starts, strict=True), 1):
            if self.control_ids is not None and mid not in self.control_ids:
                continue
            if mid in self.pd_holding or mid in self.resumed_at_zero:
                continue
            cmd[0] = start * (remaining / self.distance)
            cmd[1] = self.ramp.planned_vel_deg_s * (start / self.distance)

    def integrate(self, matrix, dt, prior_samples=()):
        for ext, window in tuple(self.extensor_windows.items()):
            pos, fault = self.motors[ext - 1]
            if not 0 < dt <= INTEGRAL_MAX_INTERVAL_SEC or not self.at_zero(pos, fault):
                window.clear()
                continue
            window.append(pos)
            if len(window) < ZERO_STABLE_FRAMES or max(window) - min(window) > ZERO_STABLE_SPAN_DEG:
                continue
            # Resume only this finger once, with no stored integral from before release.
            flexors = self.zero_groups[ext]
            if self.release_on_arrival:
                for mid in self.pd_holding.intersection(flexors):
                    # Do not send a released flexor back to an unfinished shared ramp.
                    self.resumed_at_zero.add(mid)
                    matrix[mid - 1] = [0., 0., 0., ZERO_KP, ZERO_KD]
            self.pd_on_arrival.difference_update(flexors)
            self.pd_holding.difference_update(flexors)
            del self.extensor_windows[ext]
            # A different finger resuming control must not reset this finger's stability window.
            if ext in self.motor_ids or not flexors.isdisjoint(self.motor_ids):
                self.consecutive = 0
        if self.delay_deep_flexion or not 0 < dt <= INTEGRAL_MAX_INTERVAL_SEC or (self.ramp and self.ramp.final_ts is None):
            self.consecutive = 0
        if not self.consecutive:
            self.window.clear()
        else:
            self.window.append(tuple(self.motors[mid - 1][0] for mid in self.motor_ids))
            if len(self.window) == ZERO_STABLE_FRAMES:
                if any(max(axis) - min(axis) > ZERO_STABLE_SPAN_DEG for axis in zip(*self.window)):
                    self.consecutive = ZERO_STABLE_FRAMES - 1
        if self.mode == "PD":
            # Pure PD applies during the approach and throughout the zero hold.
            for mid, cmd in enumerate(matrix, 1):
                if self.control_ids is None or mid in self.control_ids:
                    cmd[2] = 0.
            return
        limit = SINGLE_MOTOR_INTEGRAL_ERROR_LIMIT_DEG
        for mid, (cmd, (pos, fault)) in enumerate(zip(matrix, self.motors, strict=True), 1):
            if self.control_ids is not None and mid not in self.control_ids:
                continue
            if mid in self.pd_on_arrival and mid not in self.pd_holding:
                if self.at_zero(pos, fault) or (
                        self.release_on_arrival and len(prior_samples) == MOTOR_COUNT
                        and crossed_zero(prior_samples[mid - 1], (pos, fault), dt)):
                    self.pd_holding.add(mid)
            if mid in self.pd_holding:
                cmd[2] = 0.
                if self.release_on_arrival:
                    cmd[:] = [0.] * 5
                continue
            if fault != 0 or pos is None or not math.isfinite(pos):
                cmd[2] = 0.
                continue
            if not cmd[3] or not 0 < dt <= INTEGRAL_MAX_INTERVAL_SEC:
                continue
            error = max(-limit, min(limit, cmd[0] - pos))
            release = error * cmd[2] < 0
            delta = (ZERO_RELEASE_KI if release else ZERO_KI) * error * dt
            if release and abs(delta) >= abs(cmd[2]):
                delta = -cmd[2]
            cmd[2] = max(-ZERO_INTEGRAL_LIMIT, min(ZERO_INTEGRAL_LIMIT, cmd[2] + delta))


def hand_zero_options(hand, current_limit):
    """Full-hand defaults for interaction, collection, pretightening and flexor cycles."""
    return dict(zero_profile=HAND_ZERO_PROFILE,
                zero_tolerance_deg=INTERACTIVE_ZERO_TOLERANCE_DEG[hand],
                zero_extensor_kd=INTERACTIVE_ZERO_EXTENSOR_KD[hand],
                flexor_pd_hold=True, flexor_pd_resume=True, flexor_release_resume=True,
                four_finger_zero_limit=current_limit)


def zero_current_limit(path):
    limit = json.loads(path.read_text(encoding="utf-8")).get("max_current_limit_a")
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("回零保护需要配置正有限值 max_current_limit_a")
    return limit


SHALLOW_EXTENSOR_PAIRS = {m["flex_shallow"]: m["extensor"]
                           for m in HAND_MOTOR_MAP["right"].values() if "flex_shallow" in m}


class MotorStall(RuntimeError):
    """A confirmed high-current stall, distinct from invalid feedback."""


def check_flexor_stop(node):
    reason = node.flexor_stop_reason
    if isinstance(reason, MotorStall):
        raise reason
    if reason:
        raise RuntimeError(f"{reason}，已释放全部输出")


class FourFingerZero(ProfiledZero):
    """Run PD or R1, stopping all output on extensor faults or stalls."""

    stall_sec = 2.
    stall_span_deg = .2

    def __init__(self, feedback, tolerance_deg, current_limit, *, mode="R1", ramp_limits=None, hand="right",
                 confirm_motor_ids=None):
        super().__init__(mode, feedback, tolerance_deg, ramp_limits=ramp_limits, hand=hand,
                         confirm_motor_ids=confirm_motor_ids)
        self.high = .95 * current_limit
        self.history = {ext: deque() for ext in self.zero_groups}
        self.stop_reason = ""
        self.stalled = False
        self.shallow_release = False
        self.released = set()

    def update_shallow_release(self, matrix, feedback):
        """Drop shallow flexor holding current while its extensor is still outside tolerance."""
        for mid, ext in SHALLOW_EXTENSOR_PAIRS.items():
            flex, antagonist = feedback[mid - 1], feedback[ext - 1]
            if any(f.error != 0 or f.pos is None or not math.isfinite(f.pos)
                   for f in (flex, antagonist)):
                self.stop_reason = f"M{mid:02d}/M{ext:02d} 浅屈释放期间反馈无效"
                self.consecutive = 0
                matrix[:] = [[0.] * 5 for _ in range(MOTOR_COUNT)]
                return
            if mid in self.released:
                # Positive drift can result from passive payout. Do not pull it back
                # until the extensor arrives. Negative drift needs active payout.
                if abs(antagonist.pos) <= self.tolerance or flex.pos < -self.tolerance:
                    matrix[mid - 1] = [0., 0., 0., ZERO_KP, ZERO_KD]
                    self.released.remove(mid)
                    self.consecutive = 0
                    self.window.clear()
            elif abs(flex.pos) <= self.tolerance and abs(antagonist.pos) > self.tolerance:
                matrix[mid - 1] = [0.] * 5
                self.released.add(mid)

    def protect(self, matrix, feedback, now):
        if self.stop_reason:
            return
        for ext, samples in self.history.items():
            fb = feedback[ext - 1]
            if (fb.error != 0 or fb.pos is None or not math.isfinite(fb.pos)
                    or fb.tor is None or not math.isfinite(fb.tor)):
                self.stop_reason = f"M{ext:02d} 回零反馈无效"
                break
            waiting = abs(fb.pos) > self.tolerance
            if samples and not 0 < now - samples[-1][0] <= INTEGRAL_MAX_INTERVAL_SEC:
                samples.clear()
            if not waiting or abs(fb.tor) < self.high:
                samples.clear()
                continue
            samples.append((now, fb.pos))
            while len(samples) > 1 and now - samples[1][0] >= self.stall_sec:
                samples.popleft()
            if now - samples[0][0] >= self.stall_sec:
                positions = [pos for _, pos in samples]
                span = max(positions) - min(positions)
                if span <= self.stall_span_deg:
                    self.stalled = True
                    self.stop_reason = (f"M{ext:02d} 回零停滞，{self.stall_sec:g}s 位置极差 {span:.3f}°，"
                                        f"位置 {fb.pos:.3f}°，反馈 {fb.tor:.3f} A")
                    break
        if self.stop_reason:
            self.consecutive = 0
            matrix[:] = [[0.] * 5 for _ in range(MOTOR_COUNT)]


PAIR_IDS = tuple(HAND_MOTOR_MAP["right"][finger]["flex_deep"] for finger in ("index", "middle"))


def _cut_limited_payout(matrix, feedback, limits):
    # Clear only positive current commands. A new move must explicitly rearm payout.
    for mid, limit in limits.items():
        row, fb = matrix[mid - 1], feedback[mid - 1]
        if row[2] > 0 and row[3:] == [0., 0.] and (
                fb.error != 0 or fb.pos is None or not math.isfinite(fb.pos) or fb.pos >= limit):
            row[2] = 0.


class FlexorPayout:
    """One-way payout cutoff per moving flexor. Compare with the final goal, not the ramp."""
    stall_sec = .5
    stall_span_deg = .2

    def __init__(self, mid, target, extensors, current_limit, payout_limit):
        self.mid = mid
        self.target = target
        self.extensors = extensors
        self.payout_limit = payout_limit
        self.high = .95 * current_limit
        self.samples = deque()

    def cut_payout(self, matrix, feedback):
        # Only clear current here. Crossing back below the limit must not restart payout.
        pos = feedback[self.mid - 1].pos
        arrived = pos is None or not math.isfinite(pos) or abs(pos - self.target) <= INTERACTIVE_ARRIVAL_TOL_DEG
        for ext in self.extensors:
            sample = feedback[ext - 1]
            if (arrived or sample.error != 0 or sample.pos is None
                    or not math.isfinite(sample.pos) or sample.pos >= self.payout_limit):
                matrix[ext - 1][2] = 0.

    def update(self, matrix, feedback, now):
        fb = feedback[self.mid - 1]
        for mid in (self.mid, *self.extensors):
            sample = feedback[mid - 1]
            if (sample.error != 0 or sample.pos is None or not math.isfinite(sample.pos)
                    or sample.tor is None or not math.isfinite(sample.tor)):
                return f"M{mid:02d} 屈曲期间反馈无效"
        self.cut_payout(matrix, feedback)
        if abs(fb.pos - self.target) <= INTERACTIVE_ARRIVAL_TOL_DEG:
            self.samples.clear()
            return
        if abs(fb.tor) < self.high:
            self.samples.clear()
            return
        if self.samples and not 0 < now - self.samples[-1][0] <= INTEGRAL_MAX_INTERVAL_SEC:
            self.samples.clear()
        self.samples.append((now, fb.pos))
        while len(self.samples) > 1 and now - self.samples[1][0] >= self.stall_sec:
            self.samples.popleft()
        if now - self.samples[0][0] >= self.stall_sec:
            positions = [pos for _, pos in self.samples]
            span = max(positions) - min(positions)
            if span <= self.stall_span_deg:
                return MotorStall(
                    f"M{self.mid:02d} 屈曲停滞，{self.stall_sec:g}s 极差 {span:.3f}°，"
                    f"位置 {fb.pos:.3f}°，反馈 {fb.tor:.3f} A")


class DeepFlexPair:
    """Advance one distance profile, scaling each motor's travel from its measured start."""

    def __init__(self, starts, target):
        self.starts = starts
        self.target = target
        distance = max(abs(target - start) for start in starts)
        self.ramp = PositionRamp(0., distance, release_ki=INTERACTIVE_RELEASE_KI)
        self.frames = []
        self.confirmed = 0
        self.status = None

    def advance(self, matrix, now, sample_ts):
        distance = self.ramp.advance(now, sample_ts)
        progress = distance / self.ramp.target if self.ramp.target else 1.
        for mid, start in zip(PAIR_IDS, self.starts):
            matrix[mid - 1][0] = self.target if progress >= 1 else start + progress * (self.target - start)

    def record(self, matrix, feedback, now):
        row = dict(elapsed_sec=now - self.started, phase=self.ramp.phase(), target_deg=self.target)
        errors = []
        for mid in PAIR_IDS:
            cmd = matrix[mid - 1]
            fb = feedback[mid - 1]
            prefix = f"m{mid:02d}_"
            error = cmd[0] - fb.pos
            errors.append(error)
            row.update({prefix + "cmd_deg": cmd[0], prefix + "pos_deg": fb.pos,
                        prefix + "tracking_deg": error, prefix + "velocity": fb.vel,
                        prefix + "feedback_a": fb.tor, prefix + "integral_a": cmd[2]})
        row["pos_diff_deg"] = row["m01_pos_deg"] - row["m16_pos_deg"]
        row["tracking_diff_deg"] = errors[0] - errors[1]
        self.frames.append(row)
        in_band = self.ramp.final_ts is not None and max(map(abs, errors)) <= INTERACTIVE_ARRIVAL_TOL_DEG
        self.confirmed = self.confirmed + 1 if in_band else 0

    def save(self, directory):
        if not self.frames:
            return
        directory.mkdir(parents=True, exist_ok=True)
        stem = directory / datetime.now().strftime("right_M01_M16_%Y%m%d_%H%M%S_%f")
        with stem.with_suffix(".csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*self.frames[0], "result"])
            writer.writeheader()
            writer.writerows(dict(row, result=self.status) for row in self.frames)
        print(f"双指记录 {stem}.csv")
        gaps = [abs(r["tracking_diff_deg"]) for r in self.frames]
        print(f"两路跟踪误差之差的绝对值均值 {sum(gaps)/len(gaps):.2f}°，最大 {max(gaps):.2f}°")
        _write_pair_plot(stem.with_suffix(".svg"), self.frames, self.status)
        print(f"双指轨迹图 {stem}.svg")


def _write_pair_plot(path, rows, status):
    """Render after the motion so file I/O never delays the controller."""
    end = max(.01, rows[-1]["elapsed_sec"])
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 560" width="960" height="560">',
           '<rect width="960" height="560" fill="white"/><g font-family="sans-serif" fill="#24364c">',
           f'<text x="72" y="32" font-size="20">右手深屈 · 目标 {rows[0]["target_deg"]:g}° · {status}</text>']
    panels = [(84, 238, "电机位置 (°)   ·   虚线为规划位置",
               [("m01_cmd_deg", "#087d9a"), ("m16_cmd_deg", "#d85b25"),
                ("m01_pos_deg", "#087d9a"), ("m16_pos_deg", "#d85b25")]),
              (386, 110, "跟踪误差之差 (°)   ·   M01 − M16", [("tracking_diff_deg", "#634bb1")])]
    for top, height, title, series in panels:
        values = [r[key] for r in rows for key, _ in series] + [0.]
        lo, hi = math.floor(min(values)) - 1, math.ceil(max(values)) + 1
        svg.append(f'<text x="72" y="{top-13}">{title}</text>')
        for i in range(5):
            y = top + height*i/4
            svg.append(f'<path d="M72 {y}h856" stroke="#dce3e9"/>'
                       f'<text x="64" y="{y+4}" text-anchor="end" font-size="12">{hi-(hi-lo)*i/4:.1f}</text>')
        for key, color in series:
            points = " ".join(f'{72+856*r["elapsed_sec"]/end:.2f},{top+height*(hi-r[key])/(hi-lo):.2f}' for r in rows)
            dash = 'stroke-dasharray="5 5" opacity=".65"' if "_cmd_" in key else ""
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" {dash}/>')
    for i in range(6):
        svg.append(f'<text x="{72+856*i/5}" y="523" text-anchor="middle">{end*i/5:.2f}s</text>')
    svg.append('<text x="626" y="32" fill="#087d9a">M01 食指</text>'
               '<text x="777" y="32" fill="#d85b25">M16 中指</text></g></svg>')
    path.write_text("\n".join(svg), encoding="utf-8")


def _execute_deep_flex_pair(node, target, directory=None):
    if node.hand != "right" or not node.use_time_integral or not math.isfinite(target) or not -600 <= target <= 0:
        print("双指模式仅支持右手 M01、M16，公共目标范围为 −600° 至 0°。")
        return
    with node._lock:
        now = time.monotonic()
        if (not node.feedback_received or now - node.last_feedback_ts > FEEDBACK_STALE_SEC
                or any(f.pos is None or f.error != 0 for f in node.latest_feedback)):
            print("反馈过期、缺失或有电机故障，未启动双指运动。")
            return
        pair = DeepFlexPair([node.latest_feedback[m-1].pos for m in PAIR_IDS], target)
        pair.started = now
        matrix = [[0.] * 5 for _ in range(MOTOR_COUNT)]
        cfg = node.defaults_hand
        for mid, start in zip(PAIR_IDS, pair.starts):
            i = mid - 1
            node._apply_antagonist_release_current(matrix, mid, INTERACTIVE_RELEASE_CURRENT_A[node.hand])
            matrix[i] = [start, cfg["vel"][i], 0., cfg["kp"][i], cfg["kd"][i]]
        node._set_command_matrix_locked(matrix)
        node._position_integral_limits = {m: SINGLE_MOTOR_INTEGRAL_LIMIT_A for m in PAIR_IDS}
        node._pair_motion = pair
        for mid in PAIR_IDS:
            node._arm_flexor_locked(mid, target)
    try:
        while rclpy.ok():
            time.sleep(CONTROL_PERIOD_SEC)
            with node._lock:
                if pair.status is not None:
                    break
                now = time.monotonic()
                if node._pair_motion is not pair or now - node.last_feedback_ts > FEEDBACK_STALE_SEC:
                    pair.status = "feedback_stale"
                elif now - pair.started >= SINGLE_MOTOR_TIMEOUT_SEC + pair.ramp.duration:
                    pair.status = "timeout"
                if pair.status:
                    break
    finally:
        with node._lock:
            if pair.status != "reached":
                pair.status = pair.status or "interrupted"
                node._set_command_matrix_locked([[0.] * 5 for _ in range(MOTOR_COUNT)])
    print(f"双指运动 {pair.status}，采样 {len(pair.frames)} 帧。"
          + ("两路冻结积分并保持目标，其余 26 路张紧。" if pair.status == "reached" else "已释放全部输出。"))
    try:
        pair.save(directory or Path(__file__).resolve().parent / "motor_test_logs" / "deep_flex_pair")
    except OSError as exc:
        print(f"双指日志写入失败 {exc}")
    return pair


class MotorPositionTestNode(Node):
    def __init__(
        self,
        hand: str,
        cmd_topic: str,
        feedback_topic: str,
        defaults_hand,
        assist_mode: str = ASSIST_MODE_OFF,
        motor_feedback_csv_path: str = "auto",
        *,
        node_name: str | None = None,
        feedback_observer=None,
        publish_observer=None,
        use_time_integral: bool = False,
        zero_extensor_kd: float = ZERO_KD,
        delay_deep_flexion: bool = False,
        zero_tolerance_deg: float = ZERO_TOLERANCE_DEG,
        zero_profile: str = DEFAULT_ZERO_PROFILE,
        four_finger_zero_limit: float | None = None,
        shallow_release: bool = False,
        flexor_pd_hold: bool = False,
        flexor_pd_resume: bool = False,
        flexor_release_resume: bool = False,
        flexor_current_limit: float = .5,
    ):
        super().__init__(node_name or f"motor_position_test_{hand}")
        if YHandMsg is None or Motor is None:
            raise RuntimeError("Cannot import devices_pkg.msg. Please source ROS2 workspace first.")

        self.hand = hand
        self.zero_extensor_kd = zero_extensor_kd
        self.delay_deep_flexion = delay_deep_flexion
        self.zero_tolerance_deg = zero_tolerance_deg
        self.zero_profile = zero_profile
        self.four_finger_zero_limit = four_finger_zero_limit
        self.flexor_current_limit = flexor_current_limit
        self._payout_limits_deg = {}
        self._flexor_payouts = []
        self.flexor_stop_reason = ""
        self.shallow_release = shallow_release
        self.flexor_pd_hold = flexor_pd_hold
        self.flexor_pd_resume = flexor_pd_resume
        self.flexor_release_resume = flexor_release_resume
        self.cmd_topic = cmd_topic
        self.feedback_topic = feedback_topic
        self.defaults_hand = defaults_hand
        self.assist_mode = assist_mode
        self.use_time_integral = use_time_integral
        self.integral_min_weight = INTEGRAL_MIN_WEIGHT

        self._lock = threading.Lock()
        self.latest_feedback = [MotorFeedback() for _ in range(MOTOR_COUNT)]
        self.feedback_received = False
        self.last_feedback_ts = 0.0
        self.feedback_stale = False
        self.watchdog_fallback_enabled = True
        self.command_matrix = self._build_idle_tension_matrix()
        self._zero_feedback: ZeroFeedback | None = None
        self._command_sent = False
        self._position_integral_limits: dict[int, float] = {}
        self._integral_feedback_ts: float | None = None
        self._position_ramp = None
        self._parallel_ramps = {}
        self._pair_motion = None
        self._feedback_observer = feedback_observer
        self._publish_observer = publish_observer
        self._last_published_command = None
        self.motor_feedback_csv_path_template = str(motor_feedback_csv_path)
        self.motor_feedback_csv_path = ""
        self.motor_feedback_frame_idx = 0
        self.motor_feedback_record_ids = list(MOTOR_FEEDBACK_RECORD_IDS_BY_HAND[self.hand])
        self._motor_feedback_fp = None
        self._motor_feedback_writer = None
        self._motor_feedback_has_opened = False

        self.publisher = self.create_publisher(YHandMsg, self.cmd_topic, 10)
        self.subscription = self.create_subscription(
            YHandMsg, self.feedback_topic, self._feedback_cb, qos_profile_sensor_data
        )
        # Keep per-frame collection gains at their original update rate.
        self.control_period_sec = CONTROL_PERIOD_SEC if use_time_integral else LEGACY_CONTROL_PERIOD_SEC
        self.publish_timer = self.create_timer(self.control_period_sec, self._publish_cb)
        self.watchdog_timer = self.create_timer(0.1, self._watchdog_cb)

        self.get_logger().info(
            f"[motor_position_test] started. hand={self.hand}, cmd_topic={self.cmd_topic}, "
            f"feedback_topic={self.feedback_topic}, assist_mode={self.assist_mode}, "
            f"motor_feedback_csv_path_template={self.motor_feedback_csv_path_template}"
        )

    def _resolve_motor_feedback_csv_path(self, raw_path: str) -> str:
        raw = str(raw_path).strip()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        default_name = f"{self.hand}_motor_feedback_{ts}_pid{os.getpid()}.csv"
        if not raw or raw.lower() == "auto":
            auto_dir = Path(__file__).resolve().parent / "motor_test_logs" / "motor_feedback_frames"
            return str((auto_dir / default_name).resolve())

        rendered = (
            raw.replace("{hand}", self.hand)
            .replace("{pid}", str(os.getpid()))
            .replace("{timestamp}", ts)
        )
        path_obj = Path(rendered).expanduser()
        if not path_obj.is_absolute():
            path_obj = (Path.cwd() / path_obj).resolve()
        if str(rendered).endswith("/") or path_obj.suffix == "":
            path_obj = path_obj / default_name
        return str(path_obj)

    def _open_motor_feedback_csv_locked(self):
        if self._motor_feedback_writer is not None:
            return
        if not self.motor_feedback_csv_path:
            self.motor_feedback_csv_path = self._resolve_motor_feedback_csv_path(
                self.motor_feedback_csv_path_template
            )
        path_obj = Path(self.motor_feedback_csv_path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if self._motor_feedback_has_opened else "w"
        self._motor_feedback_fp = open(str(path_obj), mode, newline="", encoding="utf-8", buffering=1)
        self._motor_feedback_writer = csv.writer(self._motor_feedback_fp)
        if not self._motor_feedback_has_opened:
            header = ["frame_idx", "wall_time_sec", "mono_time_sec"]
            header.extend([f"motor_{int(mid)}_pos" for mid in self.motor_feedback_record_ids])
            self._motor_feedback_writer.writerow(header)
            self._motor_feedback_has_opened = True

    def record_motor_feedback_once(self, reason: str = "manual_r"):
        with self._lock:
            self._open_motor_feedback_csv_locked()
            if not self.feedback_received:
                path = str(self.motor_feedback_csv_path)
                self.get_logger().warn(
                    f"[motor-feedback-record] no feedback yet, skip single-frame record. path={path}"
                )
                return
            path = str(self.motor_feedback_csv_path)
            frame_idx = int(self.motor_feedback_frame_idx)
            self._write_motor_feedback_row_locked()
            self._close_motor_feedback_csv_locked()
        self.get_logger().info(
            f"[motor-feedback-record] wrote one frame reason={reason}, path={path}, frame_idx={frame_idx}"
        )

    def _write_motor_feedback_row_locked(self):
        if self._motor_feedback_writer is None:
            return
        row = [
            str(int(self.motor_feedback_frame_idx)),
            f"{time.time():.6f}",
            f"{time.monotonic():.6f}",
        ]
        for motor_id in self.motor_feedback_record_ids:
            fb = self.latest_feedback[int(motor_id) - 1]
            row.append("" if fb.pos is None else f"{float(fb.pos):.6f}")
        self._motor_feedback_writer.writerow(row)
        self.motor_feedback_frame_idx += 1

    def _close_motor_feedback_csv_locked(self):
        if self._motor_feedback_fp is None:
            return
        try:
            self._motor_feedback_fp.flush()
            self._motor_feedback_fp.close()
        finally:
            self._motor_feedback_fp = None
            self._motor_feedback_writer = None

    def close_motor_feedback_csv(self):
        with self._lock:
            self._close_motor_feedback_csv_locked()

    def _build_idle_tension_matrix(self):
        matrix = []
        for i in range(MOTOR_COUNT):
            matrix.append([0.0, 0.0, float(self.defaults_hand["tor"][i]), 0.0, 0.0])
        return matrix

    def _apply_antagonist_release_current(self, matrix, motor_id: int, current_a: float):
        thumb = HAND_MOTOR_MAP[self.hand]["thumb"]
        if motor_id == thumb["opposition"]:
            release_motor_ids = (
                thumb["ext_short"], thumb["ext_long"], thumb["abduction"], thumb["adduction"],
            )
        else:
            release_motor_ids = _get_antagonist_motors(self.hand, motor_id)
        for release_motor_id in release_motor_ids:
            matrix[release_motor_id - 1][2] = current_a

    def _arm_flexor_locked(self, mid, target, overrides=None):
        if mid not in FLEXOR_MOTOR_IDS_BY_HAND[self.hand]:
            return
        # Preserve assisted position commands and explicitly disabled channels.
        extensors = [ext for ext in _get_antagonist_motors(self.hand, mid)
                     if self.command_matrix[ext - 1][2] > 0
                     and self.command_matrix[ext - 1][3:] == [0., 0.]]
        if not extensors:
            return
        guard = FlexorPayout(mid, target, extensors, self.flexor_current_limit,
                             PAYOUT_LIMITS_DEG[self.hand].get(mid, math.inf))
        self._flexor_payouts.append(guard)
        for ext in extensors:
            # Preserve a lower explicit payout without exceeding the normal current.
            row = self.command_matrix[ext - 1]
            row[2] = min(row[2], FLEXOR_PAYOUT_A) if overrides and ext in overrides else FLEXOR_PAYOUT_A
        guard.cut_payout(self.command_matrix, self.latest_feedback)

    def _build_all_zero_matrix(self):
        matrix = []
        for i in range(MOTOR_COUNT):
            matrix.append(
                [
                    0.0,
                    0.0,
                    float(self.defaults_hand["tor"][i]),
                    float(self.defaults_hand.get("replay_kp", self.defaults_hand["kp"])[i]),
                    float(self.defaults_hand.get("replay_kd", self.defaults_hand["kd"])[i]),
                ]
            )
        return matrix

    def _feedback_cb(self, msg):
        motors = list(msg.motors) if getattr(msg, "motors", None) is not None else []
        now = time.monotonic()
        with self._lock:
            for i in range(MOTOR_COUNT):
                if i < len(motors):
                    m = motors[i]
                    self.latest_feedback[i] = MotorFeedback(
                        pos=_to_float_or_none(m.pos),
                        vel=_to_float_or_none(m.vel),
                        tor=_to_float_or_none(m.tor),
                        kp=_to_float_or_none(m.kp),
                        kd=_to_float_or_none(m.kd),
                        error=getattr(m, "error", None),
                    )
                else:
                    self.latest_feedback[i] = MotorFeedback()
            self.feedback_received = True
            self.last_feedback_ts = now
            self.feedback_stale = False
            _cut_limited_payout(self.command_matrix, self.latest_feedback, self._payout_limits_deg)
            pair = getattr(self, "_pair_motion", None)
            if pair is not None and any(f.pos is None or f.error != 0 for f in self.latest_feedback):
                pair.status = "feedback_invalid"
                self._set_command_matrix_locked([[0.] * 5 for _ in range(MOTOR_COUNT)])
            if not self._command_sent:
                for guard in self._flexor_payouts:
                    guard.cut_payout(self.command_matrix, self.latest_feedback)
            else:
                for guard in self._flexor_payouts:
                    reason = guard.update(self.command_matrix, self.latest_feedback, now)
                    if reason:
                        if pair is not None:
                            pair.status = str(reason)
                        self._set_command_matrix_locked([[0.] * 5 for _ in range(MOTOR_COUNT)])
                        self.flexor_stop_reason = reason
                        break
            if self._command_sent:
                if self._zero_feedback is not None:
                    self._update_absolute_zero_locked(motors)
                elif self._position_integral_limits:
                    if pair is not None:
                        pair.record(self.command_matrix, self.latest_feedback, now)
                    self._update_position_integral_locked()
                    if pair is not None and pair.confirmed >= ARRIVAL_CONFIRM_FRAMES:
                        hold = [[0., 0., ARRIVED_TENSION_CURRENT_A, 0., 0.] for _ in range(MOTOR_COUNT)]
                        for guard in self._flexor_payouts:
                            for ext in guard.extensors:
                                hold[ext - 1][2] = TENSION_CURRENT_A
                        for mid in PAIR_IDS:
                            hold[mid - 1] = self.command_matrix[mid - 1][:]
                        self._set_command_matrix_locked(hold)
                        pair.status = "reached"

        if self._feedback_observer is not None and self._last_published_command is not None:
            self._feedback_observer(now, self._last_published_command, self.latest_feedback)

    def _update_position_integral_locked(self):
        error_limit = SINGLE_MOTOR_INTEGRAL_ERROR_LIMIT_DEG
        dt = None
        if self.use_time_integral:
            previous = self._integral_feedback_ts
            self._integral_feedback_ts = self.last_feedback_ts
            dt = self.last_feedback_ts - previous if previous is not None else 0.0

        for motor_id, limit in self._position_integral_limits.items():
            idx = motor_id - 1
            row = self.command_matrix[idx]
            sample = self.latest_feedback[idx]
            if sample.pos is None or sample.error != 0:
                row[2] = 0.0
                self._integral_feedback_ts = None
                continue
            error = max(-error_limit, min(error_limit, row[0] - sample.pos))
            gain = self.defaults_hand["ki"][idx]
            if dt is not None:
                active = self._position_ramp
                ramp = active[1] if active is not None and active[0] == idx else getattr(self, "_parallel_ramps", {}).get(idx)
                pair = getattr(self, "_pair_motion", None)
                if pair is not None and motor_id in PAIR_IDS:
                    ramp = pair.ramp
                if ramp is not None:
                    sample.ramp_phase = ramp.phase()
                    if pair is None:
                        sample.planned_vel_deg_s = ramp.planned_vel_deg_s
                if not 0.0 < dt <= INTEGRAL_MAX_INTERVAL_SEC:
                    sample.updated_integral_a = row[2]  # The held value is still the arrival compensation.
                    continue
                final_ki = gain * INTEGRAL_REFERENCE_HZ
                if ramp is not None and ramp.motion_ki is not None:
                    # Scheme B replaces error weighting. Keep the same error and current limits.
                    effective_ki = ramp.scheduled_ki(final_ki)
                else:
                    fraction = min(1.0, (error_limit - abs(error)) / (error_limit - INTEGRAL_FULL_ERROR_DEG))
                    weight = self.integral_min_weight + (1.0 - self.integral_min_weight) * fraction
                    # Scheme C changes only the gain opposing existing integral current.
                    sample.fast_release = (ramp is not None and ramp.release_ki is not None
                                           and final_ki > 0 and row[2] * error < 0)
                    # Only schedule accumulation. C3 release takes precedence, even with zero phase Ki.
                    accumulation_ki = final_ki
                    if ramp is not None and ramp.phase_ki is not None:
                        accumulation_ki = ramp.phase_ki.get(sample.ramp_phase, final_ki)
                    effective_ki = (ramp.release_ki if sample.fast_release else accumulation_ki) * weight
                sample.effective_ki = effective_ki
                increment = effective_ki * error * dt
                if sample.fast_release and abs(increment) >= abs(row[2]):
                    # Build opposite compensation only on a later sample at normal Ki.
                    increment = -row[2]
                    sample.release_clamped = True
            else:
                increment = gain * error
            current = row[2] + increment
            row[2] = max(-limit, min(limit, current))
            sample.updated_integral_a = row[2]

    def _update_absolute_zero_locked(self, motors):
        zero_feedback = self._zero_feedback
        if isinstance(zero_feedback, FourFingerZero) and zero_feedback.stop_reason:
            return
        previous = self._integral_feedback_ts
        self._integral_feedback_ts = self.last_feedback_ts
        dt = self.last_feedback_ts - previous if previous is not None else 0.0
        prior_samples = zero_feedback.motors
        zero_feedback.record(
            (fb.pos, getattr(motors[i], "error", None) if i < len(motors) else None)
            for i, fb in enumerate(self.latest_feedback)
        )
        if isinstance(zero_feedback, ProfiledZero):
            zero_feedback.integrate(self.command_matrix, dt, prior_samples)
            if isinstance(zero_feedback, FourFingerZero):
                zero_feedback.protect(self.command_matrix, self.latest_feedback, self.last_feedback_ts)
                if zero_feedback.shallow_release and not zero_feedback.stop_reason:
                    before = len(zero_feedback.released)
                    zero_feedback.update_shallow_release(self.command_matrix, self.latest_feedback)
                    if before and not zero_feedback.released:
                        self._command_sent = False
            return
        for i, (position, error) in enumerate(zero_feedback.motors):
            row = self.command_matrix[i]
            if position is None or error != 0:
                row[2] = 0.0
                continue
            if not 0 < dt <= INTEGRAL_MAX_INTERVAL_SEC:
                continue
            prior_position, prior_error = prior_samples[i]
            if prior_position is None or prior_error != 0:
                continue
            current = row[2] - ZERO_KI * position * dt
            row[2] = max(-ZERO_INTEGRAL_LIMIT, min(ZERO_INTEGRAL_LIMIT, current))

    def _publish_cb(self):
        with self._lock:
            if isinstance(self._zero_feedback, ProfiledZero):
                self._zero_feedback.advance(self.command_matrix, time.monotonic(), self.last_feedback_ts)
            elif self._pair_motion is not None:
                self._pair_motion.advance(self.command_matrix, time.monotonic(), self.last_feedback_ts)
            else:
                ramps = (self._position_ramp,) if self._position_ramp is not None else self._parallel_ramps.items()
                now = time.monotonic()
                for idx, ramp in ramps:
                    row = self.command_matrix[idx]
                    sample_ts = self.last_feedback_ts
                    fb = self.latest_feedback[idx]
                    if fb.pos is None or fb.error != 0 or now - sample_ts > FEEDBACK_STALE_SEC:
                        sample_ts = ramp.last_sample
                    row[0] = ramp.advance(now, sample_ts, max_step_sec=self.control_period_sec)
                    row[1] = ramp.velocity_ff_scale * ramp.planned_vel_deg_s
            matrix = [row[:] for row in self.command_matrix]
            self._command_sent = True

        msg = YHandMsg()
        msg.motors = [
            Motor(
                pos=float(r[0]),
                vel=float(r[1]),
                tor=float(r[2]),
                kp=float(r[3]),
                kd=float(r[4]),
            )
            for r in matrix
        ]
        msg.pretightenforce.flag = False
        msg.pretightenforce.torque = 0.0
        msg.pretightenforce.ms = 0
        self.publisher.publish(msg)
        if self._feedback_observer is not None or self._publish_observer is not None:
            previous = self._last_published_command
            sequence = 1 if previous is None else previous[0] + 1
            self._last_published_command = (sequence, time.monotonic(), matrix)
            if self._publish_observer is not None:
                self._publish_observer(*self._last_published_command)

    def _watchdog_cb(self):
        with self._lock:
            if not self.watchdog_fallback_enabled or not self.feedback_received:
                return
            if time.monotonic() - self.last_feedback_ts > FEEDBACK_STALE_SEC:
                self.feedback_stale = True
                if any(any(row) for row in self.command_matrix):
                    if self._pair_motion is not None:
                        self._pair_motion.status = "feedback_stale"
                        self._set_command_matrix_locked([[0.] * 5 for _ in range(MOTOR_COUNT)])
                    else:
                        self._set_command_matrix_locked(self._build_idle_tension_matrix())

    def wait_feedback(self, timeout_sec: float):
        start = time.monotonic()
        while time.monotonic() - start < timeout_sec:
            with self._lock:
                if self.feedback_received:
                    return True
            time.sleep(0.05)
        return False

    def is_feedback_stale(self):
        with self._lock:
            if not self.feedback_received:
                return True
            return (time.monotonic() - self.last_feedback_ts) > FEEDBACK_STALE_SEC

    def check_topic_safety(self, timeout_sec: float = 10.0):
        conflict_start_ts = None
        latest_pub_count = 0
        latest_pub_nodes_text = "<unknown>"
        start = time.monotonic()
        while time.monotonic() - start < timeout_sec:
            now = time.monotonic()
            pub_count = self.count_publishers(self.cmd_topic)
            cmd_sub_count = self.count_subscribers(self.cmd_topic)
            fb_pub_count = self.count_publishers(self.feedback_topic)
            latest_pub_count = pub_count

            if pub_count > 1:
                pub_infos = self.get_publishers_info_by_topic(self.cmd_topic)
                pub_nodes = []
                for info in pub_infos:
                    ns = info.node_namespace or "/"
                    name = info.node_name or "<unknown>"
                    pub_nodes.append(f"{ns}{name}")
                latest_pub_nodes_text = ", ".join(sorted(set(pub_nodes))) if pub_nodes else "<unknown>"
                if conflict_start_ts is None:
                    conflict_start_ts = now
                if (now - conflict_start_ts) >= TOPIC_CONFLICT_CONFIRM_SEC:
                    return False, (
                        f"Command topic conflict on {self.cmd_topic}. "
                        f"publishers={pub_count}, publisher_nodes=[{latest_pub_nodes_text}]"
                    )
            else:
                conflict_start_ts = None

            if cmd_sub_count >= 1 and fb_pub_count >= 1:
                return True, ""
            time.sleep(0.1)

        if latest_pub_count > 1:
            return False, (
                f"Command topic conflict on {self.cmd_topic}. "
                f"publishers={latest_pub_count}, publisher_nodes=[{latest_pub_nodes_text}]"
            )
        return False, (
            f"Driver topic not ready. cmd_subscribers={self.count_subscribers(self.cmd_topic)}, "
            f"feedback_publishers={self.count_publishers(self.feedback_topic)}."
        )

    def get_motor_feedback(self, motor_id: int):
        return self.get_motor_feedback_sample(motor_id)[0]

    def get_motor_feedback_sample(self, motor_id: int):
        with self._lock:
            return copy.copy(self.latest_feedback[motor_id - 1]), self.last_feedback_ts

    def all_motor_positions(self):
        with self._lock:
            return [fb.pos for fb in self.latest_feedback]

    def all_motor_feedback(self):
        return self.get_all_motor_feedback_sample()[0]

    def get_all_motor_feedback_sample(self):
        with self._lock:
            return [copy.copy(fb) for fb in self.latest_feedback], self.last_feedback_ts

    def _set_command_matrix_locked(self, matrix):
        self._payout_limits_deg = {}
        self._flexor_payouts = []
        self.flexor_stop_reason = ""
        self.command_matrix = matrix
        self._zero_feedback = None
        self._command_sent = False
        self._position_integral_limits = {}
        self._position_ramp = None
        self._parallel_ramps = {}
        self._pair_motion = None
        self._integral_feedback_ts = None

    def start_absolute_zero(self, *, tolerance_deg=None, confirm_motor_ids=None, profile=None, ramp_limits=None):
        profile = _zero_profile(self, profile, confirm_motor_ids)
        if profile == "C":
            profile, ramp_limits = "R1", C_ZERO_RAMP_LIMITS
        if ramp_limits is not None and not (profile == "R1"
                                            and self.four_finger_zero_limit is not None and self.flexor_release_resume):
            raise ValueError("限速 R1 需要四指释放恢复与停滞保护")
        if tolerance_deg is None:
            tolerance_deg = _default_zero_tolerance(self, profile)
        with self._lock:
            if profile != "R0":
                limit = getattr(self, "four_finger_zero_limit", None)
                if profile in ("PD", "R1") and limit is not None:
                    feedback = FourFingerZero(self.latest_feedback, tolerance_deg, limit, mode=profile, hand=self.hand,
                                              ramp_limits=ramp_limits, confirm_motor_ids=confirm_motor_ids)
                else:
                    feedback = ProfiledZero(profile, self.latest_feedback, tolerance_deg, hand=self.hand,
                                            confirm_motor_ids=confirm_motor_ids)
                matrix = [[pos, 0., 0., ZERO_KP, ZERO_KD] for pos in feedback.starts]
                release = getattr(self, "flexor_release_resume", False)
                if profile == "R1" and (release or getattr(self, "flexor_pd_hold", False)):
                    feedback.release_on_arrival = release
                    # The older pure-PD comparison remains index-only.
                    extensors = feedback.zero_groups if release else (HAND_MOTOR_MAP[self.hand]["index"]["extensor"],)
                    for ext in extensors:
                        feedback.pd_on_arrival.update(feedback.zero_groups[ext])
                        if release or getattr(self, "flexor_pd_resume", False):
                            feedback.extensor_windows[ext] = deque(maxlen=ZERO_STABLE_FRAMES)
                    feedback.pd_holding = {mid for mid in feedback.pd_on_arrival
                                           if abs(self.latest_feedback[mid - 1].pos) <= tolerance_deg}
                    if release:
                        for mid in feedback.pd_holding:
                            matrix[mid - 1] = [0.] * 5
                if profile == "R1" and getattr(self, "delay_deep_flexion", False) and self.hand == "right":
                    feedback.delay_deep_flexion = True
                    feedback.motors = tuple((fb.pos, fb.error) for fb in self.latest_feedback)
                extensor_kd = getattr(self, "zero_extensor_kd", ZERO_KD)
                if profile in ("PD", "R1") and extensor_kd != ZERO_KD:
                    for mid in ASSIST_DURATION_CATEGORY[self.hand]["extensor"]:
                        matrix[mid - 1][4] = extensor_kd
                if isinstance(feedback, FourFingerZero) and getattr(self, "shallow_release", False):
                    feedback.shallow_release = True
                    feedback.update_shallow_release(matrix, self.latest_feedback)
                self._set_command_matrix_locked(matrix)
            else:
                feedback = ZeroFeedback(tolerance_deg, motor_ids=confirm_motor_ids)
                if self._zero_feedback is None or isinstance(self._zero_feedback, ProfiledZero):
                    self._set_command_matrix_locked([[0.0, 0.0, 0.0, ZERO_KP, ZERO_KD] for _ in range(MOTOR_COUNT)])
                else:
                    feedback.motors = self._zero_feedback.motors
            self._integral_feedback_ts = None
            self._zero_feedback = feedback

    def absolute_zero_feedback(self):
        with self._lock:
            return copy.copy(self._zero_feedback)

    def set_idle_tension(self):
        with self._lock:
            self._set_command_matrix_locked(self._build_idle_tension_matrix())

    def set_all_zero_output(self):
        with self._lock:
            previous = self.command_matrix
            self._set_command_matrix_locked([[0.0] * 5 for _ in range(MOTOR_COUNT)])
            return previous

    def set_idle_tension_with_overrides(self, overrides: dict[int, list], *,
                                        integral_limits: dict[int, float] | None = None,
                                        moving_flexor=None):
        with self._lock:
            matrix = self._build_idle_tension_matrix()
            for override_motor_id, row in overrides.items():
                if override_motor_id < 1 or override_motor_id > MOTOR_COUNT:
                    continue
                ridx = override_motor_id - 1
                matrix[ridx] = [
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                ]
            limits = dict(integral_limits or {})
            for motor_id, limit in limits.items():
                idx = motor_id - 1
                if motor_id not in overrides or not 1 <= motor_id <= MOTOR_COUNT or matrix[idx][3] <= 0.0:
                    raise ValueError("An integral motor must have a position override with positive KP")
                if not math.isfinite(limit) or not 0.0 < limit <= SINGLE_MOTOR_INTEGRAL_LIMIT_A:
                    raise ValueError("Invalid position integral current limit")
                current = self.command_matrix[idx][2] if motor_id in self._position_integral_limits else matrix[idx][2]
                matrix[idx][2] = max(-limit, min(limit, current))
            self._set_command_matrix_locked(matrix)
            self._position_integral_limits = limits
            if moving_flexor is not None:
                self._arm_flexor_locked(moving_flexor, matrix[moving_flexor - 1][0], overrides)

    def set_watchdog_fallback_enabled(self, enabled: bool):
        with self._lock:
            self.watchdog_fallback_enabled = bool(enabled)

    def set_motor_tension_current(self, motor_id: int, current: float):
        with self._lock:
            matrix = self.command_matrix.copy()
            matrix[motor_id - 1] = [0.0, 0.0, float(current), 0.0, 0.0]
            self._set_command_matrix_locked(matrix)

    def set_single_motor_position_target(
        self, motor_id: int, target_pos: float, overrides: dict[int, list] | None = None, *,
        moving: bool = False, ramp: PositionRamp | None = None,
        antagonist_current_a: float = ANTAGONIST_RELEASE_CURRENT_A,
        payout_limits_deg: dict[int, float] | None = None,
    ):
        idx = motor_id - 1
        with self._lock:
            active_tor = 0.0
            velocity = 0.0 if ramp is not None else float(self.defaults_hand["vel"][idx])
            if moving:
                matrix = [[0.0] * 5 for _ in range(MOTOR_COUNT)]
                self._apply_antagonist_release_current(matrix, motor_id, antagonist_current_a)
            else:
                matrix = [[0.0, 0.0, ARRIVED_TENSION_CURRENT_A, 0.0, 0.0] for _ in range(MOTOR_COUNT)]
                if (
                    motor_id in self._position_integral_limits
                    and self.command_matrix[idx][0] == target_pos
                ):
                    active_tor = self.command_matrix[idx][2]
                    if self._position_ramp is not None:
                        velocity = 0.0
            matrix[idx] = [
                float(target_pos),
                velocity,
                active_tor,
                float(self.defaults_hand["kp"][idx]),
                float(self.defaults_hand["kd"][idx]),
            ]
            if not moving and motor_id in FLEXOR_MOTOR_IDS_BY_HAND[self.hand]:
                for ext in _get_antagonist_motors(self.hand, motor_id):
                    matrix[ext - 1][2] = TENSION_CURRENT_A
            for override_motor_id, row in (overrides or {}).items():
                if override_motor_id < 1 or override_motor_id > MOTOR_COUNT:
                    continue
                ridx = override_motor_id - 1
                matrix[ridx] = [
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                ]
            self._set_command_matrix_locked(matrix)
            if moving:
                if ramp is not None:
                    self._position_ramp = (idx, ramp)
                    matrix[idx][0] = ramp.target if ramp.direct_position else ramp.start
                self._position_integral_limits = {motor_id: SINGLE_MOTOR_INTEGRAL_LIMIT_A}
                self._arm_flexor_locked(motor_id, target_pos, overrides)
                if payout_limits_deg:
                    self._payout_limits_deg = dict(payout_limits_deg)
                    _cut_limited_payout(matrix, self.latest_feedback, self._payout_limits_deg)
            return matrix[idx][2]

    def set_all_zero_control(self):
        with self._lock:
            self._set_command_matrix_locked(self._build_all_zero_matrix())

    def set_all_zero_control_with_overrides(self, overrides: dict[int, list]):
        with self._lock:
            matrix = self._build_all_zero_matrix()
            for override_motor_id, row in overrides.items():
                if override_motor_id < 1 or override_motor_id > MOTOR_COUNT:
                    continue
                ridx = override_motor_id - 1
                matrix[ridx] = [
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                ]
            self._set_command_matrix_locked(matrix)

    def set_all_motor_position_targets(self, target_positions):
        if len(target_positions) != MOTOR_COUNT:
            raise ValueError(f"target_positions length must be {MOTOR_COUNT}, got {len(target_positions)}")
        matrix = []
        for i, target in enumerate(target_positions):
            target_f = _to_float_or_none(target)
            if target_f is None:
                raise ValueError(f"target_positions[{i}] is invalid: {target}")
            matrix.append(
                [
                    float(target_f),
                    float(self.defaults_hand["vel"][i]),
                    float(self.defaults_hand["tor_active"][i]),
                    float(self.defaults_hand.get("replay_kp", self.defaults_hand["kp"])[i]),
                    float(self.defaults_hand.get("replay_kd", self.defaults_hand["kd"])[i]),
                ]
            )
        with self._lock:
            self._set_command_matrix_locked(matrix)


def _print_feedback(prefix: str, motor_id: int, fb: MotorFeedback):
    print(
        f"{prefix} motor={motor_id} pos={fb.pos} vel={fb.vel} tor={fb.tor} "
        f"kp={fb.kp} kd={fb.kd}"
    )


def _assist_mode_label(mode: str) -> str:
    if mode == ASSIST_MODE_RELEASE:
        def _fmt_per_hand_finger(per_hand_map, exclude_thumb: bool = False):
            parts = []
            for hand in ("left", "right"):
                finger_map = per_hand_map.get(hand, {})
                entries = [
                    f"{finger}={float(sec):.5g}"
                    for finger, sec in finger_map.items()
                    if (not exclude_thumb) or (finger != "thumb")
                ]
                parts.append(f"{hand}[{', '.join(entries)}]")
            return "; ".join(parts)

        def _fmt_ext_per_hand_finger(base_map, split_map, exclude_thumb: bool = False):
            parts = []
            for hand in ("left", "right"):
                finger_map = base_map.get(hand, {})
                finger_split_map = split_map.get(hand, {})
                entries = []
                for finger, sec in finger_map.items():
                    if exclude_thumb and finger == "thumb":
                        continue
                    split_cfg = finger_split_map.get(finger)
                    if split_cfg is not None:
                        entries.append(
                            f"{finger}(deep={float(split_cfg.get('deep', sec)):.5g}, "
                            f"superficial={float(split_cfg.get('superficial', sec)):.5g})"
                        )
                    else:
                        entries.append(f"{finger}={float(sec):.5g}")
                parts.append(f"{hand}[{', '.join(entries)}]")
            return "; ".join(parts)

        def _fmt_sway_pair_per_hand(per_hand_map, exclude_thumb: bool = False):
            parts = []
            for hand in ("left", "right"):
                finger_map = per_hand_map.get(hand, {})
                entries = []
                for finger, cfg in finger_map.items():
                    if exclude_thumb and finger == "thumb":
                        continue
                    norm_cfg = _normalize_sway_extflex_cfg(cfg)
                    ext_cfg = norm_cfg.get("ext", {"abd": 0.0, "add": 0.0})
                    flex_cfg = norm_cfg.get("flex", ext_cfg)
                    entries.append(
                        f"{finger}(ext:abd={float(ext_cfg['abd']):.5g},add={float(ext_cfg['add']):.5g}; "
                        f"flex:abd={float(flex_cfg['abd']):.5g},add={float(flex_cfg['add']):.5g})"
                    )
                parts.append(f"{hand}[{', '.join(entries)}]")
            return "; ".join(parts)

        def _fmt_release_tor_per_hand(per_hand_map, exclude_thumb: bool = False):
            parts = []
            for hand in ("left", "right"):
                finger_map = per_hand_map.get(hand, {})
                entries = []
                for finger, cfg in finger_map.items():
                    if exclude_thumb and finger == "thumb":
                        continue
                    tor_cfg = _normalize_extflex_release_tor_cfg(cfg, ASSIST_RELEASE_TOR)
                    entries.append(
                        f"{finger}(ext={float(tor_cfg.get('ext', ASSIST_RELEASE_TOR)):.5g}, "
                        f"flex={float(tor_cfg.get('flex', ASSIST_RELEASE_TOR)):.5g})"
                    )
                parts.append(f"{hand}[{', '.join(entries)}]")
            return "; ".join(parts)

        def _fmt_sway_pair_release_tor_per_hand(per_hand_map, exclude_thumb: bool = False):
            parts = []
            for hand in ("left", "right"):
                finger_map = per_hand_map.get(hand, {})
                entries = []
                for finger, cfg in finger_map.items():
                    if exclude_thumb and finger == "thumb":
                        continue
                    tor_cfg = _normalize_sway_extflex_release_tor_cfg(
                        cfg,
                        default_tor=ASSIST_RELEASE_TOR,
                        allow_numeric_axis=True,
                    )
                    ext_cfg = tor_cfg.get("ext", {"abd": ASSIST_RELEASE_TOR, "add": ASSIST_RELEASE_TOR})
                    flex_cfg = tor_cfg.get("flex", ext_cfg)
                    entries.append(
                        f"{finger}(ext:abd={float(ext_cfg['abd']):.5g},add={float(ext_cfg['add']):.5g}; "
                        f"flex:abd={float(flex_cfg['abd']):.5g},add={float(flex_cfg['add']):.5g})"
                    )
                parts.append(f"{hand}[{', '.join(entries)}]")
            return "; ".join(parts)

        ext_label = _fmt_ext_per_hand_finger(
            ASSIST_RELEASE_SEC_EXT_PER_DEG_BY_FINGER,
            ASSIST_RELEASE_SEC_EXT_SPLIT_PER_DEG_BY_FINGER,
        )
        flex_label = _fmt_per_hand_finger(ASSIST_RELEASE_SEC_FLEX_PER_DEG_BY_FINGER)
        sway_pair_label = _fmt_sway_pair_per_hand(
            ASSIST_RELEASE_SEC_SWAY_PAIR_ON_EXTFLEX_PER_DEG_BY_FINGER,
            exclude_thumb=True,
        )
        release_tor_label = _fmt_release_tor_per_hand(ASSIST_RELEASE_TOR_ON_EXTFLEX_BY_FINGER)
        sway_pair_release_tor_label = _fmt_sway_pair_release_tor_per_hand(
            ASSIST_RELEASE_TOR_SWAY_PAIR_ON_EXTFLEX_BY_FINGER,
            exclude_thumb=True,
        )
        thumb_short_label = (
            f"left={float(ASSIST_RELEASE_SEC_FLEX_THUMB_SHORT_EXT_PER_DEG.get('left', 0.001)):.5g}, "
            f"right={float(ASSIST_RELEASE_SEC_FLEX_THUMB_SHORT_EXT_PER_DEG.get('right', 0.001)):.5g}"
        )
        thumb_long_label = (
            f"left={float(ASSIST_RELEASE_SEC_FLEX_THUMB_LONG_EXT_PER_DEG.get('left', 0.001)):.5g}, "
            f"right={float(ASSIST_RELEASE_SEC_FLEX_THUMB_LONG_EXT_PER_DEG.get('right', 0.001)):.5g}"
        )
        return (
            "release_tor(对抗肌放线时长: "
            f"伸肌[{ext_label}]s/deg, "
            f"屈肌[{flex_label}, thumb_short_ext[{thumb_short_label}], "
            f"thumb_long_ext[{thumb_long_label}]]s/deg, "
            f"侧摆=delta*per_deg(异常回退{ASSIST_RELEASE_SEC_SWAY_FIXED:.3g}s), "
            f"伸/屈时内收外展追加(四指)[{sway_pair_label}]s/deg, "
            f"伸/屈时内收外展追加release_tor(四指)[{sway_pair_release_tor_label}]A, "
            "delta分段系数="
            f"(阈值={ASSIST_RELEASE_DELTA_SWITCH_DEG:.3g}deg, "
            f"small×{ASSIST_RELEASE_PER_DEG_SCALE_SMALL_DELTA:.3g}, "
            f"large×{ASSIST_RELEASE_PER_DEG_SCALE_LARGE_DELTA:.3g}), "
            "执行顺序=放线与主动位控同步(无延迟), "
            f"release_tor(按手指/主动肌ext|flex)=[{release_tor_label}], "
            f"fallback_tor={ASSIST_RELEASE_TOR:.3g})"
        )
    return "off(关闭)"


def _is_assist_motor(hand: str, motor_id: int) -> bool:
    hand_map = EXTENSOR_ASSIST_MAP.get(hand, {})
    if motor_id in hand_map:
        return True
    for info in hand_map.values():
        if motor_id in info.get("flexors", []):
            return True
    return False


def _get_antagonist_motors(hand: str, motor_id: int):
    hand_map = EXTENSOR_ASSIST_MAP.get(hand, {})
    if motor_id in hand_map:
        return list(hand_map[motor_id].get("flexors", []))

    ext_targets = []
    for ext_id, info in hand_map.items():
        if motor_id in info.get("flexors", []):
            ext_targets.append(ext_id)
    return sorted(set(ext_targets))


def _estimate_motion_delta_deg(node: MotorPositionTestNode, motor_id: int, target_pos: float) -> float:
    current_pos = None
    fb = node.get_motor_feedback(motor_id)
    if fb.pos is not None and math.isfinite(float(fb.pos)):
        current_pos = float(fb.pos)
    if current_pos is None:
        with node._lock:  # noqa: SLF001
            try:
                current_pos = float(node.command_matrix[motor_id - 1][0])  # noqa: SLF001
            except Exception:
                current_pos = 0.0
    return abs(float(target_pos) - float(current_pos))


def _release_delta_profile(delta_deg: float):
    delta_abs = abs(float(delta_deg))
    if delta_abs >= float(ASSIST_RELEASE_DELTA_SWITCH_DEG):
        return "large", float(ASSIST_RELEASE_PER_DEG_SCALE_LARGE_DELTA)
    return "small", float(ASSIST_RELEASE_PER_DEG_SCALE_SMALL_DELTA)


def _release_sec_from_per_deg(delta_deg: float, per_deg: float) -> float:
    _, scale = _release_delta_profile(delta_deg)
    return max(0.0, abs(float(delta_deg)) * float(per_deg) * float(scale))


def _compute_sway_release_sec_by_delta(hand: str, motor_id: int, delta_deg: float) -> float:
    """Compute sway opposite-side release duration using delta*per_deg policy.

    Source of per_deg:
    - reuse finger-level sway-pair per-degree config already defined for ext/flex:
      ASSIST_RELEASE_SEC_SWAY_PAIR_ON_EXTFLEX_PER_DEG_BY_FINGER[hand][finger]
    - choose per-axis coefficient by active sway direction:
      active out(abd) -> release in(add) uses add per_deg
      active in(add)  -> release out(abd) uses abd per_deg
    - for robustness, use max(ext_role, flex_role) on each axis.
    """
    finger = MOTOR_TO_FINGER.get(hand, {}).get(int(motor_id))
    if finger is None:
        return float(ASSIST_RELEASE_SEC_SWAY_FIXED)

    sway_pair = list(FINGER_SWAY_PAIR.get(hand, {}).get(finger, []))
    if len(sway_pair) < 2:
        return float(ASSIST_RELEASE_SEC_SWAY_FIXED)
    out_id, in_id = int(sway_pair[0]), int(sway_pair[1])

    cfg_raw = ASSIST_RELEASE_SEC_SWAY_PAIR_ON_EXTFLEX_PER_DEG_BY_FINGER.get(hand, {}).get(
        finger,
        ASSIST_RELEASE_SEC_SWAY_PAIR_ON_EXTFLEX_PER_DEG_BY_FINGER.get(hand, {}).get(
            "index",
            {"ext": {"abd": 0.0, "add": 0.0}, "flex": {"abd": 0.0, "add": 0.0}},
        ),
    )
    cfg = _normalize_sway_extflex_cfg(cfg_raw)
    ext_cfg = _normalize_abd_add_cfg(cfg.get("ext"), 0.0, 0.0)
    flex_cfg = _normalize_abd_add_cfg(cfg.get("flex"), 0.0, 0.0)
    abd_per_deg = max(float(ext_cfg["abd"]), float(flex_cfg["abd"]))
    add_per_deg = max(float(ext_cfg["add"]), float(flex_cfg["add"]))

    if int(motor_id) == out_id:
        per_deg = add_per_deg
    elif int(motor_id) == in_id:
        per_deg = abd_per_deg
    else:
        return float(ASSIST_RELEASE_SEC_SWAY_FIXED)

    if per_deg <= 0.0:
        return float(ASSIST_RELEASE_SEC_SWAY_FIXED)
    return _release_sec_from_per_deg(delta_deg, per_deg)


def _compute_assist_release_sec(hand: str, motor_id: int, target_pos: float, delta_deg: float | None = None) -> float:
    if delta_deg is None:
        delta_deg = abs(float(target_pos))
    category = ASSIST_DURATION_CATEGORY.get(hand, {})
    ext_set = category.get("extensor", set())
    flex_set = category.get("flexor", set())
    sway_set = category.get("sway", set())

    if motor_id in sway_set:
        return _compute_sway_release_sec_by_delta(hand, motor_id, delta_deg)
    if motor_id in ext_set:
        finger = MOTOR_TO_FINGER.get(hand, {}).get(motor_id)
        per_deg = ASSIST_RELEASE_SEC_EXT_PER_DEG_BY_FINGER.get(hand, {}).get(
            finger,
            ASSIST_RELEASE_SEC_EXT_PER_DEG_BY_FINGER.get(hand, {}).get("index", 0.0015),
        )
        return _release_sec_from_per_deg(delta_deg, per_deg)
    if motor_id in flex_set:
        finger = MOTOR_TO_FINGER.get(hand, {}).get(motor_id)
        if finger == "thumb":
            thumb_default = max(
                float(ASSIST_RELEASE_SEC_FLEX_THUMB_SHORT_EXT_PER_DEG.get(hand, 0.001)),
                float(ASSIST_RELEASE_SEC_FLEX_THUMB_LONG_EXT_PER_DEG.get(hand, 0.001)),
            )
            return _release_sec_from_per_deg(delta_deg, thumb_default)
        role = FLEXOR_ROLE_BY_MOTOR.get(hand, {}).get(int(motor_id))
        split_cfg = ASSIST_RELEASE_SEC_FLEX_SPLIT_PER_DEG_BY_FINGER.get(hand, {}).get(finger, {})
        if role in ("deep", "superficial"):
            per_deg = float(
                split_cfg.get(
                    role,
                    ASSIST_RELEASE_SEC_FLEX_PER_DEG_BY_FINGER.get(hand, {}).get("index", 0.001),
                )
            )
        else:
            per_deg = ASSIST_RELEASE_SEC_FLEX_PER_DEG_BY_FINGER.get(hand, {}).get(
                finger,
                ASSIST_RELEASE_SEC_FLEX_PER_DEG_BY_FINGER.get(hand, {}).get("index", 0.001),
            )
        return _release_sec_from_per_deg(delta_deg, per_deg)
    return float(ASSIST_RELEASE_SEC)


def _compute_primary_release_plan_sec(
    hand: str,
    motor_id: int,
    delta_deg: float,
    primary_target_ids: list[int],
):
    release_plan_sec = {}
    base_release_sec = _compute_assist_release_sec(hand, motor_id, 0.0, delta_deg=delta_deg)
    category = _assist_motor_category(hand, motor_id)
    finger = MOTOR_TO_FINGER.get(hand, {}).get(motor_id)

    # Extensor active on fingers with deep/superficial flexors:
    # use split release duration for each antagonist flexor target.
    if category == "extensor":
        split_cfg = ASSIST_RELEASE_SEC_EXT_SPLIT_PER_DEG_BY_FINGER.get(hand, {}).get(finger)
        role_targets = EXTENSOR_SPLIT_FLEXOR_TARGETS.get(hand, {}).get(int(motor_id), {})
        if split_cfg and role_targets:
            deep_id = role_targets.get("deep")
            superficial_id = role_targets.get("superficial")
            deep_per_deg = float(split_cfg.get("deep", 0.0015))
            superficial_per_deg = float(split_cfg.get("superficial", deep_per_deg))
            for tid in primary_target_ids:
                if tid == deep_id:
                    sec = _release_sec_from_per_deg(delta_deg, deep_per_deg)
                elif tid == superficial_id:
                    sec = _release_sec_from_per_deg(delta_deg, superficial_per_deg)
                else:
                    sec = float(base_release_sec)
                release_plan_sec[tid] = max(float(release_plan_sec.get(tid, 0.0)), float(sec))
            return release_plan_sec

    # Thumb flexor drives both thumb extensors; split duration by short/long extensor.
    if category == "flexor" and finger == "thumb":
        thumb_ext = THUMB_EXTENSOR_IDS.get(hand, {})
        short_id = thumb_ext.get("short")
        long_id = thumb_ext.get("long")
        short_per_deg = float(ASSIST_RELEASE_SEC_FLEX_THUMB_SHORT_EXT_PER_DEG.get(hand, 0.001))
        long_per_deg = float(ASSIST_RELEASE_SEC_FLEX_THUMB_LONG_EXT_PER_DEG.get(hand, 0.001))
        for tid in primary_target_ids:
            if tid == short_id:
                sec = _release_sec_from_per_deg(delta_deg, short_per_deg)
            elif tid == long_id:
                sec = _release_sec_from_per_deg(delta_deg, long_per_deg)
            else:
                sec = float(base_release_sec)
            release_plan_sec[tid] = max(float(release_plan_sec.get(tid, 0.0)), float(sec))
        return release_plan_sec

    for tid in primary_target_ids:
        release_plan_sec[tid] = max(float(release_plan_sec.get(tid, 0.0)), float(base_release_sec))
    return release_plan_sec


def _compute_primary_release_plan_tor(
    hand: str,
    motor_id: int,
    primary_target_ids: list[int],
):
    release_tor_plan = {}
    category = _assist_motor_category(hand, motor_id)
    finger = MOTOR_TO_FINGER.get(hand, {}).get(motor_id)
    default_tor = _get_release_tor_on_extflex(hand, motor_id)

    # Extensor active on fingers with deep/superficial flexors:
    # split target tor by deep/superficial antagonist.
    if category == "extensor":
        split_tor_cfg = ASSIST_RELEASE_TOR_EXT_SPLIT_BY_FINGER.get(hand, {}).get(finger)
        role_targets = EXTENSOR_SPLIT_FLEXOR_TARGETS.get(hand, {}).get(int(motor_id), {})
        if split_tor_cfg and role_targets:
            deep_id = role_targets.get("deep")
            superficial_id = role_targets.get("superficial")
            deep_tor = float(split_tor_cfg.get("deep", default_tor))
            superficial_tor = float(split_tor_cfg.get("superficial", deep_tor))
            for tid in primary_target_ids:
                if tid == deep_id:
                    release_tor_plan[int(tid)] = deep_tor
                elif tid == superficial_id:
                    release_tor_plan[int(tid)] = superficial_tor
                else:
                    release_tor_plan[int(tid)] = float(default_tor)
            return release_tor_plan

    # Flexor active (non-thumb): choose tor by active flexor role deep/superficial.
    if category == "flexor" and finger != "thumb":
        role = FLEXOR_ROLE_BY_MOTOR.get(hand, {}).get(int(motor_id))
        split_tor_cfg = ASSIST_RELEASE_TOR_FLEX_SPLIT_BY_FINGER.get(hand, {}).get(finger, {})
        role_tor = float(split_tor_cfg.get(role, default_tor))
        for tid in primary_target_ids:
            release_tor_plan[int(tid)] = role_tor
        return release_tor_plan

    # Fallback: use one tor for all primary targets.
    for tid in primary_target_ids:
        release_tor_plan[int(tid)] = float(default_tor)
    return release_tor_plan


def _assist_motor_category(hand: str, motor_id: int) -> str:
    category = ASSIST_DURATION_CATEGORY.get(hand, {})
    if motor_id in category.get("extensor", set()):
        return "extensor"
    if motor_id in category.get("flexor", set()):
        return "flexor"
    if motor_id in category.get("sway", set()):
        return "sway"
    return "other"


def _get_release_tor_on_extflex(hand: str, motor_id: int) -> float:
    category = _assist_motor_category(hand, motor_id)
    if category not in ("extensor", "flexor"):
        return float(ASSIST_RELEASE_TOR)
    finger = MOTOR_TO_FINGER.get(hand, {}).get(motor_id)
    if category == "flexor" and finger != "thumb":
        role = FLEXOR_ROLE_BY_MOTOR.get(hand, {}).get(int(motor_id))
        split_tor_cfg = ASSIST_RELEASE_TOR_FLEX_SPLIT_BY_FINGER.get(hand, {}).get(finger, {})
        if role in ("deep", "superficial"):
            return float(split_tor_cfg.get(role, ASSIST_RELEASE_TOR))
    hand_map = ASSIST_RELEASE_TOR_ON_EXTFLEX_BY_FINGER.get(hand, {})
    cfg = hand_map.get(
        finger,
        hand_map.get("index", {"ext": ASSIST_RELEASE_TOR, "flex": ASSIST_RELEASE_TOR}),
    )
    role_key = "ext" if category == "extensor" else "flex"
    return float(cfg.get(role_key, ASSIST_RELEASE_TOR))


def _get_sway_pair_targets_for_extflex(hand: str, motor_id: int):
    if _assist_motor_category(hand, motor_id) not in ("extensor", "flexor"):
        return []
    finger = MOTOR_TO_FINGER.get(hand, {}).get(motor_id)
    if finger is None or finger == "thumb":
        return []
    return list(FINGER_SWAY_PAIR.get(hand, {}).get(finger, []))


def _get_thumb_opposition_sway_cross_targets(hand: str, motor_id: int):
    mid = int(motor_id)
    opp_id = THUMB_OPPOSITION_MOTOR_ID.get(hand)
    sway_pair = list(THUMB_SWAY_PAIR_FOR_OPPOSITION_CROSS.get(hand, []))
    if opp_id is None or len(sway_pair) < 2:
        return []
    out_id, in_id = int(sway_pair[0]), int(sway_pair[1])
    if mid == int(opp_id):
        return [out_id, in_id]
    if mid == out_id or mid == in_id:
        return [int(opp_id)]
    return []


def _get_sway_pair_release_plan_on_extflex(
    hand: str,
    motor_id: int,
    sway_pair_target_ids: list[int],
    delta_deg: float,
):
    category = _assist_motor_category(hand, motor_id)
    if category not in ("extensor", "flexor"):
        return {}
    if len(sway_pair_target_ids) < 2:
        return {}
    finger = MOTOR_TO_FINGER.get(hand, {}).get(motor_id)
    hand_map = ASSIST_RELEASE_SEC_SWAY_PAIR_ON_EXTFLEX_PER_DEG_BY_FINGER.get(hand, {})
    cfg_raw = hand_map.get(
        finger,
        hand_map.get(
            "index",
            {"ext": {"abd": 0.0, "add": 0.0}, "flex": {"abd": 0.0, "add": 0.0}},
        ),
    )
    cfg = _normalize_sway_extflex_cfg(cfg_raw)
    role_key = "ext" if category == "extensor" else "flex"
    role_cfg = _normalize_abd_add_cfg(cfg.get(role_key), 0.0, 0.0)
    abd_per_deg = float(role_cfg["abd"])
    add_per_deg = float(role_cfg["add"])

    out_id, in_id = int(sway_pair_target_ids[0]), int(sway_pair_target_ids[1])
    return {
        out_id: _release_sec_from_per_deg(delta_deg, abd_per_deg),  # abduction (out)
        in_id: _release_sec_from_per_deg(delta_deg, add_per_deg),   # adduction (in)
    }


def _get_sway_pair_release_tor_plan_on_extflex(
    hand: str,
    motor_id: int,
    sway_pair_target_ids: list[int],
    default_tor: float,
):
    category = _assist_motor_category(hand, motor_id)
    if category not in ("extensor", "flexor"):
        return {}
    if len(sway_pair_target_ids) < 2:
        return {}
    finger = MOTOR_TO_FINGER.get(hand, {}).get(motor_id)
    hand_map = ASSIST_RELEASE_TOR_SWAY_PAIR_ON_EXTFLEX_BY_FINGER.get(hand, {})
    cfg_raw = hand_map.get(
        finger,
        hand_map.get(
            "index",
            {
                "ext": {"abd": default_tor, "add": default_tor},
                "flex": {"abd": default_tor, "add": default_tor},
            },
        ),
    )
    cfg = _normalize_sway_extflex_release_tor_cfg(
        cfg_raw,
        default_tor=default_tor,
        allow_numeric_axis=True,
    )
    role_key = "ext" if category == "extensor" else "flex"
    role_cfg = _normalize_abd_add_release_tor_cfg(
        cfg.get(role_key),
        default_abd_tor=default_tor,
        default_add_tor=default_tor,
        allow_numeric_axis=True,
    )

    out_id, in_id = int(sway_pair_target_ids[0]), int(sway_pair_target_ids[1])
    return {
        out_id: float(role_cfg["abd"]),  # abduction (out)
        in_id: float(role_cfg["add"]),   # adduction (in)
    }


def _max_release_sec(release_plan_sec: dict[int, float]) -> float:
    if not release_plan_sec:
        return 0.0
    return max(
        float(sec)
        for sec in release_plan_sec.values()
    )


def _normalized_release_plan_text(release_plan_sec: dict[int, float]):
    return {
        int(mid): float(sec)
        for mid, sec in sorted(release_plan_sec.items())
        if float(sec) > 0.0
    }


def _sway_pair_release_sec_for_log(
    sway_pair_release_plan_sec: dict[int, float],
    sway_pair_target_ids: list[int],
):
    if not sway_pair_target_ids:
        return 0.0
    return _max_release_sec(
        {
            int(mid): float(sway_pair_release_plan_sec.get(mid, 0.0))
            for mid in sway_pair_target_ids
        }
    )


def _apply_antagonist_assist_phase(node: MotorPositionTestNode, motor_id: int, target_pos: float):
    if node.assist_mode != ASSIST_MODE_RELEASE:
        return {"applied": False, "targets": []}

    primary_target_ids = _get_antagonist_motors(node.hand, motor_id)
    raw_sway_pair_target_ids = _get_sway_pair_targets_for_extflex(node.hand, motor_id)
    thumb_cross_target_ids = _get_thumb_opposition_sway_cross_targets(node.hand, motor_id)
    if (not primary_target_ids) and (not raw_sway_pair_target_ids) and (not thumb_cross_target_ids):
        return {"applied": False, "targets": []}

    delta_deg = _estimate_motion_delta_deg(node, motor_id, target_pos)
    delta_profile, delta_scale = _release_delta_profile(delta_deg)
    sway_pair_release_plan_sec = _get_sway_pair_release_plan_on_extflex(
        node.hand,
        motor_id,
        sway_pair_target_ids=raw_sway_pair_target_ids,
        delta_deg=delta_deg,
    )
    # Keep only positive-duration sway targets.
    sway_pair_release_plan_sec = {
        int(tid): float(sec)
        for tid, sec in sway_pair_release_plan_sec.items()
        if float(sec) > 0.0
    }
    sway_pair_target_ids = sorted(sway_pair_release_plan_sec.keys())
    primary_plan_sec = _compute_primary_release_plan_sec(
        node.hand,
        motor_id,
        delta_deg=delta_deg,
        primary_target_ids=primary_target_ids,
    )
    primary_release_sec = (
        _max_release_sec(primary_plan_sec)
        if primary_plan_sec
        else _compute_assist_release_sec(node.hand, motor_id, target_pos, delta_deg=delta_deg)
    )
    sway_pair_release_sec = _sway_pair_release_sec_for_log(
        sway_pair_release_plan_sec,
        sway_pair_target_ids,
    )
    thumb_cross_release_base_sec = float(ASSIST_RELEASE_SEC_THUMB_OPPOSITION_SWAY)
    thumb_cross_plan_sec = {
        int(tid): float(thumb_cross_release_base_sec)
        for tid in thumb_cross_target_ids
        if float(thumb_cross_release_base_sec) > 0.0
    }
    primary_start_delay_sec = 0.0

    release_start_sec = {}
    release_end_sec = {}

    def _merge_release_window(target_id: int, start_sec: float, duration_sec: float):
        duration_v = float(duration_sec)
        if duration_v <= 0.0:
            return
        start_v = max(0.0, float(start_sec))
        end_v = start_v + duration_v
        if target_id in release_end_sec:
            release_start_sec[target_id] = min(float(release_start_sec[target_id]), start_v)
            release_end_sec[target_id] = max(float(release_end_sec[target_id]), end_v)
            return
        release_start_sec[target_id] = start_v
        release_end_sec[target_id] = end_v

    for tid, sec in primary_plan_sec.items():
        _merge_release_window(int(tid), primary_start_delay_sec, float(sec))
    for tid, sec in sway_pair_release_plan_sec.items():
        _merge_release_window(int(tid), 0.0, float(sec))
    for tid, sec in thumb_cross_plan_sec.items():
        _merge_release_window(int(tid), 0.0, float(sec))

    if not release_end_sec:
        return {"applied": False, "targets": []}

    default_release_tor = _get_release_tor_on_extflex(node.hand, motor_id)
    sway_pair_release_plan_tor = _get_sway_pair_release_tor_plan_on_extflex(
        node.hand,
        motor_id,
        sway_pair_target_ids=raw_sway_pair_target_ids,
        default_tor=default_release_tor,
    )
    sway_pair_release_plan_tor = {
        int(tid): float(sway_pair_release_plan_tor.get(int(tid), default_release_tor))
        for tid in sway_pair_release_plan_sec.keys()
    }
    primary_plan_tor = _compute_primary_release_plan_tor(
        node.hand,
        motor_id,
        primary_target_ids=primary_target_ids,
    )
    thumb_cross_plan_tor = {
        int(tid): float(ASSIST_RELEASE_TOR_THUMB_OPPOSITION_SWAY)
        for tid in thumb_cross_plan_sec.keys()
    }
    release_tor_plan = {}

    def _merge_release_tor(target_id: int, tor_value: float):
        tid = int(target_id)
        tor_v = float(tor_value)
        if tid in release_tor_plan:
            release_tor_plan[tid] = max(float(release_tor_plan[tid]), tor_v)
            return
        release_tor_plan[tid] = tor_v

    for tid in primary_plan_sec.keys():
        _merge_release_tor(int(tid), primary_plan_tor.get(int(tid), default_release_tor))
    for tid in sway_pair_release_plan_sec.keys():
        _merge_release_tor(int(tid), sway_pair_release_plan_tor.get(int(tid), default_release_tor))
    for tid in thumb_cross_plan_sec.keys():
        _merge_release_tor(int(tid), thumb_cross_plan_tor.get(int(tid), default_release_tor))
    for tid in release_end_sec.keys():
        _merge_release_tor(int(tid), release_tor_plan.get(int(tid), default_release_tor))

    release_tor = max(float(v) for v in release_tor_plan.values())
    release_tor_plan_log = {
        int(mid): float(tor)
        for mid, tor in sorted(release_tor_plan.items())
    }
    max_release_sec = max(float(v) for v in release_end_sec.values())
    # Synchronous mode: antagonist release and active motor position control run together.
    node.set_single_motor_position_target(motor_id, target_pos)
    start = time.monotonic()
    last_active_ids = None
    while (time.monotonic() - start) < max_release_sec:
        if node.is_feedback_stale():
            elapsed_now = time.monotonic() - start
            active_ids_now = [
                tid
                for tid, end_sec in release_end_sec.items()
                if float(release_start_sec.get(tid, 0.0)) <= float(elapsed_now) < float(end_sec)
            ]
            return {
                "applied": True,
                "targets": sorted(release_end_sec.keys()),
                "primary_targets": sorted(set(primary_target_ids)),
                "sway_pair_targets": sorted(set(sway_pair_target_ids)),
                "thumb_cross_targets": sorted(set(thumb_cross_plan_sec.keys())),
                "feedback_stale": True,
                "release_sec": float(max_release_sec),
                "primary_release_sec": float(primary_release_sec),
                "primary_start_delay_sec": float(primary_start_delay_sec),
                "sway_pair_release_sec": float(sway_pair_release_sec),
                "sway_pair_release_plan_sec": _normalized_release_plan_text(sway_pair_release_plan_sec),
                "thumb_cross_release_plan_sec": _normalized_release_plan_text(thumb_cross_plan_sec),
                "active_targets_now": sorted(active_ids_now),
                "delta_deg": float(delta_deg),
                "delta_release_profile": str(delta_profile),
                "delta_release_scale": float(delta_scale),
                "release_tor": float(release_tor),
                "release_tor_plan": dict(release_tor_plan_log),
                "thumb_cross_release_tor": float(ASSIST_RELEASE_TOR_THUMB_OPPOSITION_SWAY),
            }

        elapsed = time.monotonic() - start
        active_ids = sorted(
            [
                tid
                for tid, end_sec in release_end_sec.items()
                if float(release_start_sec.get(tid, 0.0)) <= float(elapsed) < float(end_sec)
            ]
        )
        if active_ids != last_active_ids:
            if active_ids:
                overrides = {
                    tid: [0.0, 0.0, float(release_tor_plan.get(tid, default_release_tor)), 0.0, 0.0]
                    for tid in active_ids
                }
                node.set_single_motor_position_target(motor_id, target_pos, overrides=overrides)
            else:
                node.set_single_motor_position_target(motor_id, target_pos)
            last_active_ids = active_ids
        time.sleep(CONTROL_PERIOD_SEC)

    node.set_single_motor_position_target(motor_id, target_pos)
    return {
        "applied": True,
        "targets": sorted(release_end_sec.keys()),
        "primary_targets": sorted(set(primary_target_ids)),
        "sway_pair_targets": sorted(set(sway_pair_target_ids)),
        "thumb_cross_targets": sorted(set(thumb_cross_plan_sec.keys())),
        "feedback_stale": False,
        "release_sec": float(max_release_sec),
        "primary_release_sec": float(primary_release_sec),
        "primary_start_delay_sec": float(primary_start_delay_sec),
        "sway_pair_release_sec": float(sway_pair_release_sec),
        "sway_pair_release_plan_sec": _normalized_release_plan_text(sway_pair_release_plan_sec),
        "thumb_cross_release_plan_sec": _normalized_release_plan_text(thumb_cross_plan_sec),
        "delta_deg": float(delta_deg),
        "delta_release_profile": str(delta_profile),
        "delta_release_scale": float(delta_scale),
        "release_tor": float(release_tor),
        "release_tor_plan": dict(release_tor_plan_log),
        "thumb_cross_release_tor": float(ASSIST_RELEASE_TOR_THUMB_OPPOSITION_SWAY),
    }


def _prompt_select_motor():
    while True:
        raw = input(
            "选择电机编号(1-28)，右手输入 1,16 同步深屈，输入 h 记录快照，replay 按索引回放快照，"
            "r 记录一条状态CSV，z 全部回0，x 退出: "
        ).strip().lower()
        if raw in ("x", "quit", "exit"):
            return "quit", None
        if raw in ("h", "hold", "snapshot"):
            return "snapshot", None
        if raw in ("replay", "restore"):
            return "replay", None
        if raw in ("r", "record"):
            return "record_once", None
        if raw in ("z", "zero"):
            return "zero", None
        if raw.replace("，", ",").replace(",", " ").split() == ["1", "16"]:
            return "pair", None
        try:
            mid = int(raw)
        except ValueError:
            print("输入无效，请输入 1-28 / h / replay / r / z / x")
            continue
        if 1 <= mid <= MOTOR_COUNT:
            return "motor", mid
        print("电机编号超范围，请输入 1-28")


def _prompt_target_position():
    while True:
        raw = input(
            "输入目标位置pos（m 切换电机 / h 记录快照 / replay 按索引回放 / "
            "r 记录一条状态CSV / z 全部回0 / x 退出）: "
        ).strip().lower()
        if raw in ("x", "quit", "exit"):
            return "quit", None
        if raw in ("m", "motor"):
            return "change_motor", None
        if raw in ("h", "hold", "snapshot"):
            return "snapshot", None
        if raw in ("replay", "restore"):
            return "replay", None
        if raw in ("r", "record"):
            return "record_once", None
        if raw in ("z", "zero"):
            return "zero", None
        pos = _to_float_or_none(raw)
        if pos is None:
            print("输入无效，请输入有限的数字位置或 m / h / replay / r / z / x")
            continue
        return "target", pos


def _parse_bool_text(text: str, default: bool = True) -> bool:
    if text is None:
        return default
    value = str(text).strip().lower()
    if value in ("1", "true", "yes", "y", "on", "enable", "enabled"):
        return True
    if value in ("0", "false", "no", "n", "off", "disable", "disabled"):
        return False
    return default


def _capture_motor_snapshot(node: MotorPositionTestNode, source: str) -> MotorSnapshot:
    return MotorSnapshot(
        created_ts=time.time(),
        source=str(source),
        feedback_rows=node.all_motor_feedback(),
    )


def _append_snapshot_and_report(
    snapshot_history: list[MotorSnapshot],
    snapshot_path: Path,
    node: MotorPositionTestNode,
    source: str,
):
    snapshot = _capture_motor_snapshot(node, source=source)
    snapshot_history.append(snapshot)
    saved_ok = True
    save_error = ""
    try:
        _save_snapshot_history(snapshot_path, snapshot_history)
    except Exception as exc:
        saved_ok = False
        save_error = str(exc)

    snapshot_idx = len(snapshot_history)
    _, snapshot_invalid_ids = _snapshot_target_positions(snapshot)
    created_text = _format_wall_time(snapshot.created_ts)
    saved_text = f"已落盘: {snapshot_path}" if saved_ok else f"落盘失败: {save_error}"
    if snapshot_invalid_ids:
        print(
            f"已记录快照#{snapshot_idx} (time={created_text}, source={snapshot.source})，"
            f"但以下电机pos无效，暂不可回放: {snapshot_invalid_ids}。{saved_text}"
        )
    else:
        print(
            f"已记录快照#{snapshot_idx} (time={created_text}, source={snapshot.source})，"
            f"可输入 replay 并按索引执行28电机同步回放。{saved_text}"
        )
    return snapshot


def _print_snapshot_catalog(snapshot_history: list[MotorSnapshot], max_lines: int = 20):
    if not snapshot_history:
        print("暂无可回放快照：请先按 h 记录，或先执行一次角度指令。")
        return
    total = len(snapshot_history)
    start_idx = max(1, total - int(max_lines) + 1)
    print(f"可回放快照索引总数: {total}，以下显示 #{start_idx}..#{total}:")
    for idx in range(start_idx, total + 1):
        snapshot = snapshot_history[idx - 1]
        _, invalid_ids = _snapshot_target_positions(snapshot)
        status = "可回放" if not invalid_ids else f"不可回放(invalid={invalid_ids})"
        print(
            f"  #{idx}: time={_format_wall_time(snapshot.created_ts)}, "
            f"source={snapshot.source}, {status}"
        )


def _prompt_replay_index(snapshot_history: list[MotorSnapshot]):
    if not snapshot_history:
        print("暂无可回放快照：请先按 h 记录，或先执行一次角度指令。")
        return None
    _print_snapshot_catalog(snapshot_history)
    total = len(snapshot_history)
    while True:
        raw = input("输入回放索引号（回车=最新，c=取消）: ").strip().lower()
        if raw in ("c", "cancel", "q", "quit", "x"):
            return None
        if raw == "":
            return total
        try:
            idx = int(raw)
        except ValueError:
            print("输入无效，请输入整数索引号，或回车/c。")
            continue
        if 1 <= idx <= total:
            return idx
        print(f"索引超范围，请输入 1..{total}。")


def _snapshot_target_positions(snapshot: MotorSnapshot):
    rows = list(snapshot.feedback_rows)
    if len(rows) < MOTOR_COUNT:
        rows += [MotorFeedback() for _ in range(MOTOR_COUNT - len(rows))]
    elif len(rows) > MOTOR_COUNT:
        rows = rows[:MOTOR_COUNT]

    target_positions = []
    invalid_ids = []
    for i, fb in enumerate(rows, start=1):
        pos = _to_float_or_none(fb.pos)
        target_positions.append(pos)
        if pos is None:
            invalid_ids.append(i)
    return target_positions, invalid_ids


def _evaluate_replay_reached(node: MotorPositionTestNode, target_positions):
    pos_list = node.all_motor_positions()
    missing_ids = []
    failed_ids = []
    max_err = 0.0

    for i, target in enumerate(target_positions, start=1):
        if target is None:
            missing_ids.append(i)
            failed_ids.append(i)
            continue
        cur = pos_list[i - 1] if (i - 1) < len(pos_list) else None
        if cur is None:
            missing_ids.append(i)
            failed_ids.append(i)
            continue
        err = abs(float(cur) - float(target))
        if err > max_err:
            max_err = err
        if err > ARRIVAL_POS_TOL:
            failed_ids.append(i)

    reached = (not missing_ids) and (not failed_ids)
    return reached, failed_ids, missing_ids, max_err


def _replay_failure_details(node: MotorPositionTestNode, target_positions):
    pos_list = node.all_motor_positions()
    failed_ids = []
    pos_fmt = []
    for i, target in enumerate(target_positions, start=1):
        cur = pos_list[i - 1] if (i - 1) < len(pos_list) else None
        if target is None:
            failed_ids.append(i)
        elif cur is None or abs(float(cur) - float(target)) > ARRIVAL_POS_TOL:
            failed_ids.append(i)
        cur_txt = "None" if cur is None else f"{float(cur):.3f}"
        tgt_txt = "None" if target is None else f"{float(target):.3f}"
        pos_fmt.append(f"m{i}:{cur_txt}/{tgt_txt}")
    return failed_ids, ", ".join(pos_fmt)


def _execute_replay_snapshot(
    node: MotorPositionTestNode,
    snapshot: MotorSnapshot,
    snapshot_index: int | None = None,
):
    snapshot_label = f"#{int(snapshot_index)}" if snapshot_index is not None else "<unknown>"
    snapshot_time = _format_wall_time(snapshot.created_ts)
    target_positions, invalid_ids = _snapshot_target_positions(snapshot)
    if invalid_ids:
        print(f"快照{snapshot_label}不可回放：以下电机pos无效 {invalid_ids}")
        return {
            "result": "snapshot_invalid",
            "elapsed_sec": 0.0,
            "failed_ids": invalid_ids,
            "max_error": None,
        }

    print(f"开始同步位控28电机到快照{snapshot_label}(time={snapshot_time}, source={snapshot.source})...")
    node.set_all_motor_position_targets(target_positions)
    start = time.monotonic()
    ok_frames = 0
    result = "timeout"
    last_failed_ids = []
    last_missing_ids = []
    last_max_err = 0.0
    node.set_watchdog_fallback_enabled(False)
    try:
        while True:
            if node.is_feedback_stale():
                result = "feedback_stale"
                break
            reached, failed_ids, missing_ids, max_err = _evaluate_replay_reached(node, target_positions)
            last_failed_ids = failed_ids
            last_missing_ids = missing_ids
            last_max_err = max_err

            if reached:
                ok_frames += 1
            else:
                ok_frames = 0
            if ok_frames >= ARRIVAL_CONFIRM_FRAMES:
                result = "reached"
                break
            if (time.monotonic() - start) >= REPLAY_SNAPSHOT_TIMEOUT_SEC:
                break
            time.sleep(CONTROL_PERIOD_SEC)
    finally:
        node.set_watchdog_fallback_enabled(True)

    elapsed = float(time.monotonic() - start)
    if result == "reached":
        print(f"快照回放完成：28电机达到目标（{elapsed:.2f}s, max_error={last_max_err:.3f}）。")
    elif result == "feedback_stale":
        node.set_idle_tension()
        print("快照回放中断：反馈超时，已切回默认张紧。")
        failed_ids, pos_fmt = _replay_failure_details(node, target_positions)
        print(f"回放失败电机ID: {failed_ids if failed_ids else '[]'}")
        print(f"当前/目标位置: {pos_fmt}")
    else:
        node.set_idle_tension()
        print(f"快照回放超时（{elapsed:.2f}s），已切回默认张紧。")
        failed_ids, pos_fmt = _replay_failure_details(node, target_positions)
        print(f"回放失败电机ID: {failed_ids if failed_ids else '[]'}")
        print(f"当前/目标位置: {pos_fmt}")

    return {
        "result": result,
        "elapsed_sec": elapsed,
        "failed_ids": list(last_failed_ids),
        "missing_ids": list(last_missing_ids),
        "max_error": float(last_max_err),
    }


class SingleMotorHold:
    """Shared fixed-duration arrival protocol for testing, collection and hold comparisons."""

    def __init__(self, motor_id, target, strategy=DEFAULT_HOLD_STRATEGY, tolerance_deg=ARRIVAL_POS_TOL,
                 *, trim_limit_a=SETTLE_TRIM_LIMIT_A):
        if strategy not in HOLD_STRATEGIES:
            raise ValueError(f"未知收线策略 {strategy}")
        self.motor_id = motor_id
        self.target = target
        self.strategy = strategy
        self.tolerance_deg = tolerance_deg
        self.trim_limit_a = trim_limit_a

    def start(self, node, overrides=None):
        tension = {mid: [0., 0., TENSION_CURRENT_A, 0., 0.] for mid in range(1, MOTOR_COUNT + 1)}
        tension.update(overrides or {})
        self.start_window()
        if self.strategy == "T0":
            node.set_idle_tension_with_overrides(tension)
            self.initial = None
        else:
            del tension[self.motor_id]
            self.initial = node.set_single_motor_position_target(self.motor_id, self.target, overrides=tension)
        self.current = self.initial
        return self.initial

    def start_window(self):
        # Staged shallow flexion starts its full window once the deep flexor joins.
        self.started_at = time.monotonic()
        self.freeze_at = self.started_at + TENSION_SEC - FROZEN_HOLD_SEC
        self.hold_max_error_deg = 0.
        self.last_trim_ts = None

    def update(self, node, ts, error):
        if self.strategy != "T2" or ts < self.started_at + SETTLE_TENSION_SEC or ts >= self.freeze_at:
            return
        if self.last_trim_ts is not None and ts <= self.last_trim_ts:
            return
        dt = ts - self.last_trim_ts if self.last_trim_ts is not None else 0.
        self.last_trim_ts = ts
        if not 0 < dt <= INTEGRAL_MAX_INTERVAL_SEC or time.monotonic() - ts > INTEGRAL_MAX_INTERVAL_SEC:
            return
        if abs(error) <= min(SETTLE_ERROR_DEG, self.tolerance_deg):
            return
        limit = SINGLE_MOTOR_INTEGRAL_ERROR_LIMIT_DEG
        change = SETTLE_KI * max(-limit, min(limit, error)) * dt
        lower = max(-SINGLE_MOTOR_INTEGRAL_LIMIT_A, self.initial - self.trim_limit_a)
        upper = min(SINGLE_MOTOR_INTEGRAL_LIMIT_A, self.initial + self.trim_limit_a)
        with node._lock:
            if time.monotonic() >= self.freeze_at:
                return
            idx = self.motor_id - 1
            command = node.command_matrix[idx]
            if command[0] != self.target or command[3] != node.defaults_hand["kp"][idx] or command[3] <= 0:
                raise RuntimeError("T2 主动电机已退出位置保持，停止微调")
            self.current = max(lower, min(upper, self.current + change))
            command[2] = self.current


def checked_feedback(node, stage):
    feedback, received_at = node.get_all_motor_feedback_sample()
    if time.monotonic() - received_at > FEEDBACK_STALE_SEC:
        raise RuntimeError(f"{stage}期间反馈超时")
    invalid = [mid for mid, fb in enumerate(feedback, start=1)
               if fb.pos is None or not math.isfinite(fb.pos) or fb.error != 0]
    if len(feedback) != MOTOR_COUNT or invalid:
        raise RuntimeError(f"{stage}期间电机反馈无效或有故障，反馈共 {len(feedback)} 路，异常通道 {invalid}")
    return feedback, received_at


def wait_for_tension(node, hold=None, *, duration_sec=TENSION_SEC):
    deadline = (hold.started_at if hold else time.monotonic()) + duration_sec
    while rclpy.ok():
        feedback, ts = checked_feedback(node, "张紧")
        if hold is not None and ts >= hold.freeze_at:
            error = abs(hold.target - feedback[hold.motor_id - 1].pos)
            hold.hold_max_error_deg = max(hold.hold_max_error_deg, error)
        if ts >= deadline:
            return feedback, ts
        if hold is not None:
            hold.update(node, ts, hold.target - feedback[hold.motor_id - 1].pos)
        time.sleep(CONTROL_PERIOD_SEC if hold else LEGACY_CONTROL_PERIOD_SEC)
    raise RuntimeError("ROS 已关闭，停止张紧")


def _settle_after_tension(node, motor_id, target, initial, tolerance, check_feedback):
    """Trim the held command using fresh samples only. The motion integrator is already off."""
    start = time.monotonic()
    previous = None
    stable_since = None
    current = initial
    lower = max(-SINGLE_MOTOR_INTEGRAL_LIMIT_A, initial - SETTLE_TRIM_LIMIT_A)
    upper = min(SINGLE_MOTOR_INTEGRAL_LIMIT_A, initial + SETTLE_TRIM_LIMIT_A)
    while time.monotonic() - start < SETTLE_TIMEOUT_SEC:
        time.sleep(CONTROL_PERIOD_SEC)
        if check_feedback is not None:
            check_feedback()
        if node.is_feedback_stale():
            return "feedback_stale", current
        fb, ts = node.get_motor_feedback_sample(motor_id)
        if fb.pos is None or fb.error != 0:
            return "feedback_invalid", current
        if ts < start + SETTLE_TENSION_SEC or ts == previous:
            continue
        dt = ts - previous if previous is not None else 0.0
        previous = ts
        if not 0 < dt <= INTEGRAL_MAX_INTERVAL_SEC:
            stable_since = None
            continue
        error = target - fb.pos
        if abs(error) <= min(SETTLE_ERROR_DEG, tolerance):
            if stable_since is None:
                stable_since, low, high = ts, fb.pos, fb.pos
            low, high = min(low, fb.pos), max(high, fb.pos)
            if high - low > SETTLE_SPAN_DEG:
                stable_since, low, high = ts, fb.pos, fb.pos
            elif ts - stable_since >= SETTLE_STABLE_SEC:
                return "reached", current
            continue
        stable_since = None
        limit = SINGLE_MOTOR_INTEGRAL_ERROR_LIMIT_DEG
        error = min(limit, max(-limit, error))
        current = min(upper, max(lower, current + SETTLE_KI * error * dt))
        with node._lock:
            node.command_matrix[motor_id - 1][2] = current
    return "settle_timeout", current


def _execute_single_motor_to_target(node: MotorPositionTestNode, motor_id: int, target_pos: float, *,
                                    on_reached=None, moving_overrides=None, tolerance_deg=ARRIVAL_POS_TOL,
                                    check_feedback=None, on_tension=None, speed_deg_s=SINGLE_MOTOR_SPEED_DEG_S,
                                    accel_deg_s2=SINGLE_MOTOR_ACCEL_DEG_S2, motion_ki=None, release_ki=None,
                                    velocity_ff_scale=SINGLE_MOTOR_VELOCITY_FF_SCALE, phase_ki=None,
                                    antagonist_current_a=ANTAGONIST_RELEASE_CURRENT_A, direct_position=False,
                                    payout_limits_deg=None):
    start = time.monotonic()
    result = "feedback_stale"
    last_err = None
    reached_pos = None
    held_current = None
    ramp = None
    if motor_id in FLEXOR_MOTOR_IDS_BY_HAND[node.hand]:
        tolerance_deg = min(tolerance_deg, INTERACTIVE_ARRIVAL_TOL_DEG)
    arrival_current = arrival_sec = arrival_feedback_ts = settled_pos = None
    confirmation_span = None
    previous = None
    node.set_watchdog_fallback_enabled(False)
    try:
        if not node.is_feedback_stale():
            # Collection callbacks and auxiliary motors do not change the active motor's trajectory.
            initial = node.get_motor_feedback(motor_id)
            if (initial.pos is None or not math.isfinite(initial.pos) or initial.error != 0
                    or not math.isfinite(target_pos)):
                raise RuntimeError(f"M{motor_id:02d} 起点反馈或目标无效，取消运动")
            ramp = PositionRamp(initial.pos, target_pos, speed_deg_s=speed_deg_s,
                                accel_deg_s2=accel_deg_s2, motion_ki=motion_ki, release_ki=release_ki,
                                velocity_ff_scale=velocity_ff_scale, phase_ki=phase_ki,
                                direct_position=direct_position)
            timeout = SINGLE_MOTOR_TIMEOUT_SEC + ramp.duration
            node.set_single_motor_position_target(motor_id, target_pos, moving=True, ramp=ramp,
                                                  overrides=moving_overrides, antagonist_current_a=antagonist_current_a,
                                                  payout_limits_deg=payout_limits_deg)
            _, last_sample_time = node.get_motor_feedback_sample(motor_id)
            ok_frames = 0
            result = "timeout"
            while time.monotonic() - start < timeout:
                if check_feedback is not None:
                    check_feedback()
                if node.is_feedback_stale():
                    result = "feedback_stale"
                    break
                check_flexor_stop(node)
                if moving_overrides:
                    feedback, sample_time = node.get_all_motor_feedback_sample()
                    invalid = [mid for mid in (motor_id, *moving_overrides)
                               if feedback[mid - 1].pos is None or feedback[mid - 1].error != 0]
                    if invalid:
                        raise RuntimeError(f"辅助位控期间反馈无效或有故障，通道 {invalid}")
                    fb = feedback[motor_id - 1]
                else:
                    fb, sample_time = node.get_motor_feedback_sample(motor_id)
                if sample_time > last_sample_time:
                    last_sample_time = sample_time
                    valid = fb.pos is not None and fb.error == 0
                    last_err = abs(fb.pos - target_pos) if valid else None
                    target_ts = ramp.first_command_ts if direct_position else ramp.final_ts
                    final = target_ts is not None and sample_time >= target_ts
                    ok_frames = ok_frames + 1 if final and last_err is not None and last_err <= tolerance_deg else 0
                    if ok_frames == 1:
                        first_confirmed_ts = sample_time
                    if ok_frames >= ARRIVAL_CONFIRM_FRAMES:
                        confirmation_span = sample_time - first_confirmed_ts
                        reached_pos = fb.pos
                        arrival_feedback_ts = sample_time
                        arrival_sec = time.monotonic() - start
                        if on_reached is None:
                            held_current = node.set_single_motor_position_target(motor_id, target_pos)
                            arrival_current = held_current
                            if (getattr(node, "use_time_integral", False) and SETTLE_KI > 0
                                    and node.defaults_hand["ki"][motor_id - 1] > 0):
                                if on_tension is not None:
                                    on_tension()
                                result, held_current = _settle_after_tension(
                                    node, motor_id, target_pos, held_current, tolerance_deg, check_feedback
                                )
                                settled_pos = node.get_motor_feedback(motor_id).pos
                                last_err = abs(target_pos - settled_pos) if settled_pos is not None else None
                                break
                        else:
                            arrival_current = fb.updated_integral_a
                            held_current = on_reached()
                        result = "reached"
                        break
                time.sleep(CONTROL_PERIOD_SEC)
            # A guard can trip during the final sleep. Releasing output clears its reason.
            if result == "timeout":
                check_flexor_stop(node)
    finally:
        if result != "reached":
            previous = node.set_all_zero_output()
        node.set_watchdog_fallback_enabled(True)

    return {
        "result": result,
        "target_pos": float(target_pos),
        "position_error": last_err,
        "reached_pos": reached_pos,
        "arrival_integral_a": arrival_current,
        "arrival_feedback_ts": arrival_feedback_ts,
        "arrival_sec": arrival_sec,
        "planned_peak_deg_s": ramp.speed if ramp else None,
        "planned_duration_sec": ramp.duration if ramp else None,
        "confirmation_span_sec": confirmation_span,
        "settled_pos": settled_pos,
        "held_current_a": held_current,
        "timeout_integral_a": previous[motor_id - 1][2] if result in ("timeout", "settle_timeout") and previous else None,
        "elapsed_sec": float(time.monotonic() - start),
        "post_fb": node.get_motor_feedback(motor_id),
    }


def _all_reached_zero(node: MotorPositionTestNode):
    pos_list = node.all_motor_positions()
    available = [p for p in pos_list if p is not None]
    if not available:
        return False
    for p in available:
        if abs(float(p)) > ARRIVAL_POS_TOL:
            return False
    return True


def _zero_failure_details(node: MotorPositionTestNode):
    pos_list = node.all_motor_positions()
    failed_ids = []
    for i, p in enumerate(pos_list, start=1):
        if p is None:
            failed_ids.append(i)
            continue
        if abs(float(p)) > ARRIVAL_POS_TOL:
            failed_ids.append(i)
    pos_fmt = ", ".join(
        [f"m{i+1}:{('None' if p is None else f'{float(p):.3f}')}" for i, p in enumerate(pos_list)]
    )
    return failed_ids, pos_fmt


def _zero_sway_motor_ids(hand: str):
    return sorted(
        int(mid)
        for mid in ASSIST_DURATION_CATEGORY.get(hand, {}).get("sway", set())
        if 1 <= int(mid) <= MOTOR_COUNT
    )


def _zero_flexor_motor_ids(hand: str):
    category = ASSIST_DURATION_CATEGORY.get(hand, {})
    return sorted(
        int(mid)
        for mid in set(category.get("flexor", set()))
        if 1 <= int(mid) <= MOTOR_COUNT
    )


def _execute_replay_all_zero(node: MotorPositionTestNode):
    print("开始全部回0...")
    zero_start = None
    ok_frames = 0
    result = "timeout"
    sway_motor_ids = _zero_sway_motor_ids(node.hand)
    flexor_motor_ids = _zero_flexor_motor_ids(node.hand)
    node.set_watchdog_fallback_enabled(False)
    try:
        pre_release_total_sec = max(float(ZERO_SWAY_RELEASE_SEC), float(ZERO_FLEXOR_RELEASE_SEC))
        if pre_release_total_sec > 0.0 and (sway_motor_ids or flexor_motor_ids):
            if sway_motor_ids:
                print(
                    "回0前侧摆放线: "
                    f"motors={sway_motor_ids}, tor={ZERO_SWAY_RELEASE_TOR_A:.3f}A, "
                    f"duration={ZERO_SWAY_RELEASE_SEC:.3f}s"
                )
            if flexor_motor_ids:
                print(
                    "回0前屈肌放线: "
                    f"motors={flexor_motor_ids}, tor={ZERO_FLEXOR_RELEASE_TOR_A:.3f}A, "
                    f"duration={ZERO_FLEXOR_RELEASE_SEC:.3f}s"
                )

            release_start = time.monotonic()
            while (time.monotonic() - release_start) < pre_release_total_sec:
                if node.is_feedback_stale():
                    result = "feedback_stale"
                    break
                elapsed = time.monotonic() - release_start
                overrides = {}
                if sway_motor_ids and elapsed < float(ZERO_SWAY_RELEASE_SEC):
                    for mid in sway_motor_ids:
                        overrides[int(mid)] = [0.0, 0.0, float(ZERO_SWAY_RELEASE_TOR_A), 0.0, 0.0]
                if flexor_motor_ids and elapsed < float(ZERO_FLEXOR_RELEASE_SEC):
                    for mid in flexor_motor_ids:
                        cur_row = overrides.get(int(mid))
                        cur = float(cur_row[2]) if cur_row is not None else 0.0
                        overrides[int(mid)] = [
                            0.0,
                            0.0,
                            max(cur, float(ZERO_FLEXOR_RELEASE_TOR_A)),
                            0.0,
                            0.0,
                        ]
                # Keep all motors in zero position-control during pre-release,
                # then override flexor/sway motors to pure release rows.
                node.set_all_zero_control_with_overrides(overrides)
                time.sleep(CONTROL_PERIOD_SEC)

        if result != "feedback_stale":
            node.set_all_zero_control()
            zero_start = time.monotonic()
            while True:
                if node.is_feedback_stale():
                    result = "feedback_stale"
                    break
                if _all_reached_zero(node):
                    ok_frames += 1
                else:
                    ok_frames = 0
                if ok_frames >= ARRIVAL_CONFIRM_FRAMES:
                    result = "reached"
                    break
                if (time.monotonic() - zero_start) >= RETURN_ZERO_TIMEOUT_SEC:
                    break
                time.sleep(CONTROL_PERIOD_SEC)
    finally:
        node.set_watchdog_fallback_enabled(True)
    node.set_idle_tension()
    elapsed = (
        time.monotonic() - zero_start
        if zero_start is not None
        else 0.0
    )
    if result == "reached":
        print(f"全部回0完成：已达到阈值（{elapsed:.2f}s）并切回默认张紧。")
    elif result == "feedback_stale":
        print("全部回0中断：反馈超时，已切回默认张紧。")
        failed_ids, pos_fmt = _zero_failure_details(node)
        print(f"回0失败电机ID: {failed_ids if failed_ids else '[]'}")
        print(f"当前28个电机位置: {pos_fmt}")
    else:
        print(f"全部回0超时（{elapsed:.2f}s），已切回默认张紧。")
        failed_ids, pos_fmt = _zero_failure_details(node)
        print(f"回0失败电机ID: {failed_ids if failed_ids else '[]'}")
        print(f"当前28个电机位置: {pos_fmt}")
    return result


def _zero_profile(node, profile, confirm_motor_ids):
    # Ring-only startup checks a subset of channels and keeps the original confirmation protocol.
    if profile is None:
        return getattr(node, "zero_profile", DEFAULT_ZERO_PROFILE) if confirm_motor_ids is None else "R0"
    return profile


def _default_zero_tolerance(node, profile):
    return getattr(node, "zero_tolerance_deg", ZERO_TOLERANCE_DEG) if profile in ("R1", "C") else ZERO_TOLERANCE_DEG


ZERO_HOLD_ERRORS = {
    "hold_outside": "保持期间电机超差或反馈异常",
    "hold_unstable": "保持结束时未通过稳定性检查",
}


def _execute_all_zero(node: MotorPositionTestNode, *, release=False, check_feedback=None, profile=None,
                      tolerance_deg=None, confirm_motor_ids=None, ramp_limits=None, timeout_sec=ZERO_TIMEOUT_SEC,
                      raise_on_stall=False):
    profile = _zero_profile(node, profile, confirm_motor_ids)
    if tolerance_deg is None:
        tolerance_deg = _default_zero_tolerance(node, profile)
    feedback = ZeroFeedback(tolerance_deg, motor_ids=confirm_motor_ids)
    confirmations = ZERO_CONFIRMATIONS if profile == "R0" else ZERO_STABLE_FRAMES
    scope = "全手" if len(feedback.motor_ids) == MOTOR_COUNT else "、".join(f"M{mid:02d}" for mid in feedback.motor_ids)
    print(f"开始全部回0（{profile}），目标绝对位置 0°，检查 {scope}，到位容差 ±{tolerance_deg:g}°。")
    if profile == "C":
        speed, accel = C_ZERO_RAMP_LIMITS
        print(f"C 组同步轨迹 {speed:g}°/s、{accel:g}°/s²，R1 积分补偿。")
    release_flexors = profile in ("R1", "C") and getattr(node, "flexor_release_resume", False)
    if release_flexors:
        print(f"{node.hand} 四指屈肌各自进入 ±{tolerance_deg:g}° 或连续有效反馈跨过 0° 后完全释放，各指伸肌稳定到位后独立恢复本指 R1，"
              f"{scope} 到位后保持检查 {FLEXOR_RELEASE_HOLD_SEC:g} 秒。")
    # Combo collection uses a slower timer outside homing. Keep its movement rate.
    restore_period = None
    if release_flexors and node.control_period_sec != CONTROL_PERIOD_SEC:
        restore_period = node.publish_timer.timer_period_ns
        node.publish_timer.timer_period_ns = round(CONTROL_PERIOD_SEC * 1e9)
    hold_deadline = None
    start = time.monotonic()
    result = "feedback_stale"
    node.set_watchdog_fallback_enabled(False)
    try:
        if rclpy.ok() and not node.is_feedback_stale():
            options = {"ramp_limits": ramp_limits} if ramp_limits is not None else {}
            node.start_absolute_zero(tolerance_deg=tolerance_deg, confirm_motor_ids=feedback.motor_ids,
                                     profile=profile, **options)
            while rclpy.ok():
                feedback = node.absolute_zero_feedback()
                if node.is_feedback_stale():
                    break
                if check_feedback is not None:
                    check_feedback()
                if isinstance(feedback, FourFingerZero) and feedback.stop_reason:
                    result = "guard_stop"
                    break
                now = time.monotonic()
                if hold_deadline is not None:
                    # Motion toward zero can temporarily widen the stability window.
                    if any(not feedback.at_zero(*feedback.motors[mid - 1]) for mid in feedback.motor_ids):
                        result = "hold_outside"
                        break
                    if now >= hold_deadline:
                        result = "reached" if feedback.consecutive >= confirmations else "hold_unstable"
                        break
                elif feedback.consecutive >= confirmations:
                    if not release_flexors:
                        result = "reached"
                        break
                    hold_deadline = now + FLEXOR_RELEASE_HOLD_SEC
                    print(f"{scope} 到位（{now - start:.2f}s），开始保持检查。")
                elif now - start >= timeout_sec:
                    result = "timeout"
                    break
                time.sleep(CONTROL_PERIOD_SEC)

    finally:
        elapsed = time.monotonic() - start
        if release or result != "reached":
            node.set_all_zero_output()
        try:
            if release and rclpy.ok():
                time.sleep(ZERO_OUTPUT_RELEASE_SEC)
        finally:
            node.set_watchdog_fallback_enabled(True)
            if restore_period is not None:
                node.publish_timer.timer_period_ns = restore_period

    if result == "reached":
        action = "已释放输出，即将退出。" if release else "继续保持 0°。"
        print(f"绝对零位确认通过（{elapsed:.2f}s），{action}")
    elif result in ZERO_HOLD_ERRORS:
        print(f"{ZERO_HOLD_ERRORS[result]}，已释放输出。")
    elif result == "guard_stop":
        print(f"{feedback.stop_reason}，已释放输出。")
    elif result == "timeout":
        print(f"绝对零位确认超时（{elapsed:.2f}s），已释放输出。")
    else:
        print("全部回0中断：反馈已超时或 ROS 已关闭，已清除位置控制指令。")
    print(feedback.report())
    if result == "guard_stop" and raise_on_stall and feedback.stalled:
        raise MotorStall(feedback.stop_reason)
    return result


def _print_motor_defaults(hand_defaults, motor_id: int, velocity_ff_scale=None):
    idx = motor_id - 1
    velocity = (f"配置值 {hand_defaults['vel'][idx]:g}" if velocity_ff_scale is None
                else f"规划速度 × {velocity_ff_scale:g}")
    release = ""
    if INTERACTIVE_RELEASE_KI is not None and hand_defaults["ki"][idx] > 0:
        release = f"释放Ki={INTERACTIVE_RELEASE_KI:g} A/(°·s)，快速释放到零截止, "
    print(
        f"默认参数 motor={motor_id}: "
        f"vel={velocity}, "
        f"tor_active={hand_defaults['ki'][idx]:g}, "
        f"累积Ki={hand_defaults['ki'][idx] * INTEGRAL_REFERENCE_HZ:g} A/(°·s), {release}"
        f"kp={float(hand_defaults['kp'][idx])}, kd={float(hand_defaults['kd'][idx])}, "
        f"idle_tor={float(hand_defaults['tor'][idx])}"
    )


def single_motor_limits(hand, motor_id):
    """Use the flexor-cycle limits only on the six tested right-hand channels."""
    if hand == "right" and motor_id in RIGHT_ZERO_FLEXORS:
        return RIGHT_FLEXOR_SPEED_DEG_S, RIGHT_FLEXOR_ACCEL_DEG_S2
    return SINGLE_MOTOR_SPEED_DEG_S, SINGLE_MOTOR_ACCEL_DEG_S2


def _execute_interactive_target(node, motor_id, target, velocity_ff_scale, hold_strategy):
    speed, accel = single_motor_limits(node.hand, motor_id)
    hold = SingleMotorHold(motor_id, target, hold_strategy, INTERACTIVE_ARRIVAL_TOL_DEG)

    def on_reached():
        checked_feedback(node, "张紧前")
        return hold.start(node)

    start = time.monotonic()
    result = _execute_single_motor_to_target(
        node, motor_id, target, tolerance_deg=INTERACTIVE_ARRIVAL_TOL_DEG,
        speed_deg_s=speed, accel_deg_s2=accel,
        antagonist_current_a=INTERACTIVE_RELEASE_CURRENT_A[node.hand],
        release_ki=INTERACTIVE_RELEASE_KI, velocity_ff_scale=velocity_ff_scale, on_reached=on_reached,
    )
    if result["result"] == "reached":
        try:
            feedback, _ = wait_for_tension(node, hold)
        except (RuntimeError, KeyboardInterrupt):
            node.set_all_zero_output()
            raise
        final = feedback[motor_id - 1]
        result.update(post_fb=final, settled_pos=final.pos, held_current_a=hold.current,
                      final_error_deg=abs(final.pos - target), hold_max_error_deg=hold.hold_max_error_deg,
                      elapsed_sec=time.monotonic() - start)
    return result


def _run_interactive_loop(
    node: MotorPositionTestNode,
    defaults_hand,
    snapshot_history: list[MotorSnapshot],
    snapshot_path: Path,
    velocity_ff_scale=SINGLE_MOTOR_VELOCITY_FF_SCALE,
    hold_strategy=DEFAULT_HOLD_STRATEGY,
):
    while True:
        act, motor_id = _prompt_select_motor()
        if act == "quit":
            _execute_all_zero(node, release=True)
            return
        if act == "snapshot":
            _append_snapshot_and_report(
                snapshot_history,
                snapshot_path,
                node,
                source="manual_h(select_menu)",
            )
            continue
        if act == "record_once":
            node.record_motor_feedback_once(reason="manual_r(select_menu)")
            continue
        if act == "replay":
            replay_idx = _prompt_replay_index(snapshot_history)
            if replay_idx is not None:
                _execute_replay_snapshot(
                    node,
                    snapshot_history[replay_idx - 1],
                    snapshot_index=replay_idx,
                )
            continue
        if act == "zero":
            _execute_all_zero(node)
            continue

        paired = act == "pair"
        if paired and node.hand != "right":
            print("左手 M01、M16 不是这两条深屈肌，未启用双指模式。")
            continue
        selected = PAIR_IDS if paired else (motor_id,)
        if paired:
            print("右手 M01 + M16 双指模式，输入一个公共绝对目标（−600° 至 0°）。")
            motor_id = "1,16"
        for mid in selected:
            _print_motor_defaults(defaults_hand, mid, None if paired else velocity_ff_scale)

        while True:
            for mid in selected:
                _print_feedback("当前反馈", mid, node.get_motor_feedback(mid))

            cmd_act, target_pos = _prompt_target_position()
            if cmd_act == "quit":
                _execute_all_zero(node, release=True)
                return
            if cmd_act == "zero":
                _execute_all_zero(node)
                break
            if cmd_act == "snapshot":
                _append_snapshot_and_report(
                    snapshot_history,
                    snapshot_path,
                    node,
                    source=f"manual_h(motor={motor_id})",
                )
                continue
            if cmd_act == "record_once":
                node.record_motor_feedback_once(reason=f"manual_r(motor={motor_id})")
                continue
            if cmd_act == "replay":
                replay_idx = _prompt_replay_index(snapshot_history)
                if replay_idx is not None:
                    _execute_replay_snapshot(
                        node,
                        snapshot_history[replay_idx - 1],
                        snapshot_index=replay_idx,
                    )
                continue
            if cmd_act == "change_motor":
                node.set_idle_tension()
                break

            if paired:
                _execute_deep_flex_pair(node, target_pos)
                continue
            try:
                result = _execute_interactive_target(node, motor_id, target_pos, velocity_ff_scale, hold_strategy)
            except RuntimeError as exc:
                print(f"单电机测试中止，{exc}，已将全部输出置 0。")
                if not rclpy.ok():
                    return
                continue
            post_fb = result["post_fb"]
            print(
                f"执行结果: {result['result']}, target_pos={result['target_pos']}, "
                f"position_error={result['position_error']}, elapsed={result['elapsed_sec']:.2f}s"
            )
            _print_feedback("收线后反馈" if result["result"] == "reached" else "停止后反馈", motor_id, post_fb)
            if result["result"] == "reached":
                final_error = result["final_error_deg"]
                status = "超差" if final_error > INTERACTIVE_ARRIVAL_TOL_DEG else "容差内"
                active = ("主动电机纯电流张紧" if hold_strategy == "T0" else
                          f"主动电机保持目标，冻结补偿 {result['held_current_a']:+.4f} A")
                print(f"{hold_strategy} {active}，收线位移 {post_fb.pos - result['reached_pos']:+.3f}°，"
                      f"最终绝对误差 {final_error:.3f}°（{status}）。")
                if node.hand == "right" and motor_id in RIGHT_ZERO_FLEXORS and hold_strategy == "T2":
                    worst = result["hold_max_error_deg"]
                    print(f"T2 末秒采样最大绝对误差 {worst:.3f}°，"
                          + ("超差" if worst > INTERACTIVE_ARRIVAL_TOL_DEG else "通过"))
            elif result["result"] == "timeout":
                print(f"到位超时，释放前积分补偿 {result['timeout_integral_a']:+.4f} A，已将全部输出置 0。")
            else:
                print("未到位或异常，已将全部输出置 0。")


def _hold_zero_output_until_exit(node: MotorPositionTestNode):
    print("已进入安全锁定模式：全部电流已置0，不接受任何动作。按 Ctrl+C 退出。")
    while True:
        node.set_all_zero_output()
        time.sleep(0.2)


def _parse_args():
    parser = argparse.ArgumentParser(description="Single-motor position test for Y-hand.")
    parser.add_argument("--hand", required=True, choices=["left", "right"])
    parser.add_argument("--hold-strategy", type=str.upper, choices=HOLD_STRATEGIES, default=DEFAULT_HOLD_STRATEGY,
                        help="After single-motor arrival: T0 current, T1 frozen integral, T2 bounded trim (default).")
    parser.add_argument("--velocity-ff-scale", type=float, default=SINGLE_MOTOR_VELOCITY_FF_SCALE,
                        help="Interactive single-motor MIT velocity scale (0 to 1).")
    parser.add_argument("--defaults-path", default="", help="Path to motor defaults (JSON or legacy Python).")
    parser.add_argument("--pretighten", action="store_true", help="Home and hold until interrupted.")
    parser.add_argument("--zero-timeout", type=float, default=ZERO_TIMEOUT_SEC)
    parser.add_argument("--zero-tolerance", type=float)
    parser.add_argument("--snapshot-path", default="")
    parser.add_argument("--cmd-topic", default="")
    parser.add_argument("--feedback-topic", default="")
    parser.add_argument(
        "--motor-feedback-csv-path",
        default="auto",
        help=(
            "Motor feedback CSV path or directory. Supports {hand}/{pid}/{timestamp}. "
            "Use auto for script-local default directory."
        ),
    )
    parser.add_argument(
        "--assist-enable",
        default="false",
        help="Legacy compatibility argument for single-motor tests.",
    )
    args = parser.parse_args()
    if args.pretighten:
        if args.zero_tolerance is None:
            args.zero_tolerance = INTERACTIVE_ZERO_TOLERANCE_DEG[args.hand]
        if any(not math.isfinite(v) or v <= 0 for v in (args.zero_timeout, args.zero_tolerance)):
            parser.error("回零超时和容差必须为正有限数")
    if not 0.0 <= args.velocity_ff_scale <= 1.0:
        parser.error("--velocity-ff-scale 必须在 0 到 1 之间")
    return args


def _spin_node(node: Node):
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        return
    except KeyboardInterrupt:
        return


def _pretighten(node, args):
    """Start from released output and keep the confirmed C position until shutdown."""
    ok, message = node.check_topic_safety(timeout_sec=12.)
    if not ok:
        raise RuntimeError(message)
    if node.count_publishers(node.cmd_topic) != 1 or node.count_publishers(node.feedback_topic) != 1:
        raise RuntimeError("预张紧需要唯一的指令和反馈发布者")
    if not node.wait_feedback(timeout_sec=6.):
        raise RuntimeError("预张紧未收到电机反馈")
    checked_feedback(node, "预张紧启动")
    node.publish_timer.reset()
    status = _execute_all_zero(node, tolerance_deg=args.zero_tolerance, timeout_sec=args.zero_timeout,
                               check_feedback=lambda: checked_feedback(node, "预张紧"))
    if status != "reached":
        raise RuntimeError(f"预张紧回零失败（{status}）")
    node.set_watchdog_fallback_enabled(False)
    while rclpy.ok():
        checked_feedback(node, "预张紧保持")
        feedback = node.absolute_zero_feedback()
        if feedback.stop_reason:
            raise RuntimeError(feedback.stop_reason)
        time.sleep(CONTROL_PERIOD_SEC)


def main():
    args = _parse_args()
    script_dir = Path(__file__).resolve().parent
    defaults_path = (
        Path(args.defaults_path)
        if args.defaults_path
        else script_dir.parent / "config" / "motor_parameter.json"
    )
    snapshot_path = (
        Path(args.snapshot_path).expanduser()
        if args.snapshot_path
        else (script_dir / f"motor_position_snapshots_{args.hand}.json")
    )
    snapshot_history = [] if args.pretighten else _load_snapshot_history(snapshot_path)
    if defaults_path.suffix.lower() == ".json":
        defaults = _load_defaults_from_json(defaults_path, single_motor=True)
    else:
        defaults = _load_defaults_from_py(defaults_path)
    defaults_hand = defaults[args.hand]
    tor_safety_violations = _validate_tor_pair_safety(args.hand, defaults_hand["tor"])
    runtime_defaults_hand = defaults_hand
    if tor_safety_violations:
        runtime_defaults_hand = copy.deepcopy(defaults_hand)
        runtime_defaults_hand["tor"] = [0.0] * MOTOR_COUNT
        runtime_defaults_hand["tor_active"] = [0.0] * MOTOR_COUNT
        runtime_defaults_hand["ki"] = [0.0] * MOTOR_COUNT

    cmd_topic, feedback_topic = _topics_for_hand(args.hand)
    if args.cmd_topic:
        cmd_topic = args.cmd_topic
    if args.feedback_topic:
        feedback_topic = args.feedback_topic
    if _parse_bool_text(args.assist_enable, default=False):
        print("旧版辅助开关仅供兼容，单电机控制按肌肉配对规则执行。")

    current_limit = zero_current_limit(defaults_path) if defaults_path.suffix.lower() == ".json" else .5
    if args.pretighten:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO if args.pretighten else SignalHandlerOptions.SIGTERM)
    node = MotorPositionTestNode(
        hand=args.hand,
        cmd_topic=cmd_topic,
        feedback_topic=feedback_topic,
        defaults_hand=runtime_defaults_hand,
        node_name=f"yhand_pretighten_{args.hand}" if args.pretighten else None,
        motor_feedback_csv_path=str(args.motor_feedback_csv_path),
        use_time_integral=True,
        flexor_current_limit=current_limit,
        **hand_zero_options(args.hand, current_limit),
    )
    if args.pretighten:
        node.publish_timer.cancel()
    if tor_safety_violations or args.pretighten:
        node.set_all_zero_output()
    else:
        node.set_idle_tension()
    spin_thread = threading.Thread(target=_spin_node, args=(node,), daemon=True)
    spin_thread.start()

    try:
        if tor_safety_violations:
            _print_tor_safety_violations(args.hand, tor_safety_violations)
            if args.pretighten:
                raise RuntimeError("预张紧参数检查失败")
            _hold_zero_output_until_exit(node)
            return

        if args.pretighten:
            return _pretighten(node, args)

        ok, msg = node.check_topic_safety(timeout_sec=12.0)
        if not ok:
            print(f"错误: {msg}")
            return

        if not node.wait_feedback(timeout_sec=6.0):
            cmd_pub = node.count_publishers(cmd_topic)
            cmd_sub = node.count_subscribers(cmd_topic)
            fb_pub = node.count_publishers(feedback_topic)
            fb_sub = node.count_subscribers(feedback_topic)
            print(
                "错误: 启动后未收到反馈数据，请检查设备与话题连接。"
                f"\n当前话题状态: {cmd_topic} pubs={cmd_pub}, subs={cmd_sub}; "
                f"{feedback_topic} pubs={fb_pub}, subs={fb_sub}"
            )
            return

        zero_tol = _default_zero_tolerance(node, node.zero_profile)
        print(
            f"进入电机位置测试模式 hand={args.hand}, cmd_topic={cmd_topic}, feedback_topic={feedback_topic}\n"
            f"电机参数配置: {defaults_path}\n"
            f"指令频率 {1 / node.control_period_sec:g} Hz，回零时间积分 Ki={ZERO_KI:g} A/(°·s)\n"
            f"单电机运动按反馈间隔积分，误差绝对值 ≥{SINGLE_MOTOR_INTEGRAL_ERROR_LIMIT_DEG:g}° 时"
            f"按 {SINGLE_MOTOR_INTEGRAL_ERROR_LIMIT_DEG:g}° 和 {INTEGRAL_MIN_WEIGHT:.0%} 权重积分，"
            f"逐渐接近目标时线性增加积分权重，≤{INTEGRAL_FULL_ERROR_DEG:g}° 时使用完整 Ki。\n"
            f"右手四指屈肌单电机上限 {RIGHT_FLEXOR_SPEED_DEG_S:g}°/s、{RIGHT_FLEXOR_ACCEL_DEG_S2:g}°/s²，"
            f"其他单电机上限 {SINGLE_MOTOR_SPEED_DEG_S:g}°/s，{SINGLE_MOTOR_ACCEL_DEG_S2:g}°/s²，"
            f"MIT 速度前馈比例 {args.velocity_ff_scale:g}\n"
            f"屈肌运动时伸肌 +{FLEXOR_PAYOUT_A:g} A，首次进入 ±3° 后停放线，稳定到位后 −0.05 A 张紧。\n"
            "伸肌主动放线截止位置为深屈及单屈 +500°、浅屈 +200°，拇指不变。\n"
            f"其他交互运动期间: 直接拮抗电机以 {INTERACTIVE_RELEASE_CURRENT_A[args.hand]:+.2f} A 放线，"
            "拇指对掌时由短伸、长伸、外展和内收放线，其余非主动电机为 0 A\n"
            f"单电机到位后: {args.hold_strategy}，非主动电机以 {TENSION_CURRENT_A:.2f} A 张紧，"
            f"{TENSION_SEC:g} 秒后复检\n"
            f"快照文件: {snapshot_path} (已加载 {len(snapshot_history)} 条)\n"
            "快照: 仅在输入 h 时记录并落盘；输入 replay 可按索引回放\n"
            "状态CSV: 每次输入 r 记录一条当前28电机反馈状态\n"
            f"单电机到位判定: |error|<={INTERACTIVE_ARRIVAL_TOL_DEG:g}° 且连续 {ARRIVAL_CONFIRM_FRAMES} 次新反馈检查, "
            f"单电机超时 {SINGLE_MOTOR_TIMEOUT_SEC}s（另加轨迹时长）, "
            f"快照回放超时 {REPLAY_SNAPSHOT_TIMEOUT_SEC}s"
            f"\n全部回0（{node.zero_profile}）28 路同时回零，最终 |pos|<={zero_tol:g}° 且 error=0，"
            f"连续 {ZERO_STABLE_FRAMES} 帧，逐路极差 ≤{ZERO_STABLE_SPAN_DEG:g}°，超时 {ZERO_TIMEOUT_SEC:g}s"
        )
        _run_interactive_loop(
            node,
            defaults_hand,
            snapshot_history=snapshot_history,
            snapshot_path=snapshot_path,
            velocity_ff_scale=args.velocity_ff_scale,
            hold_strategy=args.hold_strategy,
        )
    except KeyboardInterrupt:
        if not tor_safety_violations and not args.pretighten:
            print("收到 Ctrl+C，执行全部回0后退出。")
            _execute_all_zero(node, release=True)
    finally:
        if args.pretighten and rclpy.ok() and not node.publish_timer.is_canceled():
            # A process-group SIGINT can also be forwarded by the launch parent.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            node.set_all_zero_output()
            time.sleep(ZERO_OUTPUT_RELEASE_SEC)
        node.close_motor_feedback_csv()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=1.0)


if __name__ == "__main__":
    if DEVICES_MSG_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Cannot import devices_pkg.msg. Please source ROS2 workspace before running."
        ) from DEVICES_MSG_IMPORT_ERROR
    main()
