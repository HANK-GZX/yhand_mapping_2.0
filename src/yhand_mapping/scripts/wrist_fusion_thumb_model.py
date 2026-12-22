"""Thumb MLP inference and its control parameters for wrist and finger fusion."""

import importlib.util
import json
import re
from pathlib import Path

import numpy as np

from hand_motor_map import MOTOR_COUNT, LEFT_TO_RIGHT_MOTOR_MAP, RIGHT_TO_LEFT_MOTOR_MAP, model_motor_ids_csv

try:
    import torch
    import torch.nn as nn
except ImportError as exc:  # pragma: no cover
    torch = None
    nn = None
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None


LEFT_HAND_GLOVE_SLICE = slice(8, 28)
RIGHT_HAND_GLOVE_SLICE = slice(28, 48)
DEFAULT_THUMB_CHECKPOINT = Path(
    "mp_right", "thumb_delta_multihead_masked", "best_thumb_prev_m_target_q_mlp.pt"
)


MOTOR_FEEDBACK_LIMITS_LEFT = {6: (-50.0, 500.0),
 4: (-600.0, 50.0),
 27: (-150.0, 100.0),
 7: (-50.0, 500.0),
 8: (-100.0, 150.0),
 14: (-600.0, 50.0),
 3: (-600.0, 50.0),
 25: (-50.0, 500.0),
 28: (-50.0, 50.0),
 1: (-50.0, 50.0),
 15: (-600.0, 50.0),
 16: (-600.0, 50.0),
 23: (-50.0, 500.0),
 2: (-600.0, 50.0),
 24: (-50.0, 50.0),
 9: (-50.0, 50.0),
 17: (-600.0, 50.0),
 21: (-50.0, 50.0),
 10: (-50.0, 500.0),
 22: (-50.0, 50.0),
 13: (-600.0, 50.0),
 11: (-50.0, 500.0),
 20: (-50.0, 50.0),
 18: (-50.0, 50.0)}

MOTOR_FEEDBACK_LIMITS_RIGHT = {20: (-50.0, 500.0),
 18: (-400.0, 50.0),
 13: (-200.0, 400.0),
 21: (-50.0, 500.0),
 22: (-100.0, 400.0),
 28: (-400.0, 50.0),
 17: (-500.0, 50.0),
 11: (-50.0, 500.0),
 14: (-100.0, 100.0),
 15: (-100.0, 100.0),
 1: (-500.0, 50.0),
 2: (-500.0, 50.0),
 9: (-50.0, 500.0),
 16: (-500.0, 50.0),
 10: (-100.0, 100.0),
 23: (-100.0, 100.0),
 3: (-500.0, 50.0),
 7: (-50.0, 50.0),
 24: (-50.0, 500.0),
 8: (-50.0, 50.0),
 27: (-500.0, 50.0),
 25: (-50.0, 500.0),
 6: (-50.0, 50.0),
 4: (-50.0, 50.0)}


class Standardizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.std = np.where(self.std < 1e-8, 1.0, self.std).astype(np.float32)

    @classmethod
    def from_dict(cls, d):
        return cls(mean=np.array(d["mean"], dtype=np.float32), std=np.array(d["std"], dtype=np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return (x * self.std + self.mean).astype(np.float32)


if nn is not None:
    class PrevMTargetQMLP(nn.Module):
        def __init__(self, in_dim: int, out_dim: int, hidden_dims, dropout: float = 0.0):
            super().__init__()
            layers = []
            prev = int(in_dim)
            for h_raw in hidden_dims:
                h = int(h_raw)
                layers.append(nn.Linear(prev, h))
                layers.append(nn.LayerNorm(h))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(float(dropout)))
                prev = h
            layers.append(nn.Linear(prev, int(out_dim)))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)
else:
    class PrevMTargetQMLP:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "Cannot build model because torch/torch.nn is unavailable. "
                f"Import error: {TORCH_IMPORT_ERROR}"
            )


def _parse_csv_ints(raw: str):
    vals = [v.strip() for v in str(raw).split(",") if v.strip()]
    return [int(v) for v in vals]


def _parse_bool_arg(raw: str, arg_name: str):
    v = str(raw).strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid value for {arg_name}: {raw!r}, expected true/false")


def _validate_motor_ids(ids, arg_name):
    if not ids:
        raise ValueError(f"{arg_name} must not be empty")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicated motor ids in {arg_name}: {ids}")
    for mid in ids:
        if mid < 1 or mid > 28:
            raise ValueError(f"Invalid motor id {mid} in {arg_name}, expected in [1, 28]")


def _validate_q_indices(ids, arg_name):
    if not ids:
        raise ValueError(f"{arg_name} must not be empty")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicated q indices in {arg_name}: {ids}")
    for qi in ids:
        if qi < 0 or qi >= 20:
            raise ValueError(f"Invalid glove20 index {qi} in {arg_name}, expected in [0, 19]")


def _load_defaults_from_py(defaults_path: Path, hand: str):
    spec = importlib.util.spec_from_file_location("prev_m_target_q_defaults_dynamic", str(defaults_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load defaults file: {defaults_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    defaults = getattr(mod, "DEFAULTS", None)
    if defaults is None or hand not in defaults:
        raise RuntimeError(f"DEFAULTS or hand '{hand}' not found in {defaults_path}")

    hand_defaults = defaults[hand]
    out = {}
    for key, fallback in (("vel", 0.0), ("kp", 500.0), ("kd", 10.0), ("tor", -0.03)):
        values = list(hand_defaults.get(key, []))
        if len(values) < MOTOR_COUNT:
            values += [fallback] * (MOTOR_COUNT - len(values))
        elif len(values) > MOTOR_COUNT:
            values = values[:MOTOR_COUNT]
        out[key] = [float(v) for v in values]

    tor_active_values = list(hand_defaults.get("tor_active", out["tor"]))
    if len(tor_active_values) < MOTOR_COUNT:
        tor_active_values += [out["tor"][i] for i in range(len(tor_active_values), MOTOR_COUNT)]
    elif len(tor_active_values) > MOTOR_COUNT:
        tor_active_values = tor_active_values[:MOTOR_COUNT]
    out["tor_active"] = [float(v) for v in tor_active_values]
    return out


def _parse_motor_feedback_limits_json(raw_json: str, arg_name: str):
    text = str(raw_json).strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except Exception as exc:
        raise ValueError(f"Invalid JSON for {arg_name}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{arg_name} must be a JSON object: {{\"motor_id\": [lo, hi], ...}}")

    limits = {}
    for motor_id_raw, bound in parsed.items():
        try:
            motor_id = int(motor_id_raw)
        except Exception as exc:
            raise ValueError(f"{arg_name} has non-integer motor id key: {motor_id_raw!r}") from exc
        if not isinstance(bound, (list, tuple)) or len(bound) != 2:
            raise ValueError(f"{arg_name} motor {motor_id} must map to [lo, hi], got: {bound!r}")
        lo = float(bound[0])
        hi = float(bound[1])
        if lo > hi:
            raise ValueError(f"{arg_name} motor {motor_id} has invalid range: lo={lo} > hi={hi}")
        limits[motor_id] = (lo, hi)
    return limits


def _parse_hand_index_offset_map_json(raw_json: str, arg_name: str, id_name: str, lo: int, hi: int):
    text = str(raw_json).strip()
    if not text:
        return {"left": {}, "right": {}}
    try:
        parsed = json.loads(text)
    except Exception as exc:
        raise ValueError(f"Invalid JSON for {arg_name}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            f"{arg_name} must be JSON object: "
            "{\"left\": {\"0\": 0.0}, \"right\": {\"0\": 0.0}}"
        )

    out = {"left": {}, "right": {}}
    for hand_raw, offset_map in parsed.items():
        hand = str(hand_raw).strip().lower()
        if hand not in ("left", "right"):
            raise ValueError(f"{arg_name} has unsupported hand key: {hand_raw!r}, expected left/right")
        if not isinstance(offset_map, dict):
            raise ValueError(f"{arg_name}[{hand}] must be an object mapping {id_name}->offset")
        parsed_map = {}
        for idx_raw, off_raw in offset_map.items():
            try:
                idx = int(idx_raw)
            except Exception as exc:
                raise ValueError(f"{arg_name}[{hand}] has invalid {id_name} key: {idx_raw!r}") from exc
            if idx < lo or idx > hi:
                raise ValueError(f"{arg_name}[{hand}] {id_name} out of range: {idx}, expected [{lo},{hi}]")
            parsed_map[idx] = float(off_raw)
        out[hand] = parsed_map
    return out


def _parse_q_offset_map_json(raw_json: str, arg_name: str):
    return _parse_hand_index_offset_map_json(
        raw_json=raw_json,
        arg_name=arg_name,
        id_name="q_index",
        lo=0,
        hi=19,
    )


def _parse_motor_cmd_offset_map_json(raw_json: str, arg_name: str):
    return _parse_hand_index_offset_map_json(
        raw_json=raw_json,
        arg_name=arg_name,
        id_name="motor_id",
        lo=1,
        hi=28,
    )


def _mirror_motors_left_to_right(motor_ids):
    return [int(LEFT_TO_RIGHT_MOTOR_MAP.get(int(mid), int(mid))) for mid in motor_ids]


def _mirror_motors_right_to_left(motor_ids):
    return [int(RIGHT_TO_LEFT_MOTOR_MAP.get(int(mid), int(mid))) for mid in motor_ids]


def _build_motor_pos_limit_map(hand: str, limits_left=None, limits_right=None):
    hand_norm = str(hand).strip().lower()
    if hand_norm == "left":
        raw_limits = dict(MOTOR_FEEDBACK_LIMITS_LEFT if limits_left is None else limits_left)
        mode = "left_default" if limits_left is None else "left_cli_override"
    elif hand_norm == "right":
        raw_limits = dict(MOTOR_FEEDBACK_LIMITS_RIGHT if limits_right is None else limits_right)
        mode = "right_default" if limits_right is None else "right_cli_override"
    else:
        raise RuntimeError(f"Unsupported hand for motor limits: {hand!r}")

    limits = {}
    for mid, bound in raw_limits.items():
        lo = float(bound[0])
        hi = float(bound[1])
        if lo > hi:
            raise RuntimeError(f"Invalid limit for motor {mid}: lo={lo} > hi={hi}")
        limits[int(mid)] = (lo, hi)
    return limits, mode


def _infer_mlp_dims_from_state_dict(state_dict):
    linear_items = []
    for key, value in state_dict.items():
        match = re.fullmatch(r"net\.(\d+)\.weight", str(key))
        shape = getattr(value, "shape", None)
        if match is None or shape is None or len(shape) != 2:
            continue
        linear_items.append((int(match.group(1)), int(shape[0]), int(shape[1])))
    linear_items.sort(key=lambda item: item[0])
    if len(linear_items) < 1:
        raise RuntimeError("Cannot infer MLP structure from checkpoint: no net.<idx>.weight tensors found")
    in_dim = int(linear_items[0][2])
    hidden_dims = [int(item[1]) for item in linear_items[:-1]]
    out_dim = int(linear_items[-1][1])
    return in_dim, hidden_dims, out_dim


def _parse_index_col(col: str, prefix: str, dim: int, kind: str):
    if not isinstance(col, str) or not col.startswith(prefix):
        return None
    suffix = col[len(prefix):]
    try:
        idx = int(suffix)
    except Exception as exc:
        raise RuntimeError(f"Cannot parse {kind} column index from {col!r}") from exc
    if idx < 0 or idx >= int(dim):
        raise RuntimeError(f"{kind} column out of range for dim={dim}: {col!r}")
    return idx


def _load_prev_m_target_q_mlp_model(ckpt_path: Path, device: str):
    if torch is None:
        raise RuntimeError(
            "Cannot import torch. Please install torch in the same Python used by launch.\n"
            f"Import error: {TORCH_IMPORT_ERROR}"
        )
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location=device)
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"Unsupported checkpoint type: {type(ckpt)}")

    required_keys = ["config", "model_state", "x_scaler", "y_scaler"]
    missing = [k for k in required_keys if k not in ckpt]
    if missing:
        raise RuntimeError(f"Checkpoint missing keys: {missing}")

    cfg = dict(ckpt["config"])
    q_dim = int(cfg.get("q_dim", 4))
    m_dim = int(cfg.get("m_dim", 6))
    dropout = float(cfg.get("dropout", 0.0))
    history_m_prefix = str(cfg.get("history_m_prefix", "history_m_"))
    target_q_prefix = str(cfg.get("target_q_prefix", "target_q_"))
    target_m_prefix = str(cfg.get("target_m_prefix", "target_m_"))

    input_cols = list(
        ckpt.get(
            "input_cols",
            [f"{history_m_prefix}{i}" for i in range(m_dim)]
            + [f"{target_q_prefix}{i}" for i in range(q_dim)],
        )
    )
    target_m_cols = list(ckpt.get("target_m_cols", [f"{target_m_prefix}{i}" for i in range(m_dim)]))

    state_dict = ckpt["model_state"]
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Checkpoint model_state must be dict, got {type(state_dict)}")

    in_dim, hidden_dims, out_dim = _infer_mlp_dims_from_state_dict(state_dict)
    if len(input_cols) != in_dim:
        raise RuntimeError(f"Input column count mismatch: len(input_cols)={len(input_cols)} vs model in_dim={in_dim}")
    if len(target_m_cols) != out_dim:
        raise RuntimeError(
            f"Target column count mismatch: len(target_m_cols)={len(target_m_cols)} vs model out_dim={out_dim}"
        )

    x_scaler = Standardizer.from_dict(ckpt["x_scaler"])
    y_scaler = Standardizer.from_dict(ckpt["y_scaler"])
    if len(x_scaler.mean) != in_dim:
        raise RuntimeError(f"x_scaler dim mismatch: {len(x_scaler.mean)} vs model in_dim={in_dim}")
    if len(y_scaler.mean) != out_dim:
        raise RuntimeError(f"y_scaler dim mismatch: {len(y_scaler.mean)} vs model out_dim={out_dim}")

    input_plan = []
    for col in input_cols:
        history_idx = _parse_index_col(col, history_m_prefix, m_dim, "history motor")
        if history_idx is not None:
            input_plan.append(("history_m", history_idx, col))
            continue
        target_q_idx = _parse_index_col(col, target_q_prefix, q_dim, "target q")
        if target_q_idx is not None:
            input_plan.append(("target_q", target_q_idx, col))
            continue
        raise RuntimeError(
            f"Unsupported input column {col!r}. Expected prefixes "
            f"{history_m_prefix!r} or {target_q_prefix!r}."
        )

    target_plan = []
    for col in target_m_cols:
        target_idx = _parse_index_col(col, target_m_prefix, m_dim, "target motor")
        if target_idx is None:
            raise RuntimeError(f"Unsupported target column {col!r}. Expected prefix {target_m_prefix!r}.")
        target_plan.append((target_idx, col))

    model = PrevMTargetQMLP(
        in_dim=in_dim,
        out_dim=out_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Incompatible checkpoint for current MLP definition: {ckpt_path}. "
            "Please export with net Linear/LayerNorm/GELU/Dropout blocks matching this runtime."
        ) from exc
    model.eval()

    return {
        "model": model,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "q_dim": q_dim,
        "m_dim": m_dim,
        "input_cols": input_cols,
        "target_m_cols": target_m_cols,
        "input_plan": input_plan,
        "target_plan": target_plan,
        "hidden_dims": hidden_dims,
        "dropout": dropout,
        "architecture": ckpt.get("architecture", "MLP over one history motor frame plus target_q"),
    }


def build_thumb_spec(args, hand: str, script_dir: Path):
    def thumb_arg(name, alias, default):
        return (
            str(getattr(args, name, "")).strip()
            or str(getattr(args, alias, "")).strip()
            or default
        )

    enabled = _parse_bool_arg(thumb_arg("thumb_enable", "enable_model", "true"), "--enable-thumb")
    mirror = _parse_bool_arg(
        thumb_arg("thumb_mirror_right_from_left", "mirror_right_from_left", str(hand == "left")),
        "--thumb-mirror-right-from-left",
    )
    if not enabled:
        return {"enabled": False}

    checkpoint = thumb_arg("thumb_model_ckpt", "model_ckpt", str(script_dir / DEFAULT_THUMB_CHECKPOINT))
    motor_ids = _parse_csv_ints(
        thumb_arg("thumb_model_motor_ids", "model_motor_ids", model_motor_ids_csv("right", "thumb"))
    )
    q_indices = _parse_csv_ints(thumb_arg("thumb_q_indices", "q_indices", "0,1,2,3"))
    _validate_motor_ids(motor_ids, "--thumb-model-motor-ids")
    _validate_q_indices(q_indices, "--thumb-q-indices")
    return {
        "enabled": True,
        "model_ckpt": checkpoint,
        "motor_ids": motor_ids,
        "q_indices": q_indices,
        "mirror_right_from_left": mirror,
    }


def load_thumb_model(spec: dict, hand: str, device: str):
    motor_ids = list(spec["motor_ids"])
    if spec["mirror_right_from_left"]:
        if hand == "right":
            motor_ids = _mirror_motors_left_to_right(motor_ids)
        else:
            motor_ids = _mirror_motors_right_to_left(motor_ids)

    model_bundle = _load_prev_m_target_q_mlp_model(Path(spec["model_ckpt"]), device)
    q_indices = list(spec["q_indices"])

    if len(q_indices) != int(model_bundle["q_dim"]):
        raise ValueError(
            f"thumb: input dim mismatch len(q_indices)={len(q_indices)} vs q_dim={model_bundle['q_dim']}"
        )
    if len(motor_ids) != int(model_bundle["m_dim"]):
        raise ValueError(
            f"thumb: output dim mismatch len(motor_ids)={len(motor_ids)} vs m_dim={model_bundle['m_dim']}"
        )

    model_bundle.update(
        ckpt=str(spec["model_ckpt"]),
        q_indices=q_indices,
        motor_ids=motor_ids,
        last_history_m=np.zeros(model_bundle["m_dim"], dtype=np.float32),
        last_target_q=np.zeros(model_bundle["q_dim"], dtype=np.float32),
        last_pred_m=np.zeros(len(model_bundle["target_m_cols"]), dtype=np.float32),
        last_cmd_pos=np.zeros(model_bundle["m_dim"], dtype=np.float32),
    )
    return model_bundle


def build_model_input(bundle: dict, history_m: np.ndarray, target_q: np.ndarray):
    values = []
    for kind, idx, _col in bundle["input_plan"]:
        if kind == "history_m":
            values.append(float(history_m[int(idx)]))
        elif kind == "target_q":
            values.append(float(target_q[int(idx)]))
        else:
            raise RuntimeError(f"Unsupported input plan kind: {kind!r}")
    return np.asarray(values, dtype=np.float32).reshape(1, -1)
