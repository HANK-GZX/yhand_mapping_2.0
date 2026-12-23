import json
import math
import os
import shutil
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction, Shutdown, TimerAction
from launch.substitutions import LaunchConfiguration

CONTROL_SCRIPT_START_DELAY_SEC = 1.5
MOTOR_COUNT = 28


def _load_yhand_dev_config(config_var_name: str) -> str:
    hand = {"config_dev1": "left", "config_dev2": "right"}[config_var_name]
    config_file = Path(__file__).resolve().parent.parent / "config" / "devices" / f"{hand}_hand_device_config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    lines = [f"PC_IP: {config['pc_ip']}", f"SN: {config['sn']}", "Boards:"]
    for board in config["boards"]:
        lines.extend([f"  - Id: {board['id']}", f"    IP: {board['ip']}"])
        if "port" in board:
            lines.append(f"    Port: {board['port']}")
    return "\n".join(lines) + "\n"


def _hand_runtime_info(hand: str):
    if hand == "left":
        return {
            "config_var": "config_dev1",
            "driver_node_name": "y_hand_left_data_collection_node",
            "feedback_topic": "/yhand_left_feedback",
            "command_topic": "/yhand_left_cmd",
        }
    if hand == "right":
        return {
            "config_var": "config_dev2",
            "driver_node_name": "y_hand_right_data_collection_node",
            "feedback_topic": "/yhand_right_feedback",
            "command_topic": "/yhand_right_cmd",
        }
    raise ValueError(f"Unsupported target_hand={hand}, expected 'left' or 'right'.")


def _bool_from_launch_arg(value: str) -> bool:
    v = value.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean launch arg value: {value!r}")


def _glove_actions(context, joint_topic, skeleton_topic):
    if LaunchConfiguration("start_glove_node").perform(context) == "false":
        return []

    # No shutdown action on publisher exit. Missing MANUS data leaves empty result fields.
    publisher = Path(__file__).resolve().parents[1] / "scripts" / "minimal_example_dual_stream_commented.py"
    glove = ExecuteProcess(
        cmd=["python3", "-u", str(publisher), "--ros-args",
             "-r", f"/glove_joint_data:={joint_topic}",
             "-r", f"/glove_joint_data_raw_skeleton:={skeleton_topic}"],
        name="glove_publisher",
        output="screen",
    )
    return [glove]


def _thumb_actions(context, hand):
    # Thumb uses the data_collection driver and terminal, independent of the
    # four-finger motor_position_actions API.
    target_finger = "thumb"
    info = _hand_runtime_info(hand)
    package = Path(__file__).resolve().parents[1]
    scripts_dir = package / "scripts"
    collect_script = scripts_dir / "motor_position_collect_manus.py"
    boundary = LaunchConfiguration("boundary_path").perform(context)
    boundary_path = (Path(boundary).expanduser() if boundary else
                     scripts_dir / "motor_test_logs" / "workspace_boundaries" / hand / "boundary_models.json")
    if not boundary_path.is_file():
        raise FileNotFoundError(f"Thumb boundary for {hand} missing: {boundary_path}")
    if json.loads(boundary_path.read_text(encoding="utf-8")).get("hand") != hand:
        raise ValueError(f"Thumb boundary hand mismatch: {boundary_path}")

    # Same 28-channel limit and source as motor_position_test_launch.py.
    defaults_file = package / "config" / "motor_parameter.json"
    motor_parameters = json.loads(defaults_file.read_text(encoding="utf-8"))
    current_limit = motor_parameters.get("max_current_limit_a") if isinstance(motor_parameters, dict) else None
    if type(current_limit) not in (int, float) or not math.isfinite(current_limit) or current_limit <= 0:
        raise ValueError(f"{defaults_file}: max_current_limit_a must be a finite positive number")
    current_limits = json.dumps([float(current_limit)] * MOTOR_COUNT)
    dev_config = _load_yhand_dev_config(info["config_var"])

    driver_process = ExecuteProcess(
        cmd=[
            "ros2",
            "run",
            "devices_pkg",
            "Y_Hand_Node",
            info["driver_node_name"],
            info["feedback_topic"],
            info["command_topic"],
            dev_config,
            "--ros-args", "-p", f"max_current_limit:={current_limits}",
        ],
        name=info["driver_node_name"],
        output="screen",
        on_exit=Shutdown(reason="launch is shutting down"),
    )

    glove_actions = _glove_actions(context, LaunchConfiguration("glove_topic").perform(context),
                                  LaunchConfiguration("glove_raw_skeleton_topic").perform(context))
    collect_cmd = [
        "python3",
        "-u",
        str(collect_script),
        "--hand",
        hand,
        "--target-finger",
        target_finger,
        "--cmd-topic",
        info["command_topic"],
        "--feedback-topic",
        info["feedback_topic"],
        "--glove-topic",
        LaunchConfiguration("glove_topic").perform(context),
        "--glove-raw-skeleton-topic",
        LaunchConfiguration("glove_raw_skeleton_topic").perform(context),
        "--manual-supplement-after-run",
        LaunchConfiguration("manual_supplement_after_run").perform(context),
    ]
    collect_cmd.extend(["--boundary-path", str(boundary_path)])
    resume = LaunchConfiguration("resume_csv").perform(context)
    if resume:
        collect_cmd.extend(["--resume", "true", "--resume-file", resume])
    output_dir = LaunchConfiguration("output_dir").perform(context)
    if output_dir:
        collect_cmd.extend(["--output-dir", output_dir])

    terminal_mode_raw = LaunchConfiguration("collect_in_terminal").perform(context).strip().lower()
    if terminal_mode_raw not in ("auto", "1", "0", "true", "false", "yes", "no", "on", "off"):
        raise ValueError(
            "Invalid collect_in_terminal. Expected one of: auto/true/false"
        )
    display_available = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    gnome_terminal = shutil.which("gnome-terminal")

    if terminal_mode_raw == "auto":
        use_gnome_terminal = (gnome_terminal is not None) and display_available
    else:
        use_gnome_terminal = _bool_from_launch_arg(terminal_mode_raw)
        if use_gnome_terminal and gnome_terminal is None:
            raise RuntimeError(
                "collect_in_terminal=true but gnome-terminal not found. "
                "Please install gnome-terminal or set collect_in_terminal:=false."
            )
        if use_gnome_terminal and (not display_available):
            raise RuntimeError(
                "collect_in_terminal=true but DISPLAY/WAYLAND_DISPLAY is not available. "
                "Please set collect_in_terminal:=false to run without GUI terminal."
            )

    collect_process_cmd = collect_cmd
    collect_runner = "direct"
    if use_gnome_terminal:
        collect_process_cmd = [
            gnome_terminal,
            "--wait",
            "--title",
            f"data_collection_{hand}",
            "--",
            *collect_cmd,
        ]
        collect_runner = "gnome-terminal"
    elif terminal_mode_raw == "auto":
        if gnome_terminal is None:
            collect_runner = "direct(auto:no-gnome-terminal)"
        elif not display_available:
            collect_runner = "direct(auto:no-display)"

    collect_process = ExecuteProcess(
        cmd=collect_process_cmd,
        name=f"data_collection_{hand}",
        output="screen",
        on_exit=Shutdown(reason="launch is shutting down"),
    )

    return [
        LogInfo(
            msg=(
                f"[motor_position_collect_manus] target_hand={hand}, "
                f"target_finger={target_finger}, "
                f"driver_node={info['driver_node_name']}, "
                f"start_glove_node={LaunchConfiguration('start_glove_node').perform(context)}, "
                f"manual_supplement_after_run={LaunchConfiguration('manual_supplement_after_run').perform(context)}, "
                f"collect_runner={collect_runner}"
            )
        ),
        driver_process,
        *glove_actions,
        TimerAction(period=CONTROL_SCRIPT_START_DELAY_SEC, actions=[collect_process]),
    ]


def _launch_setup(context):
    hand = LaunchConfiguration("target_hand").perform(context).strip().lower()
    finger = (LaunchConfiguration("finger").perform(context)
              or LaunchConfiguration("target_finger").perform(context))
    if finger == "thumb":
        return _thumb_actions(context, hand)

    script_args = ["--finger", finger] if finger else []
    for name in ("boundary_path", "motor_endpoints", "output_dir"):
        value = LaunchConfiguration(name).perform(context)
        if value:
            script_args.extend([f"--{name.replace('_', '-')}", value])
    side_only = LaunchConfiguration("side_only").perform(context) == "true"
    combo_test = LaunchConfiguration("combo_test").perform(context) == "true"
    flexion_order = LaunchConfiguration("flexion_order").perform(context)
    resume_csv = LaunchConfiguration("resume_csv", default="").perform(context)
    if resume_csv:
        script_args.extend(["--resume-csv", resume_csv])
        if flexion_order == "all":
            flexion_order = "shallow_then_deep"
    ordered_only = flexion_order != "all"
    start_group = int(LaunchConfiguration("start_group", default="1").perform(context))
    if start_group < 1 or (start_group != 1 and not ordered_only):
        raise ValueError("start_group 必须为正整数，指定恢复组号时需选择单一 flexion_order")
    stabilize_mode = LaunchConfiguration("index_stabilize").perform(context)
    hold_strategy = LaunchConfiguration("hold_strategy").perform(context)
    if hold_strategy != "auto":
        if ordered_only or combo_test or stabilize_mode == "true":
            raise ValueError("hold_strategy requires an ordinary or side-only single sweep")
        script_args.extend(["--hold-strategy", hold_strategy])
    dual_flexor = finger in ("index", "middle")
    if ordered_only and (not dual_flexor or side_only or combo_test):
        raise ValueError("A single flexion_order requires an index or middle sweep without side_only or combo_test")
    full_sweep = dual_flexor and not (side_only or combo_test or ordered_only)
    if stabilize_mode == "true" and not full_sweep and not resume_csv:
        raise ValueError("index_stabilize requires a complete index or middle sweep")
    index_stabilize = full_sweep and stabilize_mode != "false" and hold_strategy == "auto"
    combo_model = LaunchConfiguration("combo_model").perform(context)
    extensor_mode = LaunchConfiguration("combo_extensor_mode").perform(context)
    if index_stabilize:
        script_args.append("--index-stabilize")
    if ordered_only:
        script_args.extend(["--flexion-order", flexion_order, "--start-group", str(start_group)])
    if combo_test:
        if hand != "right" or finger != "index" or side_only:
            raise ValueError("combo_test requires target_hand:=right, finger:=index and side_only:=false")
        script_args.extend(["--combo-test", "--combo-model", combo_model, "--combo-extensor-mode", extensor_mode])
    elif combo_model != "linear" or extensor_mode != "position":
        raise ValueError("combo_model and combo_extensor_mode require combo_test:=true")
    elif side_only:
        script_args.append("--side-only")
    launch_dir = str(Path(__file__).resolve().parent)
    if launch_dir not in sys.path:
        sys.path.insert(0, launch_dir)
    from motor_position_test_launch import motor_position_actions
    # Left index uses measured or user-entered boundaries, including in ordered mode.
    interactive = hand == "left" and finger == "index"
    joint_topic = LaunchConfiguration("glove_topic").perform(context)
    skeleton_topic = LaunchConfiguration("glove_raw_skeleton_topic").perform(context)
    script_args.extend(["--glove-topic", joint_topic, "--glove-raw-skeleton-topic", skeleton_topic])
    motor_actions = motor_position_actions(hand, "motor_position_collect_manus", script_args,
                            use_terminal=interactive or not (index_stabilize or ordered_only))
    return [*_glove_actions(context, joint_topic, skeleton_topic), *motor_actions]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("target_hand", default_value="left", choices=["left", "right"]),
        DeclareLaunchArgument("finger", default_value="", description="Override target_finger."),
        DeclareLaunchArgument("target_finger", default_value="index", description="thumb/index/middle/ring/little."),
        DeclareLaunchArgument("side_only", default_value="false", choices=["true", "false"],
                              description="Collect adduction and abduction only."),
        DeclareLaunchArgument("hold_strategy", default_value="auto", choices=["auto", "T0", "T1", "T2"],
                              description="auto uses T2 for single sweeps and preserves index and middle sequencing. "
                                          "Explicit T0/T1/T2 run single sweeps only."),
        DeclareLaunchArgument("combo_test", default_value="false", choices=["true", "false"],
                              description="Validate right index flexion/extension combo."),
        DeclareLaunchArgument("index_stabilize", default_value="auto", choices=["auto", "true", "false"],
                              description="Run stabilized single sweeps and both flexor orders for either index or middle finger."),
        DeclareLaunchArgument("flexion_order", default_value="all",
                              choices=["all", "deep_then_shallow", "shallow_then_deep"],
                              description="Collect only the selected index or middle flexor order, or use the normal sweep."),
        DeclareLaunchArgument("resume_csv", default_value="",
                              description="Resume a thumb or flexion session directory or samples.csv. Flexion defaults to shallow_then_deep."),
        DeclareLaunchArgument("start_group", default_value="1",
                              description="First group in the selected flexion order, numbered from 1."),
        DeclareLaunchArgument("combo_model", default_value="linear", choices=["linear", "quadratic_interaction"],
                              description="Extensor position model for combo_test."),
        DeclareLaunchArgument("combo_extensor_mode", default_value="position", choices=["position", "tension"],
                              description="Drive M11 to the model target or measure it under tension for combo_test."),
        DeclareLaunchArgument("boundary_path", default_value="", description="Override workspace boundary_models.json."),
        DeclareLaunchArgument("motor_endpoints", default_value="", description="JSON map of signed motor endpoints."),
        DeclareLaunchArgument("output_dir", default_value="", description="Directory for collection CSV files."),
        DeclareLaunchArgument("start_glove_node", default_value="true", choices=["true", "false"],
                              description="Start the MANUS publisher. Disable if one is already running."),
        DeclareLaunchArgument("glove_topic", default_value="/glove_joint_data"),
        DeclareLaunchArgument("glove_raw_skeleton_topic", default_value="/glove_joint_data_raw_skeleton"),
        DeclareLaunchArgument("collect_in_terminal", default_value="true",
                              description="Thumb collection terminal, matching data_collection_launch."),
        DeclareLaunchArgument("manual_supplement_after_run", default_value="true",
                              description="Thumb manual supplement after automatic sampling."),
        OpaqueFunction(function=_launch_setup),
    ])
