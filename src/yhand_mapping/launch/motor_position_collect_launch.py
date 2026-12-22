from pathlib import Path
from runpy import run_path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def _launch_setup(context):
    hand = LaunchConfiguration("target_hand").perform(context).strip().lower()
    finger = LaunchConfiguration("finger").perform(context)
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
    shared_launch = Path(__file__).resolve().with_name("motor_position_test_launch.py")
    actions = run_path(str(shared_launch))["motor_position_actions"]
    # Left index uses measured or user-entered boundaries, including in ordered mode.
    interactive = hand == "left" and finger == "index"
    return actions(hand, "motor_position_collect", script_args,
                   use_terminal=interactive or not (index_stabilize or ordered_only))


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("target_hand", default_value="left", choices=["left", "right"]),
        DeclareLaunchArgument("finger", default_value="index", description="thumb/index/middle/ring/little."),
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
                              description="Append to an existing order CSV. Defaults to shallow_then_deep when supplied."),
        DeclareLaunchArgument("start_group", default_value="1",
                              description="First group in the selected flexion order, numbered from 1."),
        DeclareLaunchArgument("combo_model", default_value="linear", choices=["linear", "quadratic_interaction"],
                              description="Extensor position model for combo_test."),
        DeclareLaunchArgument("combo_extensor_mode", default_value="position", choices=["position", "tension"],
                              description="Drive M11 to the model target or measure it under tension for combo_test."),
        DeclareLaunchArgument("boundary_path", default_value="", description="Override workspace boundary_models.json."),
        DeclareLaunchArgument("motor_endpoints", default_value="", description="JSON map of signed motor endpoints."),
        DeclareLaunchArgument("output_dir", default_value="", description="Directory for collection CSV files."),
        OpaqueFunction(function=_launch_setup),
    ])
