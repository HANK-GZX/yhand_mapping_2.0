import math
from pathlib import Path
from runpy import run_path
import signal

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler, TimerAction
from launch.event_handlers import OnShutdown
from launch.events import matches_action
from launch.events.process import SignalProcess
from launch.substitutions import LaunchConfiguration


def _launch_setup(context):
    target_hand = LaunchConfiguration('target_hand').perform(context)
    hands = ('left', 'right') if target_hand == 'both' else (target_hand,)
    args = ['--pretighten']
    for name in ('zero_tolerance', 'zero_timeout'):
        value = LaunchConfiguration(name).perform(context)
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f'{name} must be finite and positive')
        args.extend(['--' + name.replace('_', '-'), value])

    actions = run_path(str(Path(__file__).with_name('motor_position_test_launch.py')))['motor_position_actions']
    nodes = []
    processes = []
    for hand in hands:
        for action in actions(hand, 'motor_position_test', args, use_terminal=False):
            nodes.append(action)
            for child in action.actions if isinstance(action, TimerAction) else [action]:
                if isinstance(child, ExecuteProcess):
                    processes.append(child)

    def interrupt_controllers(event, context):
        # Also handle SIGINT sent to the launch parent alone in interactive mode.
        if not event.due_to_sigint or context.noninteractive:
            return []
        return [EmitEvent(event=SignalProcess(
            signal_number=signal.SIGINT, process_matcher=matches_action(node),
        )) for node in processes if node.process_details and node.process_details.get('pid')]

    return [RegisterEventHandler(OnShutdown(on_shutdown=interrupt_controllers)), *nodes]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('target_hand', default_value='both', choices=['left', 'right', 'both'],
                              description='Run C homing and hold each selected hand at zero.'),
        DeclareLaunchArgument('zero_tolerance', default_value='3.0',
                              description='Maximum absolute position error in degrees.'),
        DeclareLaunchArgument('zero_timeout', default_value='10.0',
                              description='Seconds to confirm zero before the 2 second hold check.'),
        OpaqueFunction(function=_launch_setup),
    ])
