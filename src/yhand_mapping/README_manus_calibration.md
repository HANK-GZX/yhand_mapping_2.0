# Y-Hand Manus 标定操作说明

[启动脚本](launch/manus_calibration_launch.py) 每次启动一只 Y-Hand 的驱动，并打开独立终端运行[标定脚本](scripts/manus_calibration.py)。电机编号见[新腕带电机对应表](README_motor_mapping.md)。

**要做四指开合循环，建议在同一终端依次执行 `0 → 1 → 2`。** 等回零成功后执行四指屈曲，看到已记录 28 路实测位置后再启动循环。输入 `o` 并回车停止循环，回到菜单后输入 `x` 退出。

## 1. 前置条件

- 已编译并加载 ROS 2 工作空间，可以导入 `devices_pkg.msg`，已安装 `gnome-terminal`。
- 核对目标手的设备连接参数，见[左手配置](config/devices/left_hand_device_config.json)和[右手配置](config/devices/right_hand_device_config.json)。
- 确认[电机参数](config/motor_parameter.json)中对应手的控制参数和电流上限。启动脚本将 `max_current_limit_a` 扩展成 28 路 `max_current_limit` 传给驱动。标定脚本使用同一上限，并检查配对电流。

## 2. 启动方式

默认启动左手并显示交互菜单。

```bash
ros2 launch yhand_mapping manus_calibration_launch.py
```

右手启动后先执行全手回零。

```bash
ros2 launch yhand_mapping manus_calibration_launch.py target_hand:=right action_index:=0
```

- `target_hand` 可选 `left` 或 `right`。驱动启动 1.5 秒后打开标定终端，脚本收到首帧反馈后才执行所选动作。
- `action_index` 留空时显示菜单，设为 `0`、`1`、`2` 或 `3` 时只指定首个动作。动作结束后返回菜单。
- `action_index:=1` 会从当前反馈位置直接开始屈曲，不会自动回零。新进程没有已记录的闭合位姿，直接指定 `action_index:=2` 会中止循环并下发零位保持指令。

## 3. 动作定义

### Action 0 全手回零

复用 [motor_position_test.py](scripts/motor_position_test.py) 交互菜单的 `z` 流程。28 路电机以 100 Hz 沿 C 组同步轨迹回到绝对位置 0°，速度上限为 500°/s，加速度上限为 1250°/s²。

- 四指屈肌分别进入 ±3° 或连续有效反馈跨过零点时释放，待对应伸肌稳定到位后恢复控制。跨过零点只触发释放。
- 全手通过 30 帧稳定性检查后，再保持检查 2 秒。成功后持续保持零位并返回菜单。
- 触发停滞保护、反馈超时、回零超时或保持检查失败时释放输出。若未成功回零，请先检查终端报告中的异常通道。

### Action 1 四指同步屈曲

四指在同一帧启动，各自使用单电机测试的轨迹规划、速度前馈、积分补偿、拮抗肌放线和停滞保护。下表为电机**绝对位置**，单位为度。

| 主动肌肉 | 左手电机 | 右手电机 | 目标位置 |
|---|---|---|---:|
| 食指深屈肌 | M15 | M01 | -400° |
| 中指深屈肌 | M02 | M16 | -420° |
| 无名指屈肌 | M17 | M03 | -400° |
| 小指屈肌 | M13 | M27 | -380° |

1. **同步启动，独立到位。** 控制频率为 100 Hz。左手速度和加速度上限为 200°/s、500°/s²，右手为 300°/s、750°/s²。每路轨迹到达终点后，连续 30 次新反馈在目标 ±3° 内，该指即进入保持，其余手指继续运动。
2. **分别保持。** 每指执行 3 秒 T2 张紧保持，最后 1 秒冻结补偿。全部到位后，其余 24 路使用 -0.05 A 张紧。
3. **记录整手姿态。** 最后一指完成保持且四指最终误差均在 ±3° 内时，记录同一帧的 28 路实测位置，继续保持并返回菜单。Action 2 使用这组实测值闭合。
4. **异常处理。** 任一路反馈异常、停滞、到位超时或保持结束时超差，都会中止动作并释放全部输出。每次开始 Action 1 都会使旧记录失效，失败后需重新成功执行 Action 1。

### Action 2：张开-闭合循环（位置控制）

- 前提：同一进程中最近一次 Action 1 必须成功。退出后记录不保留。
- 逻辑：在“零位（张开）”与“Action 1 记录位姿（闭合）”之间循环切换。
- 控制方式：全部 28 路保留位置控制的 `kp/kd`，叠加以下四指电流前馈；未指定的通道沿用原参数。张开时直接下发零位目标，不执行 Action 0 的 C 组轨迹和到位检查。
- 回零 2s：全部目标位置为 `0`；四指伸肌使用 `-0.2A` 收线，四指屈肌（含食指/中指浅屈）使用 `+0.2A` 放线。
- 闭合 2s：全部目标位置为 Action 1 记录的 28 路位置；四指伸肌使用 `+0.2A` 放线，四指深屈/屈肌使用 `-0.15A` 收线。浅屈沿用原电流前馈。
- 左手伸肌：`25/23/10/11`；深屈/屈肌：`15/2/17/13`；浅屈：`3/16`。右手按对应肌肉使用相同电流。
- 当前节拍：`ACTION2_TOGGLE_INTERVAL_SEC`（默认 2s）。
- 停止方式：运行中输入 `o` 回车。
- 停止后行为：下发上述回零命令并持续保持，进入动作选择菜单，不等待实际到位。

### Action 3 拇指先对掌再长屈，六路回零循环

在菜单输入 `3` 启动。每轮先对掌，保持对掌再长屈，最后对拇指全部 6 路执行 `z` 回零。

| 拇指肌肉 | 左手 | 右手 | 先对掌 | 再长屈 | 回程 |
|---|---|---|---|---|---|
| 对掌 | M14 | M28 | -250° | 保持 -250° | 0° |
| 长屈 | M04 | M18 | 0 A 自由随动 | -400° | 0° |
| 短伸 | M06 | M20 | 放线 | 长屈时放线 | 0° |
| 长伸 | M07 | M21 | 放线 | 长屈时放线 | 0° |
| 外展 | M27 | M13 | 放线 | 0 A | 0° |
| 内收 | M08 | M22 | 放线 | 0 A | 0° |

- **切换规则**按 100 Hz 规划轨迹运行。每段发出终点指令后进入下一段，不等待实际位置达到 ±3°，也不做 30 帧确认或回零后 2 秒保持检查。实际姿态可能滞后于目标。
- **对掌阶段**沿用单电机测试的放线电流，右手 +0.05 A，左手 +0.02 A。长屈电机使用 0 A、Kp = Kd = 0，可自由随动。
- **长屈阶段**保持对掌目标，从切换时长屈的实测位置规划至 -400°。短伸和长伸以 +0.05 A 放线，长屈进入目标容差时切断放线。该保护不影响阶段切换。
- **回程**只对拇指 6 路使用 `z` 的 C 组同步轨迹和 R1 积分补偿。发出零位目标后直接开始下一轮。
- 四指 18 路保持 Action 3 启动时的实测姿态，腕部 4 路保持 -0.01 A 张紧。
- 输入 `o` 并回车，去程中会从当前实测位置开始六路回零，回程中会继续回零。轨迹结束后返回菜单并继续下发零位目标。
- 反馈异常、高电流停滞或轨迹执行超时仍会中止循环并释放全部输出。

## 4. 运行时交互

交互菜单输入：
- `0/1/2/3`：执行对应动作
- `x`：退出

循环动作运行中（Action 2/3）：
- 输入 `o` + 回车：请求停止当前循环动作

## 5. 常用参数调节

| 动作 | 参数位置 | 常用参数 |
|---|---|---|
| 0 | [电机测试脚本](scripts/motor_position_test.py) | `C_ZERO_RAMP_LIMITS`、`INTERACTIVE_ZERO_TOLERANCE_DEG`、`ZERO_STABLE_FRAMES`、`FLEXOR_RELEASE_HOLD_SEC` |
| 1 | [标定脚本](scripts/manus_calibration.py) | `ACTION1_TARGETS` 设置四指绝对目标 |
| 1 | [电机测试脚本](scripts/motor_position_test.py) | `single_motor_limits()`、`INTERACTIVE_ARRIVAL_TOL_DEG`、`ARRIVAL_CONFIRM_FRAMES`、`TENSION_SEC` |
| 2 | [标定脚本](scripts/manus_calibration.py) | `ACTION2_TOGGLE_INTERVAL_SEC`、`ACTION2_OPEN_EXT_CURRENT`、`ACTION2_OPEN_FLEX_CURRENT`、`ACTION2_CLOSE_EXT_CURRENT`、`ACTION2_CLOSE_FLEX_CURRENT` |
| 3 | [标定脚本](scripts/manus_calibration.py) | `ACTION3_OPPOSITION_DEG`、`ACTION3_LONG_FLEX_DEG` 设置两路绝对目标 |

Action 0、1、3 共用[单电机测试](README_motor_position_test.md)的控制参数。修改共享参数也会影响使用这些参数的其他脚本。Action 2 以 50 Hz 运行。Action 2 和 Action 3 的四指保持所用的位控基础参数来自 [muscle_adjustment_defaults.py](scripts/muscle_adjustment_defaults.py)。

## 6. 常见问题

1. 一直提示 waiting for feedback  
检查驱动是否已正常发布反馈 topic，检查手侧、topic 名称和网络配置。

2. Action 2 aborted: Action 1 positions not recorded  
先执行一次 Action 1，再执行 Action 2。

3. 输入 `o` 没反应  
请确认是在运行 `manus_calibration.py` 的那个交互终端里输入，并按回车。

4. launch 报 gnome-terminal not found  
安装 `gnome-terminal`，或手动分终端启动驱动与脚本。
