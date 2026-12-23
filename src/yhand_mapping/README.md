# yhand_mapping

当前电机编号见 [新腕带电机对应表](README_motor_mapping.md)。模型轴顺序按肌肉保留，不能按新编号排序。

本包包含五指与腕部映射、数据采集、标定、回放、预紧业务启动文件，以及对应配置、模型和数据。

五指当前q→m神经网络的结构、训练、遥操和历史修改统一见[MLP README](<scripts/q_2_m MLP mapping/README.md>)。
设备驱动和 ROS 消息由同工作区的 `devices_pkg` 提供。

```bash
colcon build --packages-up-to yhand_mapping --symlink-install
source install/setup.bash
ros2 launch yhand_mapping left_hand_q_to_motor_launch.py finger:=five input_mode:=2 model:=mlp
```

上面的命令使用 Manus 手套控制左手五指，参数见[左手 q→m 遥操说明](README_left_hand_q_to_motor.md)。

## 按手指采集电机位置

[采集操作与 CSV 字段说明](README_motor_position_test.md#6-按手指采集电机位置)列出了各指电机编号、扫描顺序、边界和异常标记。每次采集一只手的一根手指。以下示例会启动驱动并控制右手食指，运行前请确认设备和行程，并退出同一只手的其他控制程序。

```bash
source install/setup.bash
ros2 launch yhand_mapping motor_position_collect_launch.py target_hand:=right finger:=index side_only:=true
```

- **仅采侧摆**时，左右手五指均按内收、外展顺序，从 0° 到 −30° 每 3° 采一点。含两次零位基准，每指共 22 点。
- **完整采集**时，去掉 `side_only:=true`。左右手食指和中指先做单电机扫描，再做两种组合采集。单电机伸屈肌每 5° 采一点，深屈和单屈肌到 −500°，浅屈到 −190°。单电机伸肌回程目标为 0°。角度均指电机角度。
- **[组合采集](README_motor_position_test.md#左右手食指和中指深浅屈顺序采集)** 每 20° 一大组，组内去程每 10° 采一点，默认每指 35 组。伸肌主动回程先沿 10° 网格采到本组基准，再沿 20° 网格采到 0°。本组基准取第一路屈肌固定并张紧后、第二路扫描前的伸肌实测位置。组间另行执行全手回零。
- **回零判定**只检查当前手指的位置和稳定性。伸肌回零或屈肌运动停滞后，释放全部 28 路输出至 0 A，等待 0.5 秒并确认反馈有效，再执行一次全手回零。恢复失败时记录并跳过依赖该次回零的动作。反馈失效或电机报错仍会中止采集。
- **恢复采集**可使用 [`start_group` 指定起始组](README_motor_position_test.md#从指定大组恢复)，或用 [`resume_csv` 续写历史文件](README_motor_position_test.md#续写已有的顺序屈曲-csv)。

## 设备连接与预紧

映射、采集、标定与辅助启动的左手连接配置统一读取 `config/devices/left_hand_device_config.json`，右手统一读取 `config/devices/right_hand_device_config.json`。
其他标定文件和模型权重的位置见 [配置目录说明](config/README.md)。
官方设备 launch 位于 `devices_pkg/launch/`。本包的 `yhand_pretighten_launch.py` 默认控制双手回到绝对零位，可通过 `target_hand:=left`、`target_hand:=right` 或 `target_hand:=both` 切换，并读取所选手对应的设备配置。
每只手独立启动 `Y_Hand_Node` 和 `motor_position_test.py --pretighten`，按对应电机映射使用与交互、`motor_position_collect` 和调参脚本 C 组相同的全手回零。100 Hz 下按最大行程同步规划，参考速度上限 500°/s，加速度上限 1250°/s²。Kp=500，伸肌 Kd=5，其余 Kd=10。使用 R1 积分、四指屈肌独立释放恢复及伸肌高电流停滞保护。驱动限流读取 `config/motor_parameter.json` 的 `max_current_limit_a`。
默认要求 28 路连续 30 帧均在 ±3° 内、错误码为 0，且各路位置极差 ≤1°。开始回零后 10 秒内须通过初次确认，再保持检查 2 秒。可用 `zero_tolerance` 和 `zero_timeout` 修改容差及初次确认时限。成功后持续保持 0°，Ctrl+C 退出。失败时清除输出并结束本次启动，双手模式下两侧一起退出。
独立工具 `scripts/yhand_pretighten.py` 仍沿用 SDK Demo，未切换到 C 组。
通用左手 q→m 控制脚本也向驱动传入相同的 28 路电流上限。本地 `Y_Hand_Node` 对未传该参数的旧 launch 使用每路 `0.5 A` 的默认值，显式 ROS 参数优先；长度或数值无效时在硬件初始化前报错退出。
通用左手 q→m 控制以 SensorData QoS（BEST_EFFORT）订阅电机反馈，与当前 SDK 一致。
Python 工具及模型在 `scripts/`。替换 SDK 时保留本包，详见工作区根目录的 `README.md`。
