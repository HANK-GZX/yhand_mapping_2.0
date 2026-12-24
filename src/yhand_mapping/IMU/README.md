# 电机结果同步记录

两个版本均为独立脚本，按手指选择采集逻辑。拇指采用本工作区 data_collection_main.py 的预采、组合、边界增强和回零，其他四指采用 motor_position_collect.py 的电机扫描逻辑。两份脚本互不调用。更新基线时需分别核对。

| 入口 | 直接运行的脚本 | 记录内容 |
| --- | --- | --- |
| `launch/motor_position_collect_manus_launch.py` | `scripts/motor_position_collect_manus.py` | 电机和 MANUS |
| `launch/motor_position_collect_manus_imu_launch.py` | `scripts/motor_position_collect_manus_imu.py` | 电机、MANUS 和三路 IMU |

四指分支中，两个脚本内的 `ResultRecorder` 负责缓存和结果文件。在最终反馈处调用 `capture`，在原电机行写入成功后调用 `save`。只有第二个脚本使用 `IMU/__init__.py` 的通道表和 `IMU/native.py` 的被动串口读取。其余 IMU 初始化文件只在手动运行初始化命令时使用。

## 安装与使用

构建并加载当前 ROS 2 工作区后，以下两条左手拇指命令任选一条。未指定手指时默认左手食指，两版结果都写入独立会话目录。

```bash
ros2 launch yhand_mapping motor_position_collect_manus_launch.py target_hand:=left finger:=thumb
ros2 launch yhand_mapping motor_position_collect_manus_imu_launch.py target_hand:=left finger:=thumb
```

IMU 版 launch 和直接运行脚本均默认采集食指（`index`）。可选 `thumb`、`index`、`middle`、`ring`、`little`。启动时用 `finger:=ring` 覆盖，直接运行脚本时用 `--finger ring`。兼容旧参数 `target_finger` 和 `--target-finger`，同一次启动只传一种写法。

例如，三只 IMU 都装在右手无名指时，使用 `ros2 launch yhand_mapping motor_position_collect_manus_imu_launch.py target_hand:=right finger:=ring`。电机选指和结果文件的 hand、finger 使用同一选择。CH3、CH2、CH1 只表示所选指的近、中、远段，软件无法识别实际安装手指。每次更换手指时，接线和所选参数需对应。

两个 launch 默认启动现有的 `scripts/minimal_example_dual_stream_commented.py`。已有发布器时加 `start_glove_node:=false`。可用 `glove_topic` 和 `glove_raw_skeleton_topic` 指定两路话题。发布器没有收到数据或退出时，电机流程不依赖它。

标准 `colcon build` 会将 `IMU/` 安装到 `share/yhand_mapping/IMU/`，保留 `driver/` 子目录和 `init_imu.sh` 执行权限。构建后执行 `source install/setup.bash` 即可使用包名启动，无需手动复制 IMU 文件。

仅第二种需要 IMU 时，在采集前单独执行一次以下命令。请先确认三只传感器的接线，停止占用这些串口的其他程序。

```bash
bash src/yhand_mapping/IMU/init_imu.sh
```

初始化与 launch 独立。脚本在驱动和端口均不存在时，用本目录 WCH 源码、当前内核头文件、make 和 gcc-12 构建临时模块，校验后调用 `sudo insmod`。请以普通用户运行。脚本仅对已存在且当前用户缺少读写权限的 /dev/ttyCH9344USB0、1、2 字符设备调用 `sudo setfacl`，给当前用户临时授予读写权限。设备节点重新创建后需重新运行初始化。授权失败会警告，继续尝试可用通道并返回非零状态。不安装模块，不改用户组、udev 规则或 sudo 配置。采集只需读权限。配置针对原 WCH 适配器 `1a86:55d9`、USB 位置 `3-1`，需要 `/usr/bin/fuser`。逐路设主机 115200 raw 8N1、关闭软硬流控。已收到原生 0x23 的通道不发指令。仅对确认输出 0x02 的通道尝试一次临时 CMD3 mode52，读取应答与 0x23，不写 Flash，不复位。失败只警告并继续下一路。采集程序不调用初始化、不发串口指令。

| 通道 | 指段 | 串口 |
| --- | --- | --- |
| CH3 | 近端 proximal | /dev/ttyCH9344USB2 |
| CH2 | 中段 middle | /dev/ttyCH9344USB1 |
| CH1 | 远端 distal | /dev/ttyCH9344USB0 |

## 拇指结果与边界

- 选择 `finger:=thumb` 时先走本脚本内的拇指分支，不导入四指的 `motor_position_test`，也不调用四指的 `motor_position_actions`。沿用当前包 `scripts/data_collection_main.py` 的拇指逻辑、`scripts/data_collection_config.py` 的配额和时序、`scripts/muscle_adjustment_defaults.py` 的电机参数。原始拇指脚本的 SHA-256 为 `d5a67e1cfc2b40d1fe301594fbb2a9d87c60edbb83e0fa5c65a7e8e53d46739a`。
- 默认读取 `scripts/motor_test_logs/workspace_boundaries/<hand>/boundary_models.json`。当前左手文件有 12 个拇指组合，按配置排除 `thumb_ext_short_out_opp_on`，剩余 11 个。名义配额为 22,000，5 个对掌开启组合分配 70%，6 个关闭组合分配 30%。预采、组合计数、边界增强、提前完成及回零沿用原调度。外展和屈曲增强各配置 500 点，实际保存量看本次点日志。右手缺对应文件，需通过 `boundary_path:=` 指定真实右手边界，不能用左手边界替代。
- 拇指保留原预采、边界、回零、配额、稳定窗口及均值算法。MANUS 版保留原菜单，IMU 版在最后一次 Enter 后进入自动采集。运行中的控制、手动补点和安全保护沿用原逻辑。

## IMU 版启动标定

仅 IMU 版需要交互终端，launch 使用 gnome-terminal。初始化串口后进入采集窗口。每步按 Enter 确认，输入 q 并回车退出。每只 IMU 在同槽标定时保持静止约一秒。缺少新原生帧或窗口无效时会提示重新确认当前步骤。

1. 依次把 CH3、CH2、CH1 同向放入同一定位键槽，每只分别按 Enter。保存原生 0x23 帧、设备及主机时间、Markley 四元数均值和以 CH3 为参考的对齐量到 `fixture.json`。线序 wxyz，计算用 xyzw，对齐为 K3 × inverse(Ki)。
2. 将三只 IMU 刚性安装到所选手指，按 Enter 确认安装。拇指对应第一掌骨、近节、远节，其他手指对应近节、中节、远节。固定掌部，确认手指可自由运动且夹具不阻挡，按 Enter 开始正式采集。
3. 安装姿态和软件零位共用正式采集的首条回零结果。新会话取 `record_id=1` 的 `home_reference`，组合测试取原有首个 `direction=reference` 点。纯顺序屈曲把首次条件运动前已有的回零反馈记为第 0 组。四指不额外回零。拇指新会话调用原有六电机回零，基准行 `combo_id=home_reference`、点号 0，不计入配额、点日志或训练运动点。程序不执行 Set Zero。
4. 首条回零确认有效且三路原生 0x23 齐全时，`installation.json` 和 `software_zero.json` 从同一个快照生成。兼容字段 `window` 每通道只含这一帧，原始 wxyz 只换序为 xyzw。按原标定要求检查四元数模长 0.98～1.02、帧龄不超过 100 ms、三路接收时差不超过 20 ms。无独立安装或软件零位采样窗口。
5. `reference.json` 的 `source_record_id` 与 `session_id` 关联电机、MANUS 和 IMU。`valid` 表示 IMU 参考有效，`paired_valid` 还要求 MANUS 关节和骨骼可用。零位无效时提示原因，保留原始数据，不生成有效零位、不用后续点补位。

## 会话与续采

默认目录为 `scripts/motor_test_logs/motor_position_collection/<hand>/<finger>/positions_YYYYMMDD_HHMMSS_ffffff/`。可用 `output_dir` 指定根目录。每次新启动独立建目录，父目录没有重复 CSV。同次完整食指或中指采集的单电机扫描与顺序屈曲共用一个会话，字段取并集，各段不适用的字段留空。

- `samples.csv` 保留电机结果和原有标识。以 `session_id + record_id` 关联同一结果。`manus.csv` 和 IMU 版的 `imu.csv` 各只含自身来源数据及公共标识、时戳。原有 `config.json`、扫描汇总和发生时的停滞日志均在本会话。无 IMU 版不写 IMU 或标定文件。
- 四指的 `frames.csv` 只记录原单电机扫描全过程。纯顺序屈曲和组合测试没有原始过程帧，只有表头。最终反馈选定时冻结缓存，电机行写入后由后台按序保存传感器结果。保留异常点标签。每个结果消耗一次最新缓存，缺失来源保留通道和可用性，数值与时间留空。
- 拇指 `samples.csv` 每点一行，保留窗口标签、样本数、原命令矩阵及电机均值，公共时戳取窗口末帧。`frames.csv` 仅保留原结果时间窗内的逐帧电机反馈，`manus.csv` 和 `imu.csv` 用同一点号和 `sample_index` 逐帧对应。MANUS 原分量均值在每点首帧的 `manus_mean_*` 列。窗口内缓存可能重复。保留点日志、汇总、事件和 `resume.json`。不额外创建过程记录。
- 续采传入 `resume_csv:=<会话目录绝对路径>` 或该目录中的 `samples.csv`。拇指需有同会话的 `resume.json`。顺序屈曲沿用 `flexion_order` 和 `start_group`，已有组禁止重复。锁定电机结果并检查手侧、手指、传感器版本、表头和逐行关联。旧布局不自动迁移或追加。IMU 版续采会重新标定，新参考存入 `references/resume_<时间戳>/`，行内 `reference_id` 指向对应参考，首次标定编号等于会话名。 四指续采只取本次新增的第一条回零结果。拇指续采不重复写入第 0 点，重新安装后缺少新的首点参考，当前续采标记为无有效零位。需要重新建立拇指零位时请新建采集会话。

## 两种分支的时间戳与原始通道

- `motor_feedback_mono_sec` 为原电机反馈时间，`snapshot_mono_sec` 为取快照时间，`*_rx_mono_sec` 为本机收到该源数据的单调时钟秒数。MANUS 的 Float64MultiArray 没有设备时戳。IMU 的 `device_timer_us` 为各自的原始 uint32 微秒计数，各路起点独立。
- `/glove_joint_data` 输入 48 维，只保存所选手的原始 `manus_root_qx/qy/qz/qw` 和 `manus_joint_0..19`，共用 `manus_joint_rx_mono_sec`。按 Python 切片，左手取 `[0:4]` 和 `[8:28]`，右手取 `[4:8]` 和 `[28:48]`。所选手的根四元数全零或该手含非有限值时，该路留空，不借用另一手的数据。
- `/glove_joint_data_raw_skeleton` 只取同侧 176 维。按 `manus_skeleton_0` 左 0、右 1 匹配，随后为该手 25 组 x、y、z、qx、qy、qz、qw，保留 `manus_skeleton_rx_mono_sec`。兼容单手及多手拼接消息。
- IMU 仅接受 CRC 正确的原生 0x23，按旧项目确认的线序直接保存 qw、qx、qy、qz。0x02、0x22 均不提供四元数。原始结果不做欧拉角换算、归一化或标定修正。驱动源码来自旧包 `imu_driver_build_20261112/ch9344ser_linux/driver/`，保留 WCH 原始文件头及许可证。
