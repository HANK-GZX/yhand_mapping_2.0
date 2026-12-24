# Y-Hand 电机、MANUS 与 IMU 数据采集

## 1. 功能说明

本功能提供两个独立采集入口，用于记录 Y-Hand 电机反馈、MANUS 手套数据及手指三段 IMU 原始姿态。

| 启动文件 | 电机 | MANUS | IMU |
|---|:---:|:---:|:---:|
| `motor_position_collect_manus_launch.py` | ✓ | ✓ | |
| `motor_position_collect_manus_imu_launch.py` | ✓ | ✓ | ✓ |

两个版本均支持左右手及五指选择，默认使用左手食指。

### 采集逻辑

- **食指、中指、无名指、小指**沿用 `motor_position_collect.py` 的扫描、侧摆、组合、张紧、回程及异常处理逻辑。伸肌回程保留 PR #3 的分段步长规则。
- **拇指**沿用 `data_collection_main.py` 的预采、组合分区、配额、边界增强、稳态窗口、均值及回零逻辑。
- MANUS 和 IMU 数据在原有结果采样阶段记录，保留原有电机采样标识、时序及异常标签。
- 正式采集期间，传感器数据缺失时记录可用性并将对应值留空，不额外等待传感器数据。

两个采集脚本独立维护，更新原始运动逻辑时需同步核对。

## 2. IMU 初始化

仅使用 IMU 版本时需要执行本节。

### 2.1 硬件对应关系

三只 IMU 均安装在本次选择的同一根手指上。

| 通道 | 串口 | 四指安装位置 | 拇指安装位置 |
|---|---|---|---|
| CH3 | `/dev/ttyCH9344USB2` | 近节 | 第一掌骨 |
| CH2 | `/dev/ttyCH9344USB1` | 中节 | 近节 |
| CH1 | `/dev/ttyCH9344USB0` | 远节 | 远节 |

程序无法自动识别实际安装的手指，请确保安装位置与启动参数一致。

### 2.2 初始化驱动与数据通道

连接设备后，确保采集程序已停止、三个串口均未被占用。以普通用户在工作区根目录执行：

```bash
bash src/yhand_mapping/IMU/init_imu.sh
```

初始化脚本将根据实际状态执行以下操作。

1. 检查 CH9344 驱动和串口节点，必要时构建并临时加载驱动。
2. 当前用户缺少串口读写权限时，通过 `sudo setfacl` 为对应设备节点临时授权。
3. 设置串口为 `115200 raw 8N1`。
4. 检查三路原生四元数数据。已输出 `0x23` 的通道保持原状，输出 `0x02` 的通道尝试临时切换至 CMD3 mode52。

初始化不写入传感器 Flash，不修改永久系统权限配置。

**确认三路均已输出原生 `0x23` 数据后再启动 IMU 采集。设备重新上电、复位或重新插拔后，需要重新执行初始化。**

当前初始化程序针对 WCH `1a86:55d9` 和 USB 物理位置 `3-1`。更换电脑或 USB 接口后需核对实际硬件对应关系。

首次构建驱动需要当前内核头文件、`make`、`gcc-12` 或通过 `CH9344_CC` 指定的编译器，以及 `modinfo`、`fuser`、`setfacl` 等工具。

## 3. 启动采集

以下以右手无名指为例。两种启动方式任选一种。

### 3.1 电机 + MANUS

```bash
ros2 launch yhand_mapping motor_position_collect_manus_launch.py \
    target_hand:=right finger:=ring
```

### 3.2 电机 + MANUS + IMU

完成 IMU 初始化后执行：

```bash
ros2 launch yhand_mapping motor_position_collect_manus_imu_launch.py \
    target_hand:=right finger:=ring
```

### 3.3 常用参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `target_hand` | `left` | `left`、`right` |
| `finger` | `index` | `thumb`、`index`、`middle`、`ring`、`little` |
| `start_glove_node` | `true` | 是否启动 MANUS 发布器 |
| `glove_topic` | `/glove_joint_data` | MANUS 关节话题 |
| `glove_raw_skeleton_topic` | `/glove_joint_data_raw_skeleton` | MANUS 原始骨骼话题 |
| `output_dir` | 默认目录 | 自定义结果根目录 |
| `boundary_path` | 默认边界 | 指定实际工作空间边界文件 |
| `resume_csv` | 空 | 指定需要续采的会话 |

### 3.4 拇指边界

拇指默认读取：

```text
scripts/motor_test_logs/workspace_boundaries/<hand>/boundary_models.json
```

当前左手配置中共有 12 个拇指组合，排除 `thumb_ext_short_out_opp_on` 后实际调度 11 个组合。

**当前仓库缺少右手拇指对应的边界模型。** 右手拇指采集需要通过 `boundary_path` 指定经过确认的右手边界文件，不得直接使用左手边界替代。

## 4. IMU 标定与开始采集

仅 IMU 版需要以下操作。在交互终端按 Enter 确认当前步骤，输入 `q` 并回车可退出。

### 4.1 同槽标定

依次将 CH3、CH2、CH1 以相同方向放入同一个定位键槽。每放好一只，按 Enter 并保持静止约 1 秒，等程序提示后再换下一只。若原生数据不足，按提示重试当前通道。

程序将原始四元数、时间戳、Markley 四元数均值及以 CH3 为参考的对齐参数保存到 `fixture.json`。

### 4.2 确认安装并开始采集

1. 按第 2.1 节的顺序把三只 IMU 固定在所选手指上，按 Enter 确认安装。
2. 固定掌部，确认所有手指都能自由活动、夹具不阻挡运动，再按 Enter 开始正式采集。

**安装姿态和软件零位共用正式采集的首条回零快照。** 无需分别按 Enter 记录两次姿态。程序不额外执行预回零，也不执行电机 Set Zero。

### 4.3 零位来源与有效性

新会话使用 `record_id=1` 的结果。四指扫描取首条 `home_reference`，纯顺序屈曲取第 0 组的回零反馈，组合测试取首个 `direction=reference` 点。拇指取六电机回零后的 `combo_id=home_reference` 第 0 点，该点不占采集配额。

回零确认有效且三路原生 `0x23` 四元数通过校验时，程序从同一快照生成 `installation.json` 和 `software_zero.json`。**20 ms 仅限制三路 IMU 在主机上的最早与最晚接收时间之差**，不保证 MANUS、电机和 IMU 在 20 ms 内同步。

`reference.json` 记录零位是否有效及其来源。

- `valid` 表示回零结果和三路 IMU 数据满足零位参考要求。
- `paired_valid` 还要求同一快照中所选手的 MANUS 关节和原始骨骼数据均可用。
- 用 `session_id` 确定会话，再用 `source_record_id` 匹配各结果表中的 `record_id`。

首条回零结果无效时，程序保留原始数据，在 `reference.json` 中写入 `valid=false` 和原因，不使用后续点替代。续采规则及四元数校验条件见 [IMU 版启动标定与续采说明](IMU/README.md#imu-版启动标定)。

## 5. 数据保存格式

每次新采集创建独立的时间戳目录。

```text
scripts/motor_test_logs/motor_position_collection/
└── right/
    └── ring/
        └── positions_YYYYMMDD_HHMMSS_ffffff/
            ├── config.json
            ├── frames.csv
            ├── samples.csv
            ├── manus.csv
            ├── imu.csv
            ├── fixture.json
            ├── installation.json
            ├── software_zero.json
            ├── reference.json
            └── 其他原有采集日志及汇总
```

MANUS 版本不生成 `imu.csv` 和 IMU 标定文件。

| 文件 | 内容 |
|---|---|
| `config.json` | 会话配置、手侧、手指及数据源信息 |
| `frames.csv` | 原有电机逐帧反馈 |
| `samples.csv` | 电机结果及原有采样标识 |
| `manus.csv` | 所选手的关节角、根姿态和原始骨骼数据 |
| `imu.csv` | 三路原生四元数、通道、可用性和时间戳 |
| `reference.json` | IMU 标定参考及校验信息 |

### 5.1 数据关联

使用 `session_id + record_id` 关联同一电机结果及对应传感器记录。

四指在原最终电机反馈时冻结传感器缓存。原单电机扫描保留全过程反馈，纯顺序屈曲及组合测试没有额外过程帧。

拇指保留原稳态结果窗口和均值计算。`samples.csv` 每点一行，窗口内的逐帧数据通过 `sample_index` 进一步关联。MANUS 均值保存在每点首帧的 `manus_mean_*` 字段。

### 5.2 时间戳

| 字段 | 含义 |
|---|---|
| `motor_feedback_mono_sec` | 电机反馈时间 |
| `snapshot_mono_sec` | 传感器缓存快照时间 |
| `*_rx_mono_sec` | 主机收到对应数据的单调时钟时间 |
| `imu_CH*_device_timer_us` | 各 IMU 自身的微秒计数 |
| `reference_id` | IMU 标定参考编号 |

MANUS 当前消息没有设备时间戳。各 IMU 设备计数起点独立，跨设备分析时应区分设备时间与主机接收时间。

### 5.3 四元数约定

- IMU 原生数据只接受 CRC 校验通过的 `0x23` 数据包。
- `imu.csv` 按 `qw、qx、qy、qz` 保存 IMU 原始四元数。
- IMU 标定计算采用 `xyzw` 顺序，对齐关系为 `C_i = K3 × inverse(Ki)`。
- MANUS 根姿态及骨骼四元数采用 `xyzw` 顺序。
- 原始结果不进行欧拉角转换或标定修正。

正式采集期间缺失的数据通过 `available` 字段标识，对应数值和时间戳留空。
