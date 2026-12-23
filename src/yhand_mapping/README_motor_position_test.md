# Motor Position Test（简版）

当前电机编号见 [新腕带电机对应表](README_motor_mapping.md)。模型轴顺序按肌肉保留，不能按新编号排序。

对应文件：

- `launch/motor_position_test_launch.py`
- `scripts/motor_position_test.py`
- [电机参数配置 `config/motor_parameter.json`](config/motor_parameter.json)

---

## 1. 启动

左手：

```bash
ros2 launch yhand_mapping motor_position_test_launch.py target_hand:=left
```

右手：

```bash
ros2 launch yhand_mapping motor_position_test_launch.py target_hand:=right
```

说明：

- 启动后会拉起目标手 `Y_Hand_Node`。
- 自动打开独立 `gnome-terminal` 运行交互脚本（可直接键盘输入）。

---

## 2. 操作键位

电机选择界面：

- `1-28`：选择电机
- `z`：全部回0
- `x`：退出程序（会先执行全部回0）

目标位置输入界面：

- 输入数字：作为目标位置 `pos`
- `m`：切换电机
- `z`：全部回0
- `x`：退出程序（会先执行全部回0）

---

## 3. 运行流程

1. 选择电机（1-28）。
2. 显示该电机默认参数 `vel / tor_active(ki) / kp / kd / idle_tor`。
3. 显示该电机当前反馈：`pos / vel / tor / kp / kd`。
4. 输入目标位置 `pos`，执行单电机运动。
5. 到位后保持当前位置并打印：
   - 目标位置
   - 位置误差
   - 停止后反馈
6. 继续输入下一个 `pos`，或 `m/z/x` 执行切换、回0、退出。

---

## 4. 控制规则（当前实现）

默认参数分为左手 `left` 和右手 `right`，每只手下按五指和腕部分组。用条目中的 `motor_id` 对应终端里选择的电机。

单电机测试的增益和速度读取各电机的配置。`tor_active_mode` 为 `integral_gain` 时，`tor_active` 是该电机的位置积分系数，默认 `0.001 A/°/帧`，设为 `0` 可关闭积分。launch 将 `max_current_limit_a`（默认 `0.5 A`）作为每路电机的限流值传给驱动。

- 主动电机（你选中的电机）：
  - `pos`：终端输入
  - `vel / kp / kd` 读取该电机的配置。每次输入新目标，前馈从 `0 A` 起步
  - 运动中，每帧有效反馈先将 `目标位置 − 反馈位置` 限在 `±30°`，再把 `tor_active × 限幅后的误差` 累加到前馈，积分补偿限制在 `±0.50 A`。收到无效反馈时补偿清零。到位后冻结并保留本次补偿，新目标、切换电机或超时时清除
- 非主动电机：
  - 待机、按 `m` 切换电机及选中编号后等待目标位置时，各路按配置中的 `tor` 张紧，`kp=kd=0`。全手回零保持期间，输入新目标位置时切到单电机控制
  - 输入有效目标位置后，直接拮抗电机才开始以 `+0.02 A` 放线，运动期间其余非主动电机为 `0 A`。非主动电机的位置增益均为 `0`，旧版 `assist_enable` 参数仅供命令兼容
  - 确认到位后，全部 27 路非主动电机用 `-0.08 A` 张紧，包括直接拮抗电机。张紧时 `kp=kd=0`，线缆回收量取决于机构阻力和负载。伸肌与屈肌、内收与外展分别互为拮抗

连续 `30` 次新反馈检查均满足 `|error| <= 7` 时确认到位。超时上限为 `5s`。超时或反馈中断时全部输出置 `0`，按 `m` 返回待机后恢复默认张紧。

使用 `motor_parameter.json` 时，快照回放的固定前馈为 `0 A`。旧 Python 配置和未声明 `tor_active_mode` 的 JSON 继续用旧 `tor_active` 值作为回放前馈，单电机位置积分系数取 `0.001 A/°/帧`。

## 5. 全部回0

28 路直接发送绝对 `pos=0°`、`vel=0`、`kp=500`、`kd=10`。每路前馈电流从 `0 A` 起步，每收到一帧有效反馈就按 `前馈电流 += (0 - 反馈位置) × 0.001` 更新，积分值限制在 `±1 A`。驱动按配置执行每路限流。

连续 3 帧反馈中，28 路都满足 `|pos| ≤ 1°` 且驱动错误码为 `0` 时确认到位。终端逐路打印实际位置、绝对误差和错误码。等待上限为 `10s`，反馈中断时提前结束回零并释放位置控制。

按 `z` 到位后继续保持 `0°`，发出下一条运动命令或在位置输入界面按 `m` 时结束保持。按 `x` 或 Ctrl+C 回零后发送 `0.5s` 的零增益、零电流命令再退出。

## 6. 按手指采集电机位置

每次指定一只手和一根手指。以下角度均为电机角度。启动命令会驱动实物，运行前请核对手侧、通道和机械行程。默认 `target_hand:=left`、`finger:=index`。

### 仅采侧摆

左右手五指均可使用 `side_only:=true`。先回零并记录内收基准，采完内收后重新回零，再采外展，最后回零。内收、外展各采 `0°、−3°、−6°、…、−30°` 共 11 点，每指合计 **22 点**。无需输入伸屈肌边界。结果写入 `positions_side_*.csv`。

```bash
source install/setup.bash
ros2 launch yhand_mapping motor_position_collect_launch.py target_hand:=right finger:=index side_only:=true
```

| 手指 | 左手内收 | 左手外展 | 右手内收 | 右手外展 |
| --- | --- | --- | --- | --- |
| 拇指 `thumb` | M08 | M27 | M22 | M13 |
| 食指 `index` | M01 | M28 | M15 | M14 |
| 中指 `middle` | M09 | M24 | M23 | M10 |
| 无名指 `ring` | M22 | M21 | M08 | M07 |
| 小指 `little` | M18 | M20 | M04 | M06 |

### 完整采集

左右手食指和中指依次执行稳定单电机扫描、先深屈再浅屈、先浅屈再深屈。单电机伸屈肌每 5° 采样，内收、外展每 3° 采样。顺序屈曲条件位置每 20° 一组，第二路去程每 10° 采一点。伸肌回程先按 10° 网格到本组基准，再按 20° 网格到 0°。自定义边界不足一步时补采末点。各指使用本次采集的反馈曲线和本手控制参数。

下表点数包含每段基准点。伸肌交接时已越过的目标会跳过，实际点数可能更少。每个顺序屈曲组包含多个采样点。

| 手指 | 深屈 | 伸肌 | 浅屈 | 内收 | 外展 | 计划单电机点数 | 顺序屈曲组数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 右手食指 | M01 | M11 | M17 | M15 | M14 | 253 | 35 |
| 左手食指 | M15 | M25 | M03 | M01 | M28 | 取决于伸肌边界 | 35 |
| 右手中指 | M16 | M09 | M02 | M23 | M10 | 249 | 35 |
| 左手中指 | M02 | M23 | M16 | M09 | M24 | 249 | 35 |

启动时用 `target_hand:=left` 或 `target_hand:=right` 选择手侧，用 `finger:=index` 或 `finger:=middle` 选择手指。食指和中指默认深屈 −500°、浅屈 −190°。左手食指的伸肌沿用终端输入边界的方式，有对应实测记录时可按回车采用，也可通过 `motor_endpoints` 传入。

**左手食指行程提示**　当前工作区的左手历史边界记录中，M15 深屈约为 −290°，采集默认目标为 −500°。实机运行前请核对当前机构的可用行程，必要时通过 `motor_endpoints` 覆盖。

以下示例执行右手食指完整采集。

```bash
source install/setup.bash
ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 \
  ros2 launch yhand_mapping motor_position_collect_launch.py \
  target_hand:=right finger:=index
```

### 回零与异常处理

**采集回零时，28 路电机仍按 C 组轨迹回到绝对 0°，只用当前采集手指的全部电机确认到位、稳定性和 2 秒保持。** 左右手容差均为 ±3°。例如采集右手食指只确认 M01、M11、M14、M15、M17。拇指或其他手指位置超差不会打断食指采集。仅侧摆、稳定扫描、顺序屈曲、组合测试和收尾回零也采用本指判定。反馈有效性、电机故障和停滞保护仍按原范围检查。单电机采集的 `config.json` 用 `zero_confirm_motor_ids` 记录参与确认的电机编号。

**伸肌回零停滞或屈肌运动停滞时，控制器将全部 28 路电流、速度、位置和增益指令清零。** 释放 0.5 秒并收到新的 28 路有效反馈后，额外执行一次 C 组全手回零，仍只确认当前手指。恢复回零超时、保持超差、不稳定或再次停滞时，释放输出并记录 `ZERO_RECOVERY_FAILED`，本次不再重试。反馈超时、无效或电机报错仍会中止采集。交互测试和调参流程不变。

- 伸肌回零停滞记为 `ZERO_STALL`。恢复成功后继续原定采集。恢复失败时跳过当前单电机扫描段及依赖它的伸肌回程，或跳过当前组合大组。
- 屈肌运动停滞记为 `FLEXOR_STALL`。保留回零前的释放反馈，标记 `sample_valid=0`。恢复成功后单电机扫描继续下一点。组合组内先重新定位第一路，再按限速轨迹移到下一点。第一路条件定位停滞时跳过当前组。组内最后一点停滞后已执行回零，不再用旧位置开始伸肌回程。恢复失败时跳过本段或本组余下动作。
- `<hand>/<finger>/stalls.csv` 记录停滞时间、原因及恢复结果（`ZERO_RECOVERED` 或 `ZERO_RECOVERY_FAILED`）。正常采集过程中首次回零超时等情况仍按下文处理。

**当前手指回零超时、保持超差或不稳定时，采集进程继续运行。** 控制器释放输出 0.5 秒，确认已收到新的 28 路有效反馈，再从实测位置继续。单电机扫描用实测位置作为本段相对位移基准。收尾回零未确认时打印提示，按原计划进入下一阶段或正常结束。

单电机、顺序屈曲和组合测试的 CSV 每行都用 `zero_status` 标明本段最近一次回零结果。成功为 `reached`。下表中的异常只在基准行追加 `quality_flag` 并标记 `sample_valid=0`。后续采样点独立判断质量，保留原始反馈。

| `zero_status` | 基准行标记 | 含义 |
| --- | --- | --- |
| `zero_stall` | `ZERO_STALL` | 伸肌回零停滞，额外回零成功 |
| `zero_stall_failed` | `ZERO_STALL`、`ZERO_RECOVERY_FAILED` | 额外回零未确认，跳过当前段或组 |
| `timeout` | `ZERO_TIMEOUT` | 规定时间内未确认回零 |
| `hold_outside` | `ZERO_HOLD_OUTSIDE` | 保持期间位置超出容差 |
| `hold_unstable` | `ZERO_HOLD_UNSTABLE` | 保持结束时未通过稳定性检查 |

### 单电机扫描顺序

下表以右手食指为例。左手食指按相同顺序扫描，伸肌起点由输入边界确定。

| 顺序 | 主动电机 | 采集方向 |
| --- | --- | --- |
| 1 | 深屈 `M01` | `0° → −500°`，结束后直接采伸肌 |
| 2 | 伸肌 `M11` | `+450° → 0°`，然后全手回零 |
| 3 | 浅屈 `M17` | `0° → −190°`，然后全手回零 |
| 4 | 内收 `M15` | `0° → −30°`，然后全手回零 |
| 5 | 外展 `M14` | `0° → −30°`，然后全手回零 |

中指按下表扫描，随后执行两种顺序屈曲。以下示例采集右手中指。

```bash
ros2 launch yhand_mapping motor_position_collect_launch.py target_hand:=right finger:=middle
```

| 顺序 | 主动肌肉 | 右手 | 左手 | 采集方向 |
| --- | --- | --- | --- | --- |
| 1 | 深屈 | `M16` | `M02` | `0° → −500°` |
| 2 | 伸肌 | `M09` | `M23` | `+430° → 0°` |
| 3 | 浅屈 | `M02` | `M16` | `0° → −190°` |
| 4 | 内收 | `M23` | `M09` | `0° → −30°` |
| 5 | 外展 | `M10` | `M24` | `0° → −30°` |

无名指用 `finger:=ring` 采集。屈伸每隔 `5°` 采一点，内收和外展每隔 `3°` 采一点。默认计划 210 点。小指的独立扫描也采用相同步长。

| 顺序 | 主动肌肉 | 右手 | 左手 | 采集方向 |
| --- | --- | --- | --- | --- |
| 1 | 屈肌 | `M03` | `M17` | `0° → −500°` |
| 2 | 伸肌 | `M24` | `M10` | `+430° → 0°` |
| 3 | 内收 | `M08` | `M22` | `0° → −30°` |
| 4 | 外展 | `M07` | `M21` | `0° → −30°` |

食指、中指和无名指在深屈或单屈肌扫完后直接接续伸肌扫描。伸肌实测位置高于起点超过 3° 时，主动收线到起点。其余情况沿用上一点的输出 3 秒，记录伸肌起点 `deep_flex_transition`。接续前后超差均标记并继续。向 0° 回程时跳过已越过的正角度目标，避免反向驱动伸肌。

小指（`finger:=little`）各段独立回零，按伸肌、屈肌、外展、内收的顺序扫描。伸肌为左 M11、右 M25，边界从终端输入。屈肌为左 M13、右 M27，默认到 −500°。完整扫描在内收结束后释放输出。仅采侧摆时仍按内收、外展顺序执行。

### 单电机收线对照实验

默认 `hold_strategy:=auto` 时，单电机扫描、仅侧摆扫描和稳定扫描均采用 T2。左右手食指和中指的完整扫描默认开启 `index_stabilize`，接着执行两种顺序屈曲。指定 `index_stabilize:=false` 可关闭侧摆辅助、浅屈分阶段张紧和后续顺序屈曲。

显式选用 `T0`、`T1` 或 `T2` 时只执行单电机扫描，支持 `side_only:=true`。三种策略均使用 C3-V100，全部主动电机连续 30 帧新反馈在 ±3° 内确认到位，收线 3 秒后记录一帧新反馈。左右手数采的拮抗放线电流均为 +0.04 A。数采配置的 `motion_by_motor` 记录各电机的实际轨迹参数。

```bash
ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 \
  ros2 launch yhand_mapping motor_position_collect_launch.py \
  target_hand:=right finger:=index hold_strategy:=T2
```

| 策略 | 主动电机到位后 | 其余 27 路 |
| --- | --- | --- |
| T0 | 切到 `−0.05 A` 纯电流张紧 | `−0.05 A` |
| T1 | 保持原目标、原 KP/KD，速度指令为 0，冻结切换时的积分补偿电流 | `−0.05 A` |
| T2（默认） | 保持原目标、原 KP/KD，速度指令为 0，在第 0.2 至 2 秒微调积分，末秒冻结 | `−0.05 A` |

直接运行脚本时使用 `--hold-strategy T0`、`--hold-strategy T1` 或 `--hold-strategy T2`。显式对照策略与特殊稳定模式、顺序屈曲模式、组合测试互斥。接续点标为 `inherited`，没有新发主动电机运动指令，T1 和 T2 此时仍保持上一点的屈肌，接续点不再次微调。

**到位超时或误差超限后继续采集。** 单点在轨迹规划时长加 5 秒内未确认到位时，控制器释放输出，保存当前 28 路反馈，跳过本点收线，继续下一个目标。该行 `sample_mode=arrival_timeout`、`hold_strategy=none`、`sample_count=0`，未确认的到位位置、到位时间及收线字段留空。用 `active_final_pos_deg` 和 `final_error_deg` 查看该点实测位置及绝对误差。反馈超时、反馈无效或电机故障仍会中止采集，保留已写入的行。

可用 `motor_endpoints` 传入电机编号到带符号边界的 JSON，覆盖相应的默认边界。拇指和小指按逐电机从 `0°` 出发的方式采集。小指屈肌（左 M13、右 M27）默认 −500°。小指伸肌及拇指非侧摆通道的边界从终端输入，可用 `boundary_path` 提供实测参考。

### 单电机采集日志及质量标记

每次全手回零后，直接读取同一帧 28 路反馈并保存为 0° 基准样本（`sample_mode=home_reference`、`hold_strategy=none`、`sample_count=0`）。该点不再下发 0° 运动或收线指令，张紧相关字段留空。后续从首个非零目标开始运动和到位收线。伸肌接续与运动回程经过的 0° 仍按原流程采样。

**电机与关节角配对**　采集脚本记录电机反馈。建立电机位置与关节角映射时，需要另行同步记录关节角。使用 `motor_<编号>_pos` 配对实测角度，保留 `zero_status`、`sample_mode` 和 `quality_flag`。单电机扫描的 `sample_feedback_ts` 是反馈的本机单调时间，跨设备对齐前需统一时钟基准。

CSV 默认保存在 `scripts/motor_test_logs/motor_position_collection/<hand>/<finger>/`，可用 `output_dir` 指定保存根目录。每行记录目标、到位位置、采样时的 28 路原始位置 `motor_<编号>_pos`，以及相对于零位样本的变化量 `motor_<编号>_delta_from_zero_deg`。接续伸肌扫描时，屈曲与伸肌两段共用屈曲开始时的零位参考。分析联动关系时，按 `active_motor_id` 分组，用张紧后的主动电机实测位置和其他电机的变化量对照。

所有手指的单电机扫描都记录 28 路张紧前位置 `motor_<编号>_pos_before_tension_deg` 和最终位置减去张紧前位置 `motor_<编号>_tension_delta_deg`。零位基准和接续点这两组字段留空。`arrival_integral_a` 取到位确认帧的积分，`initial_hold_current_a` 为切换时实际继承的补偿，`held_current_a` 为收线结束时冻结的补偿，`trim_delta_a` 为后者减前者。T2 在逐帧日志中区分 `tension`、`trim` 和 `hold` 三段。

同名目录保存配套日志。

- `samples.csv` 和原 `positions_*.csv` 指向同一文件，分析时只读一份。文件系统不支持硬链接时，以 `config.json` 的 `samples_file` 为准。
- `frames.csv` 按新反馈记录运动、到位和收线阶段的 28 路位置、反馈电流、错误码及最近一次发布的指令。按 `active_motor_id`、`step_index` 关联采样点。`*_ts` 使用本机单调时钟，单位为秒。`sample_count` 为收线期有效反馈帧数，最终位置仍取等待结束时的新反馈。
- `summary.csv` 按电机汇总异常数、有效点数、到位与收线后各自未沿目标方向前进的区间数（含零位移），以及收线位移绝对值的 P95 和最大值。
- `config.json` 记录本次边界、控制参数和诊断阈值。

`arrival_error_deg`、`final_error_deg` 为绝对误差。`target_step_deg`、`arrival_step_deg`、`actual_step_deg` 分别为同一扫描段相邻目标、到位和收线后位置的有符号差值。新段首点不做相邻比较，末段按实际规划步长判断。普通点只标记异常，保留原始行，不自动重采。无标记时 `sample_valid=1`，有标记时为 0，多个原因用 `|` 分隔。

| `quality_flag` | 触发条件 |
| --- | --- |
| `FLEXOR_STALL` | 屈肌运动期间高电流停滞，释放后记录反馈 |
| `ARRIVAL_TIMEOUT` | 超时前未能连续 30 帧确认到位，即使末帧在 ±3° 内也标记 |
| `ARRIVAL_OUT_OF_TOL` | 初始实测位置与目标相差超过 3°，例如伸肌接续起点不足 |
| `FINAL_OUT_OF_TOL` | 最终实测位置与目标相差超过 3°，包括到位超时行 |
| `HOLD_OUT_OF_TOL` | 主动电机 T2 末秒最大绝对误差超过 3°，记录在 `hold_max_error_deg` |
| `LARGE_TENSION_DELTA` | 主动电机收线位移绝对值大于规划步长，首点使用该段标称步长 |
| `REVERSE_STEP` | 实际步长与规划步长方向相反 |
| `SMALL_STEP` | 实际步长绝对值小于规划步长绝对值的 20%，含零位移 |
| `LARGE_STEP` | 实际步长绝对值大于规划步长绝对值的 200% |

### 左右手食指和中指稳定采集

左右手四指屈肌运动期间，伸肌以 `+0.04 A` 放线。伸肌达到 +500°（深屈、单屈）或 +200°（浅屈），或主动屈肌首次进入 ±3°，即停止主动放线。稳定到位后切换为 −0.05 A 张紧。

伸肌主动回程时，深屈和浅屈均以 `+0.04 A` 放线。单电机扫描和顺序屈曲回程均检查浅屈反馈位置。每步开始时或运动中达到 `+180°`，浅屈立即切到 `0 A`，本步内不再放线。深屈放线和伸肌位控继续，到位后按原策略张紧。该阈值只切断主动放线电流，惯性或外力仍可能使位置超过 +180°。浅屈主动收线终点仍为 −190°。

四组采集均使用以下策略。下文电机编号以右手食指为例，其他手指按本节开头的映射表替换，CSV 列名使用实际电机编号。

- M11 伸肌主动回程时，M14 外展和 M15 内收跟踪本次 M01 深屈去程在对应 M11 位置采到的侧向位置。目标在去程曲线内插值，超出曲线范围时使用边界值。两路以配置值的 20% 作为 KP，KD 使用配置值，电流前馈为 `−0.05 A`。到位后 M11 执行 T2，M14/M15 保持辅助位控，其他路以 `−0.05 A` 张紧，3 秒后记录反馈。
- M17 浅屈单独位控移动时，M01 深屈保持 `0 A`。M17 到位后保持目标，M11 伸肌、M14 外展和 M15 内收先以 `−0.05 A` 张紧 `0.5 s`。随后 M01 也切到 `−0.05 A`，从此时开始 M17 的 3 秒 T2 窗口，结束后记录最终反馈。各张紧通道均使用纯电流控制。
- M17 开始前以 `±3°` 确认食指五路电机回到 `0°`。若超时且反馈有效，释放输出 `0.5 s` 后用相同容差重试一次。重试仍未到位且反馈正常时，记录重试结果并继续浅屈采集。稳定采集的回零结果及食指各通道反馈会显示在启动 `ros2 launch` 的终端。
- 稳定采集写入 `positions_stabilized_*.csv`。伸肌回程的补偿目标记录在 `motor_<编号>_assist_target_deg`。浅屈样本标记为 `staged_tension`，用 `motor_1_pos` 减去 `motor_1_pos_before_deep_tension_deg`，可以计算 M01 加入张紧后的位置变化。

### 左右手食指和中指深浅屈顺序采集

**两种组合均由伸肌分两段主动回程。** 去程末点到本组基准沿 10° 网格采样，本组基准到 0° 沿 20° 网格采样。每个大组独立测量一次基准。

以下以右手食指为例。左右手食指、中指均按第一路每 20° 一组、第二路每 10° 一点采集，默认每指 35 组。两路都保留末端边界，最后一步可以小于标称步长。可用 `motor_endpoints` 覆盖边界。

| 采集顺序 | 第一路固定位置 | 第二路去程目标 | 大组数 | 每组去程目标数 |
| --- | --- | --- | ---: | ---: |
| 先深屈再浅屈 | M01 从 −20° 到 −500° | M17 从 0° 到 −190° | 25 | 20 |
| 先浅屈再深屈 | M17 从 −20° 到 −180°，末组 −190° | M01 从 0° 到 −500° | 10 | 51 |

#### 每组如何采集

1. **记录本组基准。** 全手回零后，第一路屈肌到达条件位置并保持位控，其余电机以 −0.05 A 张紧。确认到位并保持 3 秒后，记录 28 路反馈。此时的 M11 实测位置是本组回程切换步长的基准。
2. **采集去程。** 第一路保持原目标，第二路先定位到 0°，再按 −10°、−20° 等目标收线到边界。第二路的 0° 采样与上一步的基准分别记录。若第二路张紧后位置为负，放线到 0° 时 M11 保持张紧。第二路收线时 M11 以 +0.04 A 放线，沿用伸肌放线截止条件，到位后恢复 −0.05 A 张紧。两路位控须连续 30 帧在目标 ±3° 内，随后固定观察 3 秒，期间超差记为 `HOLD_OUT_OF_TOL`，不重新计时。
3. **采集伸肌回程。** M01 和 M17 退出位控。M11 从去程末点沿 10° 绝对网格递减，补采本组基准，再从严格低于基准的下一个 20° 整数倍采到 0°。基准与网格重合时只采一次。若去程末点已等于或低于基准，从当前实测位置直接进入 20° 段。若基准非正，按 10° 网格采到 0°。若去程末点非正，跳过主动回程。
4. **全手回零。** 完成本组后，进入下一组前或采集结束时执行全手回零。这段回零不计入伸肌回程采样。

例如右手中指先深屈再浅屈，M09 去程末点为 +223.1°，本组基准为 +219.8°。下表列出两段采样目标。实际控制保留基准的原始精度。

| 阶段 | 采样目标 |
| --- | --- |
| 10° 网格至基准 | 220° → 219.8° |
| 20° 网格至 0° | 200° → 180° → 160° → 140° → 120° → 100° → 80° → 60° → 40° → 20° → 0° |

#### 回程控制与数据核对

- M11 位控移动期间，M01 和 M17 以 +0.04 A 放线。M17 达到 +180° 时切到 0 A，本步内不再主动放线。M11 到位后执行 T2，M01 和 M17 以 −0.05 A 张紧 3 秒后采样。
- M14、M15 根据 M11 目标位置插值跟随侧摆曲线。参考点取自回零反馈、当前采集顺序已记录的有效条件基准和本组有效去程点。跟随增益与单电机伸肌回程一致。
- 数据保存在 `<hand>/<finger>/positions_flexion_order_*.csv`。按 `flexion_order` 和 `condition_index` 分组，按 `step_index` 排序。每点记录 28 路实测位置、相对本组基准的位移、`sample_valid` 和 `quality_flag`。

| 核对内容 | 右手食指 CSV 字段 |
| --- | --- |
| 本组回程分段基准 | 取 `sample_mode=condition_baseline` 行的 `motor_11_pos`。该行 `direction=reference`，组内点号为 0 |
| 去程 | `direction=flexion`。首个 `sweep_target_deg=0` 对应第二路屈肌的 0° 目标。放线指令和张紧前的伸肌反馈分别见 `motor_11_moving_cmd_current_a`、`motor_11_pos_before_tension_deg` |
| 伸肌主动回程 | `direction=return`、`sample_mode=extensor_return`、`sweep_motor_id=11`。目标 `sweep_target_deg` 从本组基准以上降至基准后切换步长，完整回程的末目标为 0°。实际到位位置见回程行的 `motor_11_pos` |
| 侧摆辅助 | `motor_14_assist_target_deg`、`motor_15_assist_target_deg` 记录跟随目标。回程时第一路已退出位控，`condition_error_deg` 留空 |

旧版先浅屈再深屈可能包含 `sweep_motor_id=1` 的深屈回程。分析伸肌主动回程时请筛选 `sample_mode=extensor_return`，再核对基准以下的步长和末点目标，以区分旧版全程 10° 回到 0°、仅回到基准及新版分段回程数据。

第一路条件定位超时记为 `condition_timeout`，跳过依赖该条件的组内动作。第二路扫描或伸肌回程超时记为 `ARRIVAL_TIMEOUT`，继续下一点。停滞时按本节的恢复流程执行一次额外回零。反馈失效或电机故障仍会中止采集。

### 单独运行某一部分

下列命令均可替换为左右手食指或中指。仅采单电机时默认使用 T2，文件名为 `positions_YYYYMMDD_*.csv`。单独运行任一种组合时，默认采集去程和回程，并生成新的 `positions_flexion_order_*.csv`。

```bash
# 单电机扫描，默认采用 T2
ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 \
  ros2 launch yhand_mapping motor_position_collect_launch.py \
  target_hand:=right finger:=index index_stabilize:=false

# 先深屈再浅屈，含 M11 主动回程
ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 \
  ros2 launch yhand_mapping motor_position_collect_launch.py \
  target_hand:=right finger:=index flexion_order:=deep_then_shallow

# 先浅屈再深屈，含 M11 主动回程
ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 \
  ros2 launch yhand_mapping motor_position_collect_launch.py \
  target_hand:=right finger:=index flexion_order:=shallow_then_deep
```

### 从指定大组恢复

故障排除后，用 `flexion_order` 选择顺序，用 `start_group` 指定从 1 开始的组号。恢复时跳过单电机、另一种组合及指定组之前的动作。先执行回零，再从指定组的第一个点开始，直到该顺序结束。默认另建 CSV 并保留组号，旧文件不变。若中断发生在组内，另建文件时可指定该组重新采完整组。

```bash
# 右手食指直接从先浅屈再深屈第 1 组开始。若前 3 组已完成，改为 start_group:=4
ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 \
  ros2 launch yhand_mapping motor_position_collect_launch.py \
  target_hand:=right finger:=index flexion_order:=shallow_then_deep start_group:=1
```

组号按当前边界和 20° 大组步长计算。默认先浅屈再深屈为第 1～10 组，先深屈再浅屈为第 1～25 组。恢复前请对照旧 CSV 的 `flexion_order` 与 `condition_target_deg`，旧版 5° 大组的组号不能直接沿用。两种顺序的侧摆参考仅使用本次运行采到的数据。

### 续写已有的顺序屈曲 CSV

传入 `resume_csv` 后，程序跳过单电机扫描，默认直接采集先浅屈再深屈。仅传文件名时，从当前输出目录的 `<hand>/<finger>/` 下读取。也可传入绝对路径。原 Python 入口使用 `--index-stabilize --resume-csv 文件名` 可进入同一流程。

```bash
# 将文件名替换为已有的组合采集 CSV，运行前先备份
ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 \
  ros2 launch yhand_mapping motor_position_collect_launch.py \
  target_hand:=right finger:=index flexion_order:=shallow_then_deep start_group:=1 \
  resume_csv:=positions_flexion_order_YYYYMMDD_HHMMSS_ffffff.csv
```

续写前会锁定文件并核对表头、手侧、手指和记录完整性。若同一顺序已有起始组或后续组的记录，程序拒绝追加，避免重复采样。续写只在文件末尾追加数据，不重复写表头。不同采样步长的历史数据保持原样，分析时请按 `flexion_order`、`condition_target_deg` 和 `sweep_target_deg` 区分实际目标。
