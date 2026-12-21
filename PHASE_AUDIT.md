# Phase 1：MacLight signal phase audit

日期：2026-09-29。状态：**静态审计完成；严格 two-phase candidate 未通过生成门槛，标准化执行层与 LibSignal 动态验收尚未完成。**

## 1. 范围、来源与修改记录

工作目录是 `C:/Code/TSC-2bin-benchmark`，主代码在根目录；另有 `LibSignal-master/` 副本。两处都没有 `.git`，无法证明来源 commit/branch。README 指向 DaRL-LibSignal/LibSignal；抽查 `world/world_sumo.py`、`environment.py`、`README.md` 与内层副本字节一致，但这不证明所有文件一致或上游版本。未发现仓库 AGENTS.md。

未更改现有算法、reward、训练流程或原 MacLight 文件。新增文件如下：

- `tools/inspect_maclight_tls.py`：仅使用 Python 标准库的独立、可重复运行审计。
- `data/tsc2bin/base_network/ff_original.net.xml`：原网络字节级备份。
- `data/tsc2bin/legacy_reference/ff_light_phase.xml`：参考附加文件，不加载到实验中。
- `artifacts/tls_inspection.csv`、`artifacts/tls_inspection.md`：逐相位完整状态、movement 映射和人工可读表格。
- `artifacts/tls_movements.csv`、`artifacts/movement_groups.json`：逐受控连接的几何映射。
- `artifacts/tls_axis_conflicts.csv`、`artifacts/tls_summary.json`：冲突清单与审计汇总。
- `artifacts/action_semantics.json`：最小机器可读逻辑动作契约，明确为 `audit_only_not_executable`，不能作为可部署控制器。
- `artifacts/original_sumo_smoke.log`、`artifacts/original_sumo_tripinfo.xml`：原网络诊断结果。
- `artifacts/audit_verification.txt`：离线验证结果。
- `PHASE_AUDIT.md`：本报告。

原网络 SHA256：`f3b8efbdb5d7494ce265ce04bf0fc0df80cd905e01fed3f2337ef20530369e88`。源文件和备份字节一致；备份不是候选网络。审计脚本不会改写 XML。

`ff_normal.sumocfg` 和 `ff_hard.sumocfg` 仅引用 net 和 route，没有加载 `ff_light_phase.xml`。后者仅含 E1 的 program 0，不能误当成全网独立 TLS 配置。未复制旧 demand 为新实验输入；smoke test 直接引用源项目旧 normal routes，仅用于诊断。

## 2. 路口、相位及 movement

共 16 个信号路口：B1–B4、C1–C4、D1–D4、E1–E4。每个路口均有 4 个入口、16 个 signal index 和 16 个相位。总计 256 条受控 lane-to-lane movement、256 条 phase 记录。

全部路口具有相同相位状态和方向语义：

| 原 phase index | duration (s) | 主要受保护方向 | 通行含义 |
|---|---:|---|---|
| 0 | 30 | H | 双向水平直行 |
| 2 | 15 | H | 单侧水平直行及左转 |
| 4 | 15 | H | 对侧水平直行及左转 |
| 6 | 15 | H | 水平双向左转 |
| 8 | 30 | V | 双向垂直直行 |
| 10 | 15 | V | 单侧垂直直行及左转 |
| 12 | 15 | V | 对侧垂直直行及左转 |
| 14 | 15 | V | 垂直双向左转 |
| 1,3,5,7,9,11,13,15 | 各 3 | TRANSITION | 含 yellow，部分同时保留 G/g |

每路口 8 个无 yellow 的 green phase、8 个含 yellow 的 mixed transition。不能把混合过渡相位误认为可选 green action。所有 phase 均保留四向右转的小写 `g`，因此若包含 permissive movement，所有原 green phase 实际都有 H 和 V 活跃连接；表中 H/V 表示主要受保护 `G` 方向，绝非严格轴隔离。

每个 signal index 的 fromLane、toLane、via、转向、输入/输出几何向量、junction request index 见 `tls_movements.csv`；逐 phase 的完整受控连接及字符见 `tls_inspection.csv`，Markdown 亦列出全部相位和连接。

## 3. H/V 定义、内部连接与边界

从 incoming lane shape 的末端非零切向量判断轴，允许距水平/垂直轴 22.5 度以内；超出范围归入 other 并报告。outgoing shape 起点切向量独立记录。左、直、右转统一按进入路口的 approach 归组，因此 H 左转离开时可进入 V。这是分组约定，不是车辆永远不跨 bin 的假设。

未使用 lane 名字判断 H/V。转向类别来自 connection.dir；内部 via lane 保留并用于匹配 junction.intLanes，解析全部受控 connection，而非只取一个 link。所有 256 条连接成功归组，other 为空。

16 个信号路口（包括 4 个角、8 个边缘和 4 个内部）均保持四入口，外部边界接入道路补足方向，不存在信号边界路口缺失 H/V 的特例。外围非信号节点不纳入 TLS action space。

## 4. 冲突审计与候选判断

冲突映射为 connection.via → junction.intLanes 位置 → request.index。没有假设 TLS linkIndex 恒等于 request index。读取 request.foes 时右端为 index 0，任一方向报告 foe 即计入冲突。该筛查是必要的保守检查，不构成动态安全证明，尤其不证明 permissive g 的让行行为。

原网络每个 phase 中同时亮 `G` 的 movement：未发现 foes 冲突。将每个轴的全部 movement 同时改为 `G`：每个路口 H 有 4 对、V 有 4 对冲突，共 128 对。全部逐一列在 `tls_axis_conflicts.csv` 和 Markdown 表中。

B1 示例：H 的 signal 5/6（C1B1 两条直行 lane）与 signal 15（A1B1 左转）冲突；signal 7 与 13/14 冲突。V 的 1/2 与 11、3 与 9/10 冲突。其他路口同样存在对向直行与受保护左转冲突。

**结论：统一 H/V approach 分组可行；保留全部 movement 且全部受保护的严格两个 green state 不可直接构造。没有生成 candidate net 或 additional TLS。** 不删除左转，不将它们静默改为 permissive，不删除 yellow。

两条可行性研究路线（均尚未实施/认证）：

1. H/V 两个宏动作，执行层内部保留受保护直行/左转子相位；逻辑动作仍为 0=H、1=V，但物理 green 数超过两个。需要定义子相位分配、最小绿、抢占规则及全部转换，并给所有 baseline 同样通行权限。
2. 保留两个物理轴绿灯，将部分左转设为 permissive g；需验证 priority/response、内部等待位置、让行规则、排队与冲突，并明确这改变 protected-turn 权限。现有 foes 检查不能证明该路线安全或不可行。

原始跨轴 permissive 右转是否保留也必须成为统一契约，不能忽略其对 two-bin 有效绿灯定义和公平性的影响。

## 5. 最小动作契约与 LibSignal 适配点

`action_semantics.json` 提供 0=H、1=V 到原 green 子相位集合的映射，yellow 列于 transitions，永远不作为 RL action。该文件只实现审计与未来适配的数据接口，未实现信号执行器，未接入 controller。

有效绿预算 `C_effective = G_H + G_V`；若 C 指墙钟周期，则必须额外计入 yellow、clearance 及子相位切换损失，不能同时把 C 当有效绿预算和墙钟时间。a=0/1 时只保持对应轴；切换、min green、pending action 和计时必须由执行层处理，值尚未选定。

静态入口与适配点：

- `configs/sim/sumo4x4.cfg` 是 JSON；dir 与 roadnetFile/flowFile 拼接得到输入路径。combined_file 如设置则以 sumocfg 启动；相对路径依赖工作目录。
- `world/world_sumo.py:World.__init__` 启动 TraCI/libsumo、获得 signal IDs，构建 Intersection。`generate_valid_phase` 运行 500 simulation steps 收集出现的状态，过滤含小写 y 的状态，并按首次发现顺序构建 green actions。应改为读取明确 program 的完整 logic 和显式逻辑映射，避免采样漏相、启动副作用及顺序含糊。
- `Intersection.__init__` 将 green actions 编号后调用 create_yellows 并重建 SUMO program。因此只替换 net 文件不够，原 XML transitions 会被重建。
- phase_available_startlanes/lanelinks 只计 `G`/`s`，遗漏 permissive `g`，且只取每个 signal index 的第一个 controlled link。需与选定契约一致，否则观测/pressure 与真实通行权限不一致。
- `create_yellows` 对退出 G/g 的连接写入 r 而非 y。`pseudo_step` 在 current_phase_time 达到 yellow_phase_time 后直接切目标 action，后面的计时重置条件处于不能满足的分支。需独立修复和状态机验证后才能用于标准化实验。
- 当前 yellow 时间取原程序最短 phase duration，配置里的 yellow_length 并未在这里被直接使用。min green 和控制周期不能据此认为已统一。
- DQN/PPO/PressLight/FixedTime/MaxPressure 等读取 len(intersection.phases)，CoLight 取全网 phase 数最大值，MPLight 逐路口读取。`environment.py:TSCEnv` 从 agent.action_space 建立 MultiDiscrete。相位数量兼容不等于模型语义、movement observation 或 SUMO 实现均兼容。
- `trainer/`、`agent/` 保持不变。本次不将宏动作冒充两个已经验证的 physical phases。

## 6. 验证与限制

独立审计命令：`python tools/inspect_maclight_tls.py`。无第三方依赖，支持 --net/--output。解析成功，所有 signal state 长度与连接覆盖一致，全部原 protected-green 冲突筛查通过。附加离线检查见 `artifacts/audit_verification.txt`。

找到了现有 `2bin_DRL_TSC` conda 环境内的 SUMO 1.12.0 二进制。默认 Python 缺少 sumolib/traci/libsumo/gym/cityflow；该 conda 环境有 traci/libsumo，但缺少 sumolib/gym/cityflow，SUMO_HOME 未配置。没有安装新依赖或改动环境。

原网络 smoke 命令（PowerShell，仓库根目录）：

```powershell
& 'C:\Users\pliu0073\.conda\envs\2bin_DRL_TSC\Lib\site-packages\sumo\bin\sumo.exe' --net-file data/tsc2bin/base_network/ff_original.net.xml --route-files C:/Code/MacLight-main/env/map/ff_normal.rou.xml --begin 0 --end 120 --seed 0 --no-step-log true --duration-log.statistics true --collision.check-junctions true --log artifacts/original_sumo_smoke.log --tripinfo-output artifacts/original_sumo_tripinfo.xml
```

正常结束于 120s；插入 263 辆，运行中 236 辆，27 辆完成行程，等待插入 2 辆。日志未报告 collision。仅说明原网络可加载和车辆可通行，不是两相位安全证明、不评价性能、不构成新 demand。版本比网络文件生成版本旧，且 SUMO_HOME 缺失触发 schema 查找警告；加载成功不等于完整独立 schema/netconvert 验证。

这是 SUMO CLI smoke，不是 TraCI/libsumo 或 LibSignal world smoke。未生成 candidate，故 candidate network validation、候选切换测试及 candidate smoke 均未执行；LibSignal 完整加载因缺失依赖和候选定义尚未建立而未完成。不能将上述项目标记为通过。

## 7. 验收状态与后续问题

- [x] 原网络备份并验证字节一致。
- [x] 全部 TLS、phase、movement 自动解析并形成可读表。
- [x] 几何 H/V grouping、内部 connection 映射和边界情况已审计。
- [x] yellow 在逻辑动作契约中明确分离。
- [x] protected-turn 冲突完整列出，明确严格全受保护两相位不通过。
- [x] 原网络 120 秒 smoke 正常结束。
- [ ] 两相位或宏动作物理执行设计验证及实现。
- [ ] candidate SUMO validation 和 candidate smoke（候选未生成）。
- [ ] LibSignal world/environment 成功读取新定义（未验证）。

因此本阶段不能宣布全部验收通过。下一步仍属于 Phase 1：确定 protected 子相位宏动作还是 permissive-turn 路线；确定跨轴右转权限、有效周期与墙钟周期、min green/yellow/clearance；补足现有环境依赖；修复并验证 LibSignal 相位读取和转换状态机；最后进行 candidate 动态验证。此前不进入新需求生成、T2/T3、训练或扩展实验。

## 8. 用户激活环境后的复核

已从应用终端确认用户提示符为 `(2bin_DRL_TSC)`。工具独立启动的 shell 仍继承 base；通过目标环境 Python 绝对路径及 `conda run -n 2bin_DRL_TSC` 验证，均选中正确环境。

补充并修正此前仅按模块路径判断依赖可用性的结论：`sumolib` 目录存在，但实际只作为 namespace 导入，缺少 `checkBinary`、`net`；`traci` 和 `libsumo` 文件存在，但实际导入均因缺少 `sumolib.miscutils` 失败。`gym`、`cityflow` 缺失，`gymnasium` 可导入但不能自动替代现有代码的 `import gym`。目标环境内 SUMO_HOME 仍未设置。

直接导入 `world.world_sumo` 首先触发 `world/__init__.py` 对 CityFlow world 的导入，因缺少 cityflow 失败；`environment` 导入因缺少 gym 失败。激活成功不等于当前 LibSignal 所需依赖齐全。此次未安装包、未修改环境变量或训练代码。详细结果新增于 `artifacts/environment_recheck.txt`。原 SUMO CLI smoke 成功的结论不变，Python 接口/LibSignal 加载仍未通过。

## 9. SUMO-only 环境修复完成

用户授权更新依赖后已修复 SUMO Python 包、统一 SUMO 1.26.0、补装 Gym/LMDB/PFRL 和训练入口所需 PyG 包，并将 CityFlow 导入延迟到其 world 实例化。新增 Windows 原生库加载顺序规避（world/__init__.py、run.py）。完整改动、包版本、前后环境快照与限制见 `artifacts/ENVIRONMENT_REPAIR.md`。

**更新此前的环境阻塞状态**：原网络现已通过实际 TraCI、libsumo 和 LibSignal 两种 SUMO World 的加载/reset/60 秒 smoke；每个路口读取 8 个原 green actions。训练入口帮助页通过。该结果仅针对原网络，不能勾选 candidate 验证和标准化 phase 验收。原有 protected-turn 冲突结论及相位执行层问题不变。
