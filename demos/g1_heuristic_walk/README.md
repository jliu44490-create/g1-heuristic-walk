# G1 29 自由度闭环启发式行走

在本机原生 MuJoCo 中，让浮动基座 G1 沿世界 +X 行走。每回合从 `(-10, 0, 0.793)` 米起步，利用场景原有平地避开 +X 原点附近的障碍。载入本仓 [scene.xml](../../unitree_robots/g1/scene.xml) 和 [g1_29dof.xml](../../unitree_robots/g1/g1_29dof.xml)，物理步长 2 ms。回合只在起点初始化一次，随后只写 29 路关节力矩。仿真直接读取状态和接触力，适用范围是这段平地及小幅初态扰动。

## 安装与运行

先按[发布包安装说明](../../README.md#安装)准备 Python 3.11.15 和[固定依赖](../../requirements.txt)。以下命令从本目录运行，`runs/` 用于保存新结果。

```bash
./demo eval --params artifacts/selected.json --output runs/evaluation.json
diff -u <(sed '/"evaluation_started_utc":/d' artifacts/evaluation.json) \
        <(sed '/"evaluation_started_utc":/d' runs/evaluation.json)
./demo replay --trial 0
./demo replay --trial 0 --baseline
./demo video --trial 0 --seconds 10 --output runs/g1_walk_comparison.mp4
```

评测、回放和视频默认读取归档的 `artifacts/selected.json`。评测和视频请传入 `--output`，默认输出名指向归档位置。实时回放需本地显示，Esc 可退出。回放和影片都可传 `--trial 1` 至 `--trial 3` 选择独立初态，`0` 是名义初态。

原生仓库版本为 `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d`。完整关节名、执行器索引、位置/速度索引和力矩上下限见 [joint_mapping.json](artifacts/joint_mapping.json)。

## 复跑训练和生成图表

使用现有首轮归档作为起点，可用发布版代码复跑第二轮搜索。训练要求输出子目录不存在。`--workers` 是并行进程数，可按机器资源调小。

```bash
mkdir -p runs
run=$(mktemp -d runs/repeat.XXXXXX)
./demo train --seed 60481 --rounds 8 --population 24 --workers 12 \
  --start artifacts/cem_80419/best.json --output "$run/cem_60481"
./demo eval --params "$run/cem_60481/best.json" --output "$run/evaluation.json"
```

以下命令在临时副本中使用首轮的[控制器快照](artifacts/cem_80419/controller.py.snapshot)和[训练脚本快照](artifacts/cem_80419/train.py.snapshot)复跑两轮。也可在临时副本里单独运行 `./demo baseline` 生成基线轨迹和关节表，或运行 `"${G1_PYTHON:-python}" -B training_report.py` 从冻结日志生成训练汇总及学习曲线。这两个入口会写入副本的 `artifacts/`。

```bash
release=$(cd ../.. && pwd)
scratch=$(mktemp -d)
cp -a "$release/demos" "$release/unitree_robots" "$scratch/"
(
  cd "$scratch/demos/g1_heuristic_walk"
  cp artifacts/cem_80419/controller.py.snapshot controller.py
  cp artifacts/cem_80419/train.py.snapshot train.py
  ./demo train --seed 80419 --rounds 9 --population 24 --workers 12 \
    --output runs/cem_80419
  cp "$release/demos/g1_heuristic_walk/controller.py" controller.py
  cp "$release/demos/g1_heuristic_walk/train.py" train.py
  ./demo train --seed 60481 --rounds 8 --population 24 --workers 12 \
    --start runs/cem_80419/best.json --output runs/cem_60481
  ./demo eval --params runs/cem_60481/best.json --output runs/evaluation.json
)
printf '复跑结果目录 %s\n' "$scratch/demos/g1_heuristic_walk/runs"
```

历史训练归档的 `simulation.py` 摘要指向终点检查修复前的版本。包内提供验收时使用的修订版，保持原时间步数，并在回合终点补查接触、倾角和侧偏。上面的训练命令使用该修订版，历史训练的逐字节复现仍需要训练时的仿真源文件。冻结评测代码接受这项已记录的源版本变更。

## 从基线到本机学习

1. 将公开控制器的直行路径移植为关节目标，再按模型的关节范围限位，输出裁剪到原生电机和关节限值交集内的 PD 力矩。保存[移植基线](artifacts/00_failed_baseline.json)的 25 Hz 轨迹。名义初态下跑满 10 秒且前进 2.162 米，但有效交替落脚为 0，未过步数门槛。载荷和足踝轨迹显示摆动脚多次卸载，抬升幅度仍不足。
2. 增加对称反相步态的膝抬脚量，按姿态与角速率、前向与横向速度调整关节目标，并按双脚载荷减慢离地、加快提前触地后的相位。未搜索的[初版](artifacts/01_contact_controller_nominal.json)在 8.188 秒因倾角超过 60° 判为跌倒，有效交替仅 1 次。
3. 以种子 80419 做 9 轮 CEM。最优候选在三个训练初态各有 34 次交替落脚，但最大侧偏约 0.64 米。固定反向改动的[航向试验](artifacts/02_heading_correction.json)让侧偏增至约 3.3 米，因此将航向和回线增益加入参数，以种子 60481 从第一轮搜索的最优解做 8 轮 CEM。两次均用每轮 24 个候选、三个固定训练初态，每个候选做完整的 10 秒回合或在首个跌倒时终止。共计 408 个候选、1,224 次训练回合。
4. 本机自定义分数奖励存活、净前进和交替落脚，惩罚跌倒、侧偏和支撑滑移。每回合净前进超过 3 米时，超出部分每米扣 1.5 分，提前结束的回合同样适用。每轮保留精英并更新高斯采样分布。模型摘要、种子、参数、单回合结果和失败原因见 [首轮 CEM](artifacts/cem_80419)、[第二轮 CEM](artifacts/cem_60481)和[训练汇总](artifacts/training_summary.json)。曲线包含每轮种群均分与历史最优分。[学习曲线 PNG](artifacts/learning_curve.png)

移植版本与许可见[发布包来源与许可](../../README.md#来源与许可)。

## 独立复测

第二次 CEM 的本机最高分为 22.742，出自第 7 轮（零基索引 6，候选 15）。冻结后，三个留出初态均跑满 10.00 秒、无跌倒、净前进超过 2.95 米，均有 32 次有效交替落脚。学习版的总滑移下降，单段最大滑移和最大侧偏高于移植基线。留出试验最大侧偏为 0.441 米，仍有可见的左右摆动。

| 初态 | 控制器 | 前进 m | 交替步 | 末端 Y / 最大侧偏 m | 双脚总滑移 m | 支撑滑移均速 m/s | 单段最大滑移 m |
|---|---|---:|---:|---:|---:|---:|---:|
| 名义 | 基线 | 2.162 | 0 | +0.167 / 0.170 | 0.853 | 0.058 | 0.024 |
| 名义 | 学习 | 3.025 | 32 | +0.152 / 0.409 | 0.763 | 0.058 | 0.035 |
| 留出 1 | 基线 | 2.176 | 0 | +0.178 / 0.181 | 0.857 | 0.059 | 0.024 |
| 留出 1 | 学习 | 2.952 | 32 | +0.195 / 0.413 | 0.764 | 0.058 | 0.031 |
| 留出 2 | 基线 | 2.161 | 0 | +0.142 / 0.146 | 0.857 | 0.059 | 0.023 |
| 留出 2 | 学习 | 2.991 | 32 | +0.162 / 0.441 | 0.767 | 0.059 | 0.033 |
| 留出 3 | 基线 | 2.178 | 0 | +0.139 / 0.142 | 0.855 | 0.058 | 0.024 |
| 留出 3 | 学习 | 2.992 | 32 | +0.195 / 0.403 | 0.764 | 0.058 | 0.031 |

表中八次回合均存活 10.00 秒。初态按滚转、俯仰、偏航（度），基座世界线速度（m/s），基座局部角速度（rad/s）的顺序给出，表内数值经舍入。

| 初态 | 滚转、俯仰、偏航 | 线速度 XYZ | 角速度 XYZ |
|---|---|---|---|
| 名义 | `0, 0, 0` | `0, 0, 0` | `0, 0, 0` |
| 留出 1 | `−1.130, +0.607, +0.763` | `+0.016, −0.017, +0.002` | `−0.047, −0.002, −0.008` |
| 留出 2 | `+1.029, +0.973, −0.859` | `−0.024, −0.020, +0.003` | `−0.002, −0.023, −0.001` |
| 留出 3 | `−0.831, −0.635, −0.471` | `+0.000, −0.003, −0.014` | `+0.032, −0.013, +0.023` |

每个初态在同一原点、关节姿势和零关节初速度下改变基座滚转、俯仰、偏航和六维速度。独立初态仅在选参后用留出种子 294731 生成，JSON 记录精确值以及每次确认的落脚时间。基线与学习版使用相同诊断和初态。[冻结参数](artifacts/selected.json) · [独立评测 JSON](artifacts/evaluation.json)

- **前进、侧偏** 取浮动基座的世界 X 净增量和有符号世界 Y 净增量，另报全过程最大绝对 Y 偏移。
- **有效交替落脚** 每只脚法向合力达到 15 N 视为支撑。一次落脚要求离开支撑至少 70 ms、足踝抬高至少 2.5 cm、向前摆至少 3.5 cm，随后连续受载至少 35 ms。首次有效落脚建立序列，后续只有左右转换才计为交替步。
- **支撑滑移** 对受载接触点的平面速度取法向力加权平均，再对各脚支撑时间积分并相加。均速以双脚支撑时间之和为分母。另报单脚单段连续支撑的最大积分。判定通过还要求均速 ≤ 0.075 m/s、单段 ≤ 0.075 m、双脚总滑移 ≤ 净前进的 45%。这些阈值属于本机 Demo。
- **跌倒** 基座低于 0.48 m、倾斜超过 60°、身体非足部受载触地或与场景障碍碰撞时，记首个触发时间并结束回合。控制和指标使用 MuJoCo 最近一次 2 ms 步进的接触解。

对比影片采用同一个名义初态，左右同时显示基线与学习结果，地面刻度间隔 0.25 米。归档影片为 H.264、1152×576、25 fps、246 帧（9.84 秒）。[打开对比影片](artifacts/g1_walk_comparison.mp4)
