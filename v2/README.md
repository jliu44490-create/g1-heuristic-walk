# G1 Heuristic Learning V2

原生 MuJoCo 3.10.0、浮动基座 Unitree G1 29 DoF、关节 PD 力矩。V2 增加了受限程序编辑、逐代训练、训练选优、四组对照和一次冻结留出评测。V1 发布版本是 `cef4822be0c8361c7770fe3516e7aef65fe83660`。V2 独立工作树和分支只增加 `v2/`，原模型、控制器和 V1 命令沿用发布版。冻结评测提交是 `14e33207118a5582a34de4c0c60a9de816b37923`。

## 实验演示影片

- [四组同步留出对照（1:01）](videos/g1-v2-holdout.mp4)使用三个留出场景。`M0.85-y+00-s1` 无推扰且四组都通过。`M0.65-y-30-s2` 中 CEM-only 通过、其余组因躯干超过倾角阈值早停。`M0.85-y+30-s2` 中结果相反。每组使用同一初态、追踪镜头和时间轴，早停时画面停在最后记录的物理状态。实时栏显示世界 +X 速度、2 ms 积分步数和已确认的左右交替落脚。评分在回合结束后显示。片尾汇总全部 132 个留出回合。纯程序组与组合组均保留 V1，和 Fixed 的逐例成绩相同。四组均未达到主集和速度外推门槛。
- [纯程序组学习过程（2:53）](videos/g1-v2-learning.mp4)取自 `live/hl/revisions/001`、`002`、`003`、`008`、`015`、`016`。每章展示提交时的反馈、日志记录的理由、`change.diff` 原文节选、相应训练回放、单例评分、九例训练评分及选优回执。前四章回放 `T1-y+20`，后两章回放 `T3-y+20`。六个候选均被拒绝，下一次提交仍可用其反馈。完整实验见[结果报告](RESULTS.md)。两部影片均为英文字幕、无音轨的仿真实录，范围限于归档中的 G1 平地实验。

### 从冻结归档重新生成影片

在仓库根目录执行。依赖为 Python 3.11、MuJoCo 3.10.0、NumPy 2.4.6、Pillow 11.3.0、EGL、DejaVu Sans 字体和带 `libx264` 的 FFmpeg（已用 4.4.2 验证）。启动前激活 `unitree_sim_env` 或使用配置好的环境中的 Python，将 `archive` 设置为只读外部归档 `g1-hl-v2-item8-20270101` 的实际路径。

```bash
conda activate unitree_sim_env
archive=../g1-hl-v2-item8-20270101
out=$(mktemp -d)
MUJOCO_GL=egl python -B v2/make_demo_videos.py --archive "$archive" --verify-only
MUJOCO_GL=egl python -B v2/make_demo_videos.py --archive "$archive" --output "$out"
```

[来源清单](videos/demo-sources.json)记录影片与归档文件的 SHA-256、逐片段的播放和仿真时间、案例和指标，以及源码 diff 的行号。它使用相对于归档或仓库根目录的路径。完整的 NPZ、逐例结果和 live 修订日志保存在外部归档中，仓库提供冻结汇总和校验所需的公开证据。缺少依赖档案时，生成脚本会报告缺失文件。脚本读取已保存的 `qpos`、`qvel` 和时间，通过 `replay_v2.py` 调用 MuJoCo 计算画面，无需训练、执行评测或积分新轨迹。跨 GPU、驱动和 FFmpeg 版本生成的画面或 MP4 哈希可能不同。

## 运行

在当前仓库根目录执行。复跑命令使用新的归档目录。固定依赖为 Python 3.11.15、MuJoCo 3.10.0、NumPy 2.4.6、SciPy 1.15.3。回放视频使用 EGL 和 ffmpeg。

```bash
py=/mnt/UbuntuData/conda/envs/unitree_sim_env/bin/python
archive=/mnt/UbuntuData/g1-hl-v2-item8-20270101
lock=308c605260756dbccf097b7a5675567fd81630469fb215931b8fb149525bc438
scratch=$(mktemp -d)
"$py" -I -B v2/evaluate_v2.py --lock-sha "$lock" nominal --output "$scratch/nominal"
"$py" -B v2/test_v2.py -v
"$py" -B v2/replay_v2.py \
  "$archive/live/hl/revisions/001/evaluation/train__T1-y+20.npz" --verify
"$py" -B v2/replay_v2.py \
  "$archive/live/hl/revisions/001/evaluation/train__T1-y+20.npz" --start 7.5 --end 9.8 --every 0.1
"$py" -B v2/replay_v2.py \
  "$archive/live/hl/revisions/001/evaluation/train__T1-y+20.npz" --video "$scratch/failed.mp4"
"$py" -B v2/reproduce_v2.py --arm hl --revision 001 --output "$scratch/offline-001"
```

`reproduce_v2.py` 省略 `--arm` 会在新目录离线复跑整个训练日志和内层 CEM，并校验代标识及最终选优。命令重用归档过的程序，标记为 `offline-replay`。要独立复核冻结后的留出结果，可用归档发布的种子清单和同一冻结输入另开审计目录。此复跑会再执行 132 回合。

```bash
"$py" -I -B v2/evaluate_v2.py --lock-sha "$lock" holdout \
  --frozen v2/evidence/frozen.json --private v2/evidence/holdout_seeds.released.json \
  --output "$scratch/holdout-audit"
"$py" -B v2/report_v2.py --archive "$archive" --output "$scratch/report" --audit
```

## 接入 Coding Agent

```bash
run="$scratch/new-campaign"
"$py" -B v2/train_v2.py --run "$run" init --mode live --lock-sha "$lock"
"$py" -B v2/train_v2.py --run "$run" context --arm hl --output "$scratch/input.json"
# Coding Agent 读取 input.json、失败回合和轨迹，再写完整规则文件。
"$py" -B v2/train_v2.py --run "$run" submit --arm hl \
  --source "$scratch/candidate.dsl" --context "$scratch/input.json" --origin live-agent \
  --rationale '提交前诊断' --prediction '提交前预测' --experience-use '使用的反馈与代号'
"$py" -B v2/train_v2.py --run "$run" context --arm hl --output "$scratch/next-input.json"
```

[规则接口](agent_interface.md)支持关节目标、相位、内部速度指令和小型反馈记忆。每次提交都保存完整代码、参数、父版、事前输入输出、哈希、diff、逐例评分、失败 ID、行为差异及选择回执。新代可以引用被拒绝代的经验。拒绝回放可用 `repeat-rejected`，会记录重跑前后 best 文件 SHA-256，复跑费用单列。训练候选比较按成功数、跌倒数、训练总分依序判定，任何无效回合或跌倒数增加都会拒绝。已完成代由追加日志保存，best 用原子替换，日志提交后中断可从历史恢复。非法语法在训练前记录为无效提交并占一次候选。程序允许执行却在具体观测上出错时，该回合计为无效失败。

`cem --arm cem` 只搜 V1 参数。组合组可先提交程序到 `hl_cem`，或者用 `mirrored-live` 同步经过独立训练评测的本次 Coding Agent 版本，之后 `cem --arm hl_cem` 封闭逻辑阶段并搜索参数。组合组也可将训练全通过的逻辑候选作为探索种子，在计划档案中同时保留严格选优产生的 incumbent。内层候选仍须通过同一选择规则才能更新 best。三个学习组分别最多 24 次提交，固定组共享初始训练评测，组合组内层也计入同一上限。CEM 每 5 个候选选 2 个精英，最多 4 轮。组间报告真实样本数和成本。原始运行由同一 Coding Agent 按实际训练回传逐代编写逻辑。组合组复用的程序和离线审计分别标记。

## 冻结边界与指标

[协议](protocol.json)先于任何计入实验的评测提交。[评测锁](evaluator.lock.json)覆盖原始 MJCF、资源、V1 控制文件、所选参数和 V2 解释器、物理、评分及入口，另有独立留出配置的 SHA-256。外层训练通过独立 Python 进程提交仅含策略文本和参数的 JSON。白名单 AST 自行解释数值语句，传入候选的观测是标量。策略不能访问仿真对象、文件、留出场景或评分过程。训练上下文没有留出结果。留出评测验证四个产物身份后写一次启动记录并评完；原始实验完成后才发布留出种子用于复核。任务已给出种子，本机操作员与训练程序同 UID。因此盲测依靠入口、时间顺序和归档约束，管理员级别或训练入口 Python 源文件写权限仍属信任边界。

训练种子 81711/81712/81713 由 PCG64 生成三初态，每个初态在 0.30 m/s、有效摩擦 0.85 下执行无推和 ±20 N 共 9 例。留出有 0.30 m/s 下 3 摩擦 × 3 推法 × 3 初态，以及 0.20/0.40 m/s 无推各 3 例，总计每组 33 例。训练和留出按数值去重。每例从原始平地名义姿势初始化一次，末端也检查骨盆高度、躯干真竖轴和非足环境碰撞。关闭 MuJoCo 自动重置。横推以世界坐标施于骨盆体质心，由评测器独占写入。每次接触读取实际合成的两个切向摩擦系数并核对目标值。

落脚按每足 40 ms 连续低于 10 N、随后 30 ms 连续至少 30 N 确认。左右相邻转换才计步。正载荷为支撑，每足先按接触法向力加权，再按两脚累计支撑时间计算滑速。轨迹保留每步时间、根和全部关节状态、预热状态、目标角、电机实际控制量、逐接触和合成摩擦、足载荷、滑速和骨盆外力。外推结果使用相同成功门槛。跟踪误差使用世界 +X 速度。扰后恢复是推完之后首个合格 0.2 s 窗口的结束时刻，窗口均值和推前速度均值的距离及横向速度均通过协议阈值。若全程后才判定距离或滑移失败，逐例 CSV 的 `result_decision_time_s` 为回合结束时刻。

V1 固定组保留 1.2 s 后内部指令 0.52 的原始闭环。留出扫速考核的目标是世界速度，V1 固定组和 CEM-only 不具备外部速度命令入口。V2 的落脚、躯干判据和足滑计算与 V1 的发布指标不同，名义核对比对同轨迹的净前进和侧偏。训练和留出报告按 V2 的同一评测器计算。生成服务的 token 数和费用未知，实验未另外下单或调用付费 API。

## 归档

- [结果和成本](RESULTS.md)
- [逐例留出 CSV](evidence/holdout.csv) · [逐例配对胜负](evidence/paired.json) · [训练尝试 CSV](evidence/training.csv)
- [冻结四组产物](evidence/frozen.json) · [训练提交和版本快照](evidence/training_snapshots.json) · [轨迹索引](evidence/trajectory_manifest.json) · [机器汇总](evidence/summary.json)

完整归档在 `/mnt/UbuntuData/g1-hl-v2-item8-20270101`。`nominal/` 保存 V1 与 fixed 名义核对；`live/fixed/evaluation/` 是共享训练初评；`live/<组>/revisions/<代>/` 保存各自输入、经验、diff、评测和回执；`holdout/` 保存同一次冻结留出的 132 条原始轨迹和详细 JSON；`repeat-hl_cem-001/` 保存拒绝回放。轨迹索引里列出的路径相对于归档根目录。训练和留出所有轨迹以压缩 NPZ 保存，`replay_v2.py --verify` 可按原动作和外力重新积分。
