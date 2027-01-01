# Coding Agent 训练接口

`train_v2.py context` 写出一份 JSON，包含当前 best 的完整策略和参数、逐例训练指标、训练轨迹路径和已经提交的经验。先读取 JSON 和有代表性的轨迹，再为下一代写一个完整 `.dsl` 文件。提交时给出诊断、事前预测以及引用的历史代或失败 ID。训练命令同步评测返回，下一次 `context` 打开新的训练反馈。先前的文件是版本历史，可以在另一个 run 中以 `offline-replay` 重放。

可写四个无参数代码块 `def sense():`、`def phase():`、`def leg():`、`def waist():`。可省略任意块，空文件直接用 V1 原控制器。规则支持数值常量、局部变量 `tmp_*`、赋值、条件、算术 `+ - * /`、单次比较和 `and/or/not`，以及 `abs/min/max/clip/sin/cos`。没有循环、属性、下标、模块、文件、仿真对象或进程接口。`leg` 分别在左右脚执行，局部变量不跨块。各块起始值见 `policy.py`，解释器和变量白名单见 `dsl.py`。

只读观测在每块可读。时间 `t`、`dt`，外部世界 +X 速度命令 `command_mps`，世界位置 `x/y/z`，世界速度 `world_vx/world_vy`，原 V1 考虑关节姿态率的 `roll/pitch`，航向坐标速度 `vx/vy`，基座角速度 `wx/wy/wz`，航向 `heading`，两脚上一步已解法向载荷 `left_n/right_n`，以及 V1 状态 `speed/phase/walk/crouch`。左脚 `sign=1`，右脚 `sign=-1`。

| 块 | 可写输出 |
|---|---|
| `sense` | V1 内部运动指令 `command`、跨步反馈记忆 `m0` 至 `m7`，初始化为 0 |
| `phase` | `contact_scale`，将 V1 相位速率乘以有限系数 |
| `leg` | `hip_pitch`、`hip_roll`、`hip_yaw`、`knee_target`、`ankle_pitch`、`ankle_roll` |
| `waist` | `waist_yaw`、`waist_roll`、`waist_pitch` |

训练仅能提交策略文本，HL-only 参数恒为 V1 selected。外层文本内容会进入不可覆盖的代目录。关节角和电机力矩始终由 V1 `Robot.torques` 限幅。程序运行错误计为失败，验证不通过的文本计入候选上限并保存。每次读取新回传时可以查看拒绝候选的诊断和行为差异，best 仍是训练选中的父版。
