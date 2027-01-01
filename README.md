# Unitree G1 启发式行走 Demo

这个 MuJoCo Demo 用接触反馈和交叉熵搜索调校 Unitree G1 的 29 路关节力矩。在名义初态和三个独立留出初态下，冻结控制器均走完 10 秒、未跌倒，有 32 次有效交替落脚，向前净移动 2.952–3.025 米。实验限于包内场景的一段平地与小幅初态扰动，面向仿真。

[对比视频](demos/g1_heuristic_walk/artifacts/g1_walk_comparison.mp4) · [学习曲线](demos/g1_heuristic_walk/artifacts/learning_curve.png) · [评测 JSON](demos/g1_heuristic_walk/artifacts/evaluation.json) · [冻结参数](demos/g1_heuristic_walk/artifacts/selected.json)

## 安装

验收环境使用 Linux x86-64、CPython 3.11.15。下列命令从发布包根目录运行，假设 `python3.11` 指向该版本。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -I -m pip install --only-binary=:all: -r requirements.txt
python -I -m pip check
```

[requirements.txt](requirements.txt) 固定了 Python 依赖版本。实时回放需要可用的桌面显示和 GLFW/OpenGL。离屏视频需要 EGL 和 `DejaVuSans.ttf`，使用 `imageio-ffmpeg` 的 FFmpeg 7.0.2 编码。在 Ubuntu 的桌面或无头环境中，可为视频安装下列系统依赖。

```bash
sudo apt-get install libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri fonts-dejavu-core
```

## 运行

```bash
cd demos/g1_heuristic_walk
./demo eval --params artifacts/selected.json --output runs/evaluation.json
./demo replay --trial 0
./demo video --trial 0 --seconds 10 --output runs/g1_walk_comparison.mp4
```

启动器默认使用 `PATH` 上的 `python`，其次为 `python3`。已有环境也可通过 `G1_PYTHON=/path/to/env/bin/python ./demo eval --output runs/evaluation.json` 指定。保留整棵目录结构，以便 Demo 找到所带的 G1 模型和素材。

[复跑训练、评测与回放命令](demos/g1_heuristic_walk/README.md) 包含 CEM 两轮搜索的设置、归档日志、历史代码快照和指标定义。

## 来源与许可

- `unitree_robots/g1/` 的模型、场景、网格和高度图来自 Unitree Robotics。原生仓库提交为 `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d`。[Unitree G1 素材](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1) · [原 BSD-3-Clause 许可](demos/g1_heuristic_walk/third_party/Unitree-BSD-3-Clause.txt)
- `baseline.py` 移植了 Lixin Xu（DavidLXu）公开控制器的直行部分。启发式学习思路参考了 Trinkle23897 的文章。[参考实现](https://github.com/DavidLXu/g1-heuristic-learning/tree/5f46cce8d5ef7f24faa5c3469204b6073acebc75) · [原 MIT 许可](demos/g1_heuristic_walk/third_party/DavidLXu-MIT.txt) · [参考文章](https://trinkle23897.github.io/beating-neural-nets/)

包内保留上述第三方许可声明。其他 Demo 代码和实验产物的再分发授权请向相应权利人确认。
