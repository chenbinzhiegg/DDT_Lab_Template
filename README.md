# DDT 机器人训练模板

用同一套流程训练 D1 四轮足或 D1H 双轮足。包含 NP3O、平地与崎岖地形的速度跟踪任务。模型文件固定在 [DDTRobot 官方提交 beb05df](https://github.com/DDTRobot/ddt_ros2_control/tree/beb05df2d585bb100b4aeaca85bcba077d3a3ba0/urdfs)。D1H 的控制参数从官方 Isaac Gym 配置移植，详见 [模型与旧实验差异](docs/models.md)。

## 第一次用，直接把这段发给 AI

> 请读 DDT_Lab_Template 的 AGENTS.md 和 STATUS.md，用 lab.py new 在同级新建 DDT_Study_01，选择 D1H 平地。我要验证的方法是「把这里换成你的想法」。保留原始基线，先给我看改哪个变量、如何判断有效，完成预检和 CPU 测试。暂不启动 GPU。

| 你想做的事 | 在哪里做 |
|---|---|
| 选机型、地形、训练轮数和随机种子 | 新项目的 [experiment.json](experiment.json) |
| 试论文里的方法 | 复制 [baseline.py](methods/baseline.py)，参考 [仅改初始学习率的例子](methods/low_lr.py) |
| 记一次实验 | 复制 [实验记录](experiments/TEMPLATE.md)，最新进度写进 [STATUS.md](STATUS.md) |
| 切换任务 | 先将旧任务追加到[历史任务](docs/task-history.md)，再更新 [STATUS.md](STATUS.md) |
| 从 Mac 换到 Linux，训练、评估或续训 | [操作手册](docs/run.md) |

## 手动用，先做这三步

在模板根目录打开终端。Mac 上只需要 Python 3.9 或更新版本和 Git。

```bash
python3 lab.py check
python3 lab.py new ../DDT_Study_01 --robot d1h --terrain flat
cd ../DDT_Study_01
python3 lab.py plan
```

用 D1 就把 `d1h` 改为 `d1`，用崎岖地形就把 `flat` 改为 `rough`。新目录会有自己的 Git 历史、代码和模型文件。不会复制旧权重、日志、原仓库 Git 地址或聊天记录。

**换机器前**，在副本中运行 `python3 lab.py pack ../DDT_Study_01.zip`。把这个包放到 Linux 新目录解压，核对计划编号。直接用 Git 克隆的副本需要先运行 `python3 lab.py assets --download`。模型文件已随本地模板和离线包提供，未纳入 Git。

**开始仿真前**，在 Linux 的 `env_isaaclab` 环境里先跑 `python lab.py check --linux`，再跑 `python lab.py smoke`。这一步只训练两轮，验证能否启动、更新和回读权重。训练需要 Linux、NVIDIA 显卡和 Isaac Lab。不要把仿真权重直接下发真机。

本项目是个人研究用的训练模板。一次成功的 CPU 测试无法证明 Isaac Lab 能正常启动或策略已学会行走。
