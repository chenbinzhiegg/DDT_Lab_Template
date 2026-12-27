# 模型来源与 Mac / Linux 差异

## 上一次为什么对不上

此前 SuperMimic 障碍实验的记录显示，旧 Mac 模型的 D1H 基座主体约为 8.446 kg，Linux EGG 模型为 9.158 kg。质量、质心、惯量和碰撞体有差异。历史记录中，把旧 Mac 动作直接换到 Linux EGG 模型时四项障碍都失败，找回与旧 Mac 一致的模型后四项重新通过。那次涉及不同 MuJoCo 版本。这里没有重跑那四项实验。

这次重新读取本机的模型和上游提交，确认有三套 D1H 文件。表中的质量指一个主体连杆。

| 来源 | 主体质量 | URDF SHA-256 开头 | 处理 |
|---|---:|---|---|
| 旧 Mac 副本 | 8.44614222 kg | ce7a68945136 | 不用于新训练 |
| EGG 资产，匹配原 Linux 清单 | 9.158 kg | 2f97379aa00c | 只供旧结果追溯 |
| [官方 ddt_ros2_control](https://github.com/DDTRobot/ddt_ros2_control/tree/beb05df2d585bb100b4aeaca85bcba077d3a3ba0/urdfs) | 9.158 kg | 1ff2cf79504d | 本模板唯一默认来源 |

对 D1 和 D1H 而言，EGG 与此官方版本的 URDF 差别集中在每个活动关节的 dynamics。腿的 damping / friction 从 0.2346 / 0.943 变成 0.05 / 0.15，轮子从 0.5 / 0 变成 0.005 / 0.02。11 个 STL 的 Git blob ID 全部相同。新旧模型肉眼相同也可能产生不同结果。仿真器还会按自己的导入规则及执行器参数处理这些字段。

另一处差异来自执行器。旧 Teacher 用过低增益 DCMotor，后来的 D1H 跳跃任务用了髋 600、大腿与小腿 400 的隐式 PD。历史报告记录过同一权重在两套增益下跟踪误差差异很大。训练参数和物理模型都要核对。

## 现在锁定了什么

| 项目 | D1 | D1H |
|---|---|---|
| 官方描述 | [D1 URDF](https://github.com/DDTRobot/ddt_ros2_control/blob/beb05df2d585bb100b4aeaca85bcba077d3a3ba0/urdfs/d1_description/urdf/robot.urdf) | [D1H URDF](https://github.com/DDTRobot/ddt_ros2_control/blob/beb05df2d585bb100b4aeaca85bcba077d3a3ba0/urdfs/d1h_description/urdf/robot.urdf) |
| URDF 连杆质量合计 | 50.26976 kg | 25.13488 kg |
| 动作 / 每帧观测 / 历史帧 | 16 / 57 / 10 | 8 / 33 / 10 |
| 顺序 | FL、FR、RL、RR | FL、FR |
| 物理步长 × 每动作步数 | 5 ms × 4 | 2.5 ms × 4 |
| 标称腿部 Kp / Kd | 60 / 1.5 | 40 / 1 |
| 标称轮速增益、动作倍率 | 0.5、5 | 0.5、10 |

每条腿依次为 hip、thigh、calf、foot。两份 URDF 共用 d1h_description/meshes。为避免失去 ROS 包路径或复用另一机型的 USD，启动时在当次 runs 目录生成仅展开网格路径的 URDF 副本，并单独转换 USD。模板的原始模型不变。各文件的完整 SHA-256 在 [official.lock.json](../configs/official.lock.json)。本机资产按固定官方提交的 Git 文件标识逐个复核。日常不跟随 main 自动变更。希望换版时先在独立副本比对动力学、关节、网格和上游配置，增补测试并重跑基线。

### D1

依据 [DDT_Lab 的机器人配置](https://github.com/DDTRobot/DDT_Lab/blob/701a49c6e78dfb93a8b30145f0e7723b22921c0b/source/ddt_lab/ddt_lab/assets/ddt_robot.py) 和 [任务配置](https://github.com/DDTRobot/DDT_Lab/blob/701a49c6e78dfb93a8b30145f0e7723b22921c0b/source/ddt_lab/ddt_lab/tasks/manager_based/locomotion/robots/d1/rough_env_cfg.py)。保留上游 RR 髋部 0.125、其余三个髋部 0.25 的不对称缩放。它与 ROS 部署参数存在差异，不推测设计意图。EGG 的三处事件选择器修正为合并固定关节后的 base_link，沿用这个兼容改动。

### D1H

核对的 [DDT_Lab 机型目录](https://github.com/DDTRobot/DDT_Lab/tree/701a49c6e78dfb93a8b30145f0e7723b22921c0b/source/ddt_lab/ddt_lab/tasks/manager_based/locomotion/robots) 仅列 D1 和 Tita。D1H 选用 EGG 的 Isaac Lab 环境和 NP3O，参考官方 Isaac Gym [平地](https://github.com/DDTRobot/ddt_rl_isaacgym/blob/f14aeb6310783272bf9790feee7c410da53561f6/configs/d1h/d1h_flat_config.py) 与 [崎岖](https://github.com/DDTRobot/ddt_rl_isaacgym/blob/f14aeb6310783272bf9790feee7c410da53561f6/configs/d1h/d1h_rough_config.py) 训练配置移植初始姿态、控制周期及标称增益。

- 腿部位置增量为髋 0.25、大腿 0.5、小腿 0.5 倍原始动作。轮子原式在不考虑滤波、随机化和限幅时是 `10 × 0.5 × a − 0.5 × ω`。换用速度驱动后为 `0.5 × (10 × a − ω)`。因此轮速目标倍率是 10。轮力矩上限取锁定 URDF 的 12 N·m。
- 本模板使用 Isaac Lab 隐式驱动。奖励、地形、随机化和观测历史沿用 EGG 的速度任务，未完整移植 Isaac Gym 的低通滤波、时延或求解器。官方 Isaac Gym 自身对子模块有单独的版本约束，本模板选用上表固定的官方 ROS 模型。两套程序不保证数值等价。
- 官方 [ROS 2 控制器](https://github.com/DDTRobot/ddt_ros2_control/blob/beb05df2d585bb100b4aeaca85bcba077d3a3ba0/controller/rl_controller/config/d1h/controllers.yaml) 的 rl_flat、joint_pd 与 [MJLab](https://github.com/DDTRobot/d1_mjlab/blob/1277e5ad30c41116dda53a70b5a93a24997d8c29/np3o/tasks/locomotion/config/d1h/d1h_rough_cfg.py) 各自配套不同的控制逻辑。训练口径优先参考 Isaac Gym。不能跨环境照抄增益或观测顺序。

质量数据来自 URDF 标称值，未实测具体机器的电池、负载、摩擦或电机。训练会按任务配置随机化质量、接触和增益。若将来做真机迁移，须另行核对硬件版本、控制接口和实测数据。

## 代码来源

本地 DDT_Lab_EGG 的 c7a3326 提供训练代码，NP3O 核心更新与上述官方 DDT_Lab 版本一致。保留原有版权头。DDT_Lab_Continual 的 dba2d23 提供按已完成轮次存档的修正思路，robot-handoff-lab 的 0aacfb7 提供实验卡与交接方式。这个模板只包括两机型的速度任务，不带以旧动力学调过的跳跃、实机控制或历史权重。官方资产包的许可声明尚不明确，本地使用与对外再发布要分开处理。
