# 训练与换机

## 1　先在新项目里跑预检

```bash
python3 lab.py check
python3 lab.py plan
python3 lab.py plan --smoke
python3 -m unittest discover -s tests -v
```

前两条只依赖 Python 标准库。若有 PyTorch 和 TensorBoard，测试还会跑两种机型的合成输入更新与恢复。可选 `conda run -n mujoco_env python lab.py check --mujoco`，只做固定基座的模型导入和前向计算。

**训练计划和短跑计划各有一个编号。** 它由代码、方法、模型清单和实验参数生成，与绝对路径无关。Mac 和 Linux 对同一条命令应输出相同编号。编号不包含驱动、硬件和仿真器版本，实际运行另记环境。请勿把短跑编号用于正式训练。

## 2　从 Mac 到 Linux

在实验副本根目录运行 `python3 lab.py pack ../study.zip`，再把压缩包放到 Linux 新目录解压。包内有训练代码、当前参数、说明、交接卡、实验空表和 13 个模型文件，不含 .git、旧实验记录、其他自定义文件或权重。改算法时，Python 模块放在 methods/、training/ 或 source/ 内。另有数据集或外部依赖须单独核对。

使用 Git 同步也可以。Git 副本不含资产，首次在根目录执行以下任一条。已有 assets/urdfs 时命令拒绝覆盖。

```bash
python3 lab.py assets --download
python3 lab.py assets --source ../DDT_Lab_Template/assets/urdfs
```

## 3　Linux 验证训练链路

参考之前跑过 EGG 的环境，使用 Python 3.11、Isaac Sim 5.1、Isaac Lab 2.3.2、PyTorch 2.7 CUDA、Gymnasium、TensorBoard。优先复用 env_isaaclab。模板把自己的 source/ddt_lab 放在导入路径首位，不需要在共享环境执行 pip install -e。

```bash
conda activate env_isaaclab
nvidia-smi
python lab.py check --linux
python lab.py plan --smoke
python lab.py smoke
```

短跑固定 32 个环境、2 轮，每轮存档。最后重新加载检查点，并执行一步推理。结束后查看输出目录 state.json 是否 completed，检查动作、奖励、形状和异常信息。成功只表示链路能跑。启用正式预算前，确认没有重复运行的作业。

## 4　训练和评估

以下命令均从新项目根目录运行。正式训练默认从零开始。要强制跨机核对，先将 Mac 同一配置的 64 位计划编号赋给 PLAN。也可手动核对后运行 `python lab.py train`。

```bash
python lab.py plan
python lab.py train --expect "$PLAN"
```

每次在 runs/ 下新建目录。plan.json 记录方法、配置、代码指纹和 Git 状态，environment.json 记录软件与 GPU，env.yaml、agent.yaml 是传入的配置。TensorBoard 用 `tensorboard --logdir runs`。模型文件与同名 JSON 必须成对保留。

把下方 RUN 换成本次训练输出的目录。若改了训练轮数，选对应的实际文件名。

```bash
RUN="runs/本次训练目录"
python lab.py eval --checkpoint "$RUN/model_500.pt" --eval-seed 10201
python lab.py resume --checkpoint "$RUN/model_500.pt" --iterations 800
```

- eval 自动使用原任务、方法和资产。每次 64 个环境，前进 0.4 m/s，横向及偏航指令为 0。5 秒内没有重置、后 4 秒前向速度平均绝对误差不超过 0.08 m/s 才达标。第一次重置后不再计分。metrics.json 提供汇总，episodes.csv 提供逐环境数据。无重置不等于无跌倒，特别是 D1 的终止规则。评估关闭观测噪声、推力与部分随机化，仍有地形、初态和接触材质差异。此口径只测固定速度。
- resume 的 800 指累计目标，例子会再训练 300 轮。会恢复网络、优化器、归一化计数、学习率、约束系数和轮次。物理状态及随机数序列重新开始。输出另存新目录，不能当作连续训练。只读取自己生成且可信的检查点。外来权重需要专门的迁移流程。

## 5　试一个新方法

```bash
python3 lab.py plan --method baseline
python3 lab.py plan --method low_lr
```

low_lr 只把初始学习率从 0.001 调到 0.0003，自适应调节仍然开启。两套方法用相同机型、地形、预算和种子，分别做短跑、训练和定速评估。不要把示例当成已有结果。

复制 methods/baseline.py 为自己的方法文件，用 configure 改奖励或训练配置，用 runner_type 返回兼容的训练器。方法名写进 experiment.json 或每次传入 --method。新增优化器状态、观测或动作时，需同步扩展存档、形状检查与测试。不同方法的辅助代码放入 training/ 或 source/ 才会一并纳入指纹。

## 常见阻塞

- 报 DDT_MODEL_DIR 路径冲突时，先执行 `unset DDT_MODEL_DIR`。模型错版时不要覆盖旧项目的文件，在新目录从官方或正确模板恢复。
- isaaclab 找不到时，检查当前 Python 和原 IsaacLab editable 路径。过去曾因移动安装目录出错。
- 显存不足时，用较小的 --envs 重新做一组对照并重新生成计划。不要改旧实验元数据。
- 若仿真卡住，先查看 GPU、进程和日志。强制退出可能让 state.json 停在 started。不要自动结束其他作业。
