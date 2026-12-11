# CS285：不看视频的完整实战学习指南

这是一份从准备环境到课程项目的单一执行手册。你已经学过《强化学习的数学原理》，因此只在诊断暴露问题时补基础，学习主线直接进入实现、对照实验和论文。公式、命令、调试规范与验收条件都放在对应阶段，不需要在多份指南之间跳转。2026-12-09 更新：从HW1起按编号执行；每步给出阅读、修改、验证与继续条件，环境统一复用cs231n。

**阅读顺序：** [开始与环境](#start) → [统一实验规范](#protocol) → [HW1](#hw1) → [HW2](#hw2) → [HW3](#hw3) → [PPO](#ppo) → [HW4](#hw4) → [HW5](#hw5) → [课程进阶](#advanced) → [最终项目](#project) → [结课验收](#assessment)。课件、题面和论文的本地入口只查 [资源索引](RESOURCES.md)，完成情况只记 [进度表](study/PROGRESS.md)。

## 怎样判断自己学会了

每单元按同一个顺序执行：先写问题和成功标准 → 查课件/论文 → 手写伪代码与梯度路径 → 最小例子核对 → 基线训练 → 单因素消融 → 保存数据与报告 → 次日闭卷解释。读懂一页不等于能实现，一次高回报不等于结果可靠。

目标是能独立实现关键更新、解释每个估计量与梯度、用公平实验判断成败、设计可复现项目。下面按证据验收；未达标就补对应环节，不用重新听整门视频。课程知识覆盖与开放研究能力都有明确练习，研究方向的所有变体不要求逐一复现。

建议每周 12–18 小时，原路线约 **18–24 周、220–380 小时主动学习**；本版新增逐函数排错与完整进阶实践，时间可能明显增加。五次作业是主要投入，进阶约 35–55 小时，最终项目约 35–50 小时。长训练等待和环境排错另外计；按验收推进，不按周数强行结束。

| 顺序 | 阅读范围 | 主要产出 |
|---|---|---|
| 0 | L3–4 按需 | 环境检查、张量诊断、表格实验 |
| 1 HW1 | L2 | BC/DAgger 两环境报告 |
| 2 HW2 | L5–6 | PG/baseline/GAE 与样本效率 |
| 3 HW3 | L7–8，L6 | DQN/Double DQN/SAC |
| 4 PPO | L9 | 两环境实现与稳定性诊断 |
| 5 HW4 | L10–12；分析题先查 L17 | dynamics/MPC/CEM/MBPO |
| 6 HW5 | L13–16 | RND/CQL/AWAC/IQL/在线微调 |
| 7 进阶 | L17–23、DT/TT 论文 | 理论/推断/IRL/序列/迁移小实验 |
| 8 项目 | 复用所学 | 提案、主结果、消融、复现与答辩 |

<a id="start"></a>

## 0. 开始与环境

### 版本规则：先记住这三点

1. **代码主线固定 Fall 2023**，只在 `assignments/hw1` 至 `hw5` 改自己的实现；`sources/github/homework_fall2023` 是原件。
2. HW1、HW2、HW4、HW5 的主要题面统一为各自 `assignments/hwN/handout.pdf`；其中 HW4 无明确年份页眉，但链接、代码结构、六项实验与 2023 代码相符。HW3 的网盘 PDF 页眉仍是 2022，优先读 2023 `template/hw3_text/`。所有适用题面已在资源索引明确。
3. 本地 L21 实际是 Transfer and Multi-Task Learning，网页写成序列模型。序列模型通过后面的 DT/TT 阅读与实验补全。

### 第一天：60–120 分钟

1. 看上面的版本规则，再打开 [资源索引](RESOURCES.md)，确认题面与代码的对应。
2. 从仓库根运行 `python scripts/bootcamp.py`，打开 `study/experiments/bootcamp.json`。
3. 阅读脚本的 `step`、`target` 和评估循环。手算最优起点价值 `0.95^3=0.857375`，解释训练回报、无折扣评估回报与 Q 值的区别。
4. 临时将探索率下限、训练回合数各改一次，分别用不同输出文件运行；观察训练数据覆盖与最终策略，不直接把更大训练次数称为算法改进。
5. 依照下面的步骤激活并检查现有 cs231n 环境。运行环境检查，保存结果；若检查失败先修环境。
6. 在 `study/notes/day01.md` 写下：何时终止、何时 bootstrap、日志怎样重跑，以及自己的三个不确定点。

### 基础诊断：无需长篇复习

闭卷完成以下问题，每题 0/1/2 分：不会/能说大意/能写例子验证。满分 16，低于 12 分则花 1–3 天补相应条目。

| 问题 | 验证方式 | 补读 |
|---|---|---|
| MDP 与部分可观测区别 | 举出“同一观测、不同潜在状态”例子 | Sutton 第 3 章；L4 |
| Bellman expectation 与 optimality | 在五状态链上写两种更新 | Sutton 第 3–4 章；L7 |
| MC、TD、GAE 的偏差与方差 | 区分估计偏差、采样噪声和近似误差 | Sutton 第 6、12、13 章 |
| on/off/offline 的区别 | 给三种数据流画箭头 | L15 |
| log-derivative trick | 推导期望的梯度并说明采样分布 | L5 |
| PyTorch autograd | 写 `zero_grad/backward/step`，解释 detach | L3 |
| 批次维度与广播 | 检查 `[B]` 和 `[B,1]` 的相减 | 本节之后的 shape 约定 |
| 实验的可复现性 | 重跑相同种子并保存依赖与配置 | 下节实验规范 |

### PyTorch 桥接练习：半天到一天

在自己的 `study/experiments/tensor_lab.py` 里完成，不改官方作业：

1. 拟合 `y=2x+1`，先手写梯度再用 autograd 比较；固定数据后 loss 能接近零。
2. 生成 32 个观测，分别构造 `Categorical(logits=[32,2])` 与多维 Normal；验证离散 `log_prob` 是 `[32]`，连续动作各维求和后也是 `[32]`。
3. 检查 loss.backward 后参数梯度有限；在 `no_grad()` 下采样评估不会累积训练梯度。
4. 人为制造 `[32]` 减 `[32,1]`，看输出变成 `[32,32]`；以后在 loss 入口加 shape 断言。
5. 复制一个网络为 target，更新 online 一次；确认 target 不变，显式同步后才变化。

**出关条件：** 环境可 reset/step；张量形状解释准确；知道梯度更新了谁；能从 JSON 复现实验。此阶段不要求实现深度 RL。

<a id="environment"></a>

### 直接复用 cs231n：本次唯一环境方案

**按你最新要求，不创建任何 venv 或新 conda 环境。** 此前试建的 `.venvs/` 已删除，下载缓存已清理。所有后续步骤使用现有 `/home/owl/miniconda3/envs/cs231n/bin/python`，不再给每个作业复制 PyTorch，也不执行官方旧 requirements 的整套降级。

2026-12-09 实测初始环境：Python 3.10.22、NumPy 2.2.5、PyTorch 2.14.1+cpu、matplotlib 3.10.9、SciPy 1.15.3、PyYAML 6.0.3、Pillow 12.3.0。PyTorch autograd 和原有 `pip check` 通过；这是 CPU 构建，`torch.cuda.is_available()` 为 False。Gym、MuJoCo、Box2D、tensorboardX 初始缺失，因此最初的环境不能直接启动作业。最终安装/交互实测结果记录在本节末的核验表和 `study/experiments/environment_check.json`，不把安装成功等同于完成算法。

#### 第 1 步：激活已有环境，确认解释器

```bash
cd /home/owl/cs285
source /home/owl/miniconda3/etc/profile.d/conda.sh
conda activate cs231n
python -c "import sys, torch, numpy; print(sys.executable); print(torch.__version__, numpy.__version__)"
python -m pip check
```

解释器必须是 `.../envs/cs231n/bin/python`。这套实战环境保留 NumPy 2 和现有 torch，属于经过兼容检查的自学方案，与 2023 官方依赖锁定值有区别。报告保存实际版本，不宣称严格复现旧软件栈。

#### 第 2 步：只补原来缺的运行组件

下列是可重放的安装命令；本次已安装的包会显示 satisfied，不会复制环境。`--no-cache-dir` 避免另存下载缓存。不执行作业内 `pip install -r requirements.txt`，否则会把已有 torch/NumPy/绘图库降级。MuJoCo 2.2.0 当前包源不可用，本次选择相近的 2.2.2 并实测 v4 环境；记录这项版本差异。

```bash
python -m pip install --no-cache-dir gym==0.25.2 tensorboardX==2.6.4 mujoco==2.2.2 pygame==2.6.1
```

这些包支持非视频作业路径（CV导入已经按需延迟）：Gym 提供环境；MuJoCo 支持连续控制；pygame 是部分 classic-control/Box2D 模块的导入依赖；tensorboardX 写事件日志。它不包含 TensorBoard 网页服务，先按后面的事件读取方法画图，想使用网页时再按需补 `tensorboard`。不预装 CUDA、TensorFlow、moviepy、Xvfb、另一套 Jupyter 或 Atari ROM。

HW2/HW3 的 LunarLander 还需 Box2D。本次已安装兼容 wheel `Box2D==2.3.10`（并非官方旧 `box2d-py==2.3.8`），无需再装 SWIG 或编译器；复现安装命令为 `python -m pip install --no-cache-dir Box2D==2.3.10`，再运行 `python scripts/env_doctor.py --box2d`。渲染/视频使用独立可选步骤；先用 `--video_log_freq -1` 或 `--num_render_trajectories 0`。CPU 可以完成小环境，Atari/Humanoid 的训练成本需先测量。

#### 第 3 步：统一用启动器选择作业，避免同名 cs285 冲突

五次作业都叫 `cs285`，但不必安装五套 editable 包。根目录的 [run_homework.py](scripts/run_homework.py) 在**一个新进程**中只加入选中作业路径、切换到该作业目录，再执行原 runner。退出后环境和其它作业的导入路径不受影响。

它还只在当前进程补 `np.bool8 = np.bool_`，让 Gym 0.25 的 checker 在 NumPy 2 下工作；没有关闭 checker，也没有把 `terminated/truncated` 混为一谈。原版 Gym 会显示“不支持 NumPy 2/建议迁移”提示；本方案只验证了本仓库实际用到的路径，不将它推广为 Gym 全功能兼容声明。

| 当前任务 | 在仓库根运行的前缀 |
|---|---|
| HW1 | `python scripts/run_homework.py hw1 --` |
| HW2 | `python scripts/run_homework.py hw2 --` |
| HW3 DQN / SAC | `python scripts/run_homework.py dqn --` / `sac --` |
| HW4 | `python scripts/run_homework.py hw4 --` |
| HW5 采集 / 离线 / 微调 | `python scripts/run_homework.py explore --` / `offline --` / `finetune --` |

例如，检查 HW3 参数：

```bash
cd /home/owl/cs285
python scripts/run_homework.py dqn -- --help
```

后面新增的实操步骤都用这个启动器；原有“正式实验命令”区保留原 argparse 以便对照题面，已统一转换成同样的启动方式。启动器切入作业目录后，`-cfg experiments/...`、`cs285/expert_data/...` 仍按作业根解析，不加第二个 `assignments/hwN`。

#### 第 4 步：逐阶段验证、保存版本

```bash
cd /home/owl/cs285
python scripts/env_doctor.py --all --output study/experiments/environment_check.json
python -m pip check
python -m pip freeze > study/experiments/cs231n_environment.txt
```

每次运行前先 `conda activate cs231n`。你已经写的 `study/experiments/tensor_lab.py` 保留，运行并检查它与自己的预期是否一致；本次不改动你的练习和进度勾选。

**已实测（2026-12-09，同一个 `cs231n` 环境）：** `pip check` 通过；Python 3.10.22、NumPy 2.2.5、PyTorch 2.14.1+cpu、Gym 0.25.2、MuJoCo 2.2.2、Box2D 2.3.10、tensorboardX 2.6.4。CartPole、Pendulum 和 6 个 MuJoCo v4 环境均完成 5 步 reset/step；LunarLander-v2 和三个 Pointmass 难度也完成 5 步；HW1 专家策略/示范加载、HW3 分布/critic 梯度、HW4 自定义环境、HW5 注册分别通过。CPU 无 CUDA；这些是导入/环境 smoke checks，不是作业 TODO 或训练收敛结果。逐项记录汇总在 [environment_check.json](study/experiments/environment_check.json)。Gym 会提示其不支持 NumPy 2，本仓库启动器只提供实际路径所需的 `np.bool8` 兼容别名。

| 本次核验范围 | 实际结果 | 尚未覆盖 |
|---|---|---|
| 现有核心包 | Python/NumPy/torch/torchvision/matplotlib/SciPy/Pillow/pip/setuptools原版本保留，pip check通过 | 其它课程的全部训练没有重跑 |
| 环境step | CartPole、Pendulum、6个MuJoCo v4、LunarLander、3个HW4环境、3个Pointmass均通过5步检查 | 长episode、训练收敛、图像质量 |
| HW1/HW3提供代码 | 专家与示范批量动作、tanh分布/log_prob/critic动作梯度通过 | 尚未填写的策略/learner TODO |
| 作业启动参数 | HW1/HW2/DQN/SAC/explore/offline/finetune七个runner帮助能加载 | HW4 runner要求先迁入自己的HW3 SAC，当前占位文件主动报错 |
| YAML与日志 | HW3/HW5共32份现有YAML构造通过；事件写入/CSV导出与截断事件报错检查通过 | 新配置的训练结果 |
| 可选依赖 | Box2D使用2.3.10 wheel，不需要SWIG；OpenCV按需延迟导入后卸载 | Atari/ALE/ROM、视频/渲染/CUDA未验证 |

**空间优化：** 原始PyTorch、NumPy、绘图库均复用，不复制环境。为避免安装约135 MiB的OpenCV，本次把五份 `utils.py` 的 `import cv2` 移入 `if render`，默认非视频采样不需要OpenCV；试装的headless OpenCV已卸载。最终新增运行包约74 MiB（不含共享库原件），试建环境约38 MiB和pip缓存约248 MB已清理。视频路径尚未验证；如果后续确需视频，再按需安装兼容NumPy2的OpenCV与其它视频依赖，不把它们当成训练前置。

### 常见环境问题

| 症状 | 检查与处理 |
|---|---|
| torch/matplotlib 没有匹配 wheel | 确认是现有 cs231n 的 Python 3.10，不是系统 3.14 |
| NumPy 2、`np.bool8`、旧二进制 ABI 报错 | 从统一启动器启动；若仍有 ABI 错误，记录具体库并换其 NumPy 2 兼容构建，不直接降级共享环境 |
| tensorboard/protobuf 报错 | 本方案使用新版 tensorboardX；检查实际版本和 `pip check`，不要安装旧 TensorBoard 2.10 的依赖组合 |
| Gym reset 返回 tuple、step 返回五项 | 检查 Gym 版本和 `new_step_api`；按作业旧接口运行，迁移时需集中适配 |
| 无显示器、GLFW 错误 | 先关闭视频；有可用 EGL 驱动时 `export MUJOCO_GL=egl`，否则尝试 OSMesa 并检查系统库 |
| Box2D 安装失败 | 检查编译器与 `swig`，原 requirements 的顺序未必保证构建时已安装 SWIG，可先安装其固定版本再重试 |
| Atari 找不到 ROM | 单独完成 ROM 获取与安装；在有权使用 ROM 的情况下使用相应工具，记录 ROM/环境版本；这不是网盘专家数据缺失 |
| 第五次作业保存热图失败 | 在 HW5 工作目录建立 `exploration_visualization/`；指南命令已包含此步骤 |
| 旧 notebook 下载 mujoco200 / homework_fall2020 | 不执行该过期单元；以本地 `.py` 和 2023 依赖为主 |
| 安装始终失败 | 保存完整命令、Python/pip 版本和最先出现的错误；先诊断环境，再调算法 |

当前作业不需要旧商业版 MuJoCo 许可证和 `mujoco-py`；官方原依赖为 `mujoco==2.2.0`，本次共享环境实测使用2.2.2。不要因为陈旧 notebook 让自己多走一套安装流程。

<a id="protocol"></a>

## 统一实验规范：所有阶段只用这一套

### 一个实验必须能被精确重跑

使用 `study/experiments/registry.csv` 登记每一组实验，命名包含作业、环境、算法、关键配置、训练种子。保留完整命令、YAML 的副本、`pip freeze`、代码版本或 diff、数据 SHA-256 与输出目录。不把“默认设置”作为唯一说明，因为默认值会变化。

每份报告从 `study/templates/report.md` 复制。先写假设和指标，再跑实验；把失败配置也保留在索引里。

### 预算口径

至少区分：真实环境步数、模型生成步数、梯度更新步数、训练墙钟时间、评估交互成本。PG 的 iteration、offline 的 update 和 model-based 的 rollout 不能直接互比。

主图通常 x=真实训练环境步数，y=独立评估回报。纯离线算法 x=优化步数，并注明固定数据量；offline-to-online 必须标出在线起点及新增交互。长时域环境每个 timestep 不等于每个 episode。

### 种子与评估

调试用一个种子；主结论至少三种子，HW2 调参比较按模板五种子。训练种子控制 NumPy、torch、环境与 action_space；原 starter 的 seed 设置可能不覆盖所有位置，检查并记录自己的补充。

每个 checkpoint 用 5–10 个以上独立评估回合；固定评估协议，包括 stochastic/deterministic、episode horizon、reward preprocessing、环境版本。离线评估数据不可回流到训练。

两类误差分别展示：同一个训练种子的评估回合 std；不同独立训练种子的均值/std。可以画种子均值曲线及种子间标准差带，图注明确带的含义。若报 95% 区间，写清算法与样本单位，三种子时不要制造很高统计置信度的印象。

随机种子、checkpoint、平滑窗口应预先固定。不能用测试结果挑最优超参数再在同一个测试集宣布性能优势。小实验采用独立验证种子调参、最终保留种子评估；预算不足时如实注明。

### 作图要求

图中包含环境名/版本、算法、真实单位、种子数、误差带定义。保留原始数据；平滑只用于显示，所有算法用相同窗口，同时可以附原始曲线。不同横坐标采样频率可在共同区间插值，禁止对某个算法缺失区间外推来延长曲线。

不要把各 seed 的不同最佳 checkpoint 均值当成最终性能。可以分别报告固定预算终点、最后若干评估点的平均、曲线面积，各指标定义要一致。论文复现要优先沿用其协议，再解释自己的替代环境与预算。

### 调试顺序

1. **环境层：** reset/step 返回项数、reward 范围、动作合法性、终止/截断、episode length。
2. **数据层：** buffer 计数、采样索引、真实 next_obs、数据集是否覆盖/串 seed。
3. **张量层：** shape、dtype、device、有限值、概率/log_prob。
4. **目标层：** 用手算样本检查 Bellman target、reward-to-go、GAE；target 无梯度。
5. **梯度层：** loss 符号、zero_grad、哪些参数更新、actor 是否能通过 Q 对动作反传。
6. **最小训练：** 固定批次可过拟合、小环境可学、已知尺度 Q 大致合理。
7. **算法层：** entropy、KL、TD loss、Q、return、覆盖一起看。
8. **统计层：** 单个种子的提高能否在其它种子、同预算下复现。

未完成前六步，不进行大规模超参数搜索。学习率“碰巧救好一次训练”不等于实现已正确。

### 常见症状与证据

| 症状 | 优先排查 |
|---|---|
| loss 下降，return 不变 | 状态分布偏移；评估是否使用当前策略；梯度是否只拟合错目标 |
| DQN Q 值爆炸 | terminal mask；target 梯度；奖励尺度；学习率；同步周期 |
| SAC entropy 极大/极小 | 温度符号；log_std；tanh Jacobian；重复/遗漏 action 维求和 |
| PPO ratio 一直是 1 | old log_prob 是否被当前策略重新计算 |
| MPC one-step 好，rollout 很差 | 反归一化；多步误差累积；训练数据分布；horizon |
| RND 覆盖没有扩大 | target 是否冻结；bonus 尺度；exploration critic 与真实 reward 是否混用 |
| offline 训练好但评估差 | 数据覆盖；OOD Q 过高；数据与环境版本错配；评估泄漏 |
| 不同作业出现奇怪 import | 是否从统一启动器选中了正确 `assignments/hwN`，是否误装了其它 cs285 editable 包 |

### 自学报告最低结构

一页问题与方法，关键公式/伪代码，实验协议，主图/表，至少一项消融，失败分析，结论适用范围，复现命令。官方题面需要的全部图和问题另逐项勾选。作业不需要写成大论文，但不能只贴截图。

阅读论文每篇记录六件事：问题；假设；更新目标；数据分布；核心证据；你能做的最小复现。先写自己的理解，再查参考代码。参考实现用于验证设计，不能让“看懂别人的答案”替代自己的实现练习。

每周用 20 分钟复盘：哪项假设被证伪？哪个 bug 有最小复现？还有哪些混杂变量？下一周只做哪三项实验？每两周闭卷写一个算法。

### 统一 shape 与更新循环

记号：批量大小 B、观测维度 O、连续动作维度 A、critic 数 K；γ 是折扣；公式中的 `terminal` 表示 MDP 真终止，实际 starter 的同名变量必须另查语义。以下公式与参考实现相互对应；代码需由你在作业副本中自行实现。

| 对象 | 推荐 shape | 典型错误 |
|---|---|---|
| observations / next_observations | `[B,O]` | 把时间维和批次维弄反 |
| 离散动作 | `[B]`，整型 | gather 时忘记临时扩成 `[B,1]` |
| 连续动作 | `[B,A]` | A=1 时 squeeze 掉了 batch |
| reward / terminal / return / advantage | `[B]` | `[B,1]` 广播成 `[B,B]` |
| categorical logits | `[B,num_actions]` | 对 logits 先错做归一化再交给 logits 参数 |
| Gaussian log_prob | 每维 `[B,A]`；合并后 `[B]` | 忘记求 action 维的和 |
| 多 critic 输出 | `[K,B]` | 对 batch 取 min，误当作双 Q 的 min |
| MPC 候选动作 | `[N,H,A]` | 交换 horizon 与候选维 |

最小循环：环境交互 → 数据缓存/rollout → 算目标 → 算 loss → zero_grad → backward → step → target 同步 → 独立评估。任何一次更新都问：样本来自什么分布？目标是否固定？优化器实际持有哪些参数？

### 统一终止语义

旧 Gym 通常返回 `obs,reward,done,info`，时间上限可由 `info['TimeLimit.truncated']` 辅助区分；现代接口分成 `terminated/truncated`。需要分开“是否 reset”和“是否 bootstrap”：真终止不 bootstrap，时间截断通常保留末状态 value，同时阻止 GAE 跨 reset 传播。必须保存真实末 `next_obs`，不能拿 reset 后的新起点替代。有限时域本身属于任务终止时，按该任务定义处理；不能把所有 horizon 一概看成外部截断。

HW2 starter 使用更粗的轨迹结束标记，本指南在 HW2 节解释兼容做法与改进所需接口。评估时是否使用均值动作也须固定，改协议后保留原协议对照；多个评估回合不能替代多个训练种子。

### 查看日志与维护资源

正式 runner 通常把日志放在当前作业的 `data/`，按实际 logger 确认。看 HW3 日志：

```bash
cd /home/owl/cs285/assignments/hw3
tensorboard --logdir data --host 127.0.0.1
```

资源复核用 `python scripts/verify_resources.py`；文档复核用 `python scripts/check_docs.py`。`prepare_homework.py` 只创建不存在的副本，不覆盖学习成果。恢复网络资源可用 `fetch_resources.py --only <id片段>`；人工导入的网盘题面需要保留原件。不要删除自己的作业副本来“更新”。

### 如何使用本版参考实现

2026-12-11新增：每个需编程的执行单元后面都有可展开的“参考实现与解释”。**先自己写几行，再展开对照，读懂后关闭代码重新实现，最后跑检查**。所有参考都在本文；本次不替你填写 `assignments/`、不改你已经写的练习和进度。现有环境仍为cs231n，不创建环境、不下载新依赖。

参考块先标明**文件、类/函数、原占位代码、替换范围**。标“完整方法”时用它替换整个同名方法（包括原来的raise/return），代码块为了阅读从def顶格展示，放回类内时整体缩进4空格，不能留两个同名方法；标“局部片段”时按注释放到各自原TODO处，不是把整块顺序粘进一个位置。已有import由原文件提供，额外需要的import会明确列出。新增自学脚本是待你创建的文件，所以用普通路径描述，不假装链接已存在。

代码中除明确标出的选做未实现分支/视频分支以外，参考算法主体不以 `...` 省略。确定性BC、SAC actor的mean-Q、RND bonus形式、AWAC权重裁剪等约定已逐条解释；这些是可学习、可核对的实现选择，不是唯一正确写法，也不是跑出题面分数的保证。正式实验仍按原矩阵完成；短数值检查不能替代多种子曲线。

你当前到 **[HW1-03](#hw1-03)**：先只做该处三个策略方法和固定批检查；MSE下降、单/批shape正确后再看HW1-04采样，不用一次读完后面答案。检查失败先核对参考给出的输入/输出/梯度，而不是继续往下复制。

**本版代码核验（2026-12-11）：** 58组参考代码均已做Python语法检查。主要完整方法从本文原样提取到临时作业副本，实际检查了HW1固定批过拟合/轨迹边界、HW2回报与GAE及离散/连续更新、DQN目标与同步、SAC两种梯度及多critic、MPC/CEM/模型rollout、五种HW5 learner与离线转在线计数。PPO的离散/连续单轮更新、LQR/IRL/soft Bellman、VAE、DT mask/三种序列基线、监督元学习和PER/TD3等小核也做了对应检查。局部runner片段仍需你按标注位置接入并执行各阶段的短流程；这些检查不代表正式作业长训练达到题面分数。你的`assignments/`和`study/`文件未被改动，也没有新建环境。

### 怎样把本文当成 notebook 使用

每个“HWn-xx”是一个执行单元：先读指定材料/函数，在笔记写输入输出，再只改那一处，做数值/shape/梯度小检查，通过才进入下一步。不要从章末的完整训练命令直接起跑；当前 starter 大量 TODO 本来就会报错。

- 已存在文件用真实本地链接或 `assignments/hwN/cs285/...` 路径指定；`study/experiments/hwN_checks.py`、各进阶实验文件是**你按步骤创建的学习产物**，目前不声称已提供。
- 在检查文件中写普通 `assert` 或 `np.testing.assert_allclose` 即可，不需要安装测试框架。先确保“输出数值对”，再检查“一次更新改变谁”，最后才验证“多轮训练回报”。
- 你自己的单文件检查可用下面的开头选择作业，随后继续写相应断言；把1改为2/3/4/5，每个作业单独启动新Python进程。它不安装任何包、不创建环境。

```python
# 放在 study/experiments/hw1_checks.py 的开头，后续按该阶段参考检查逐项实现。
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_homework import activate_homework
activate_homework(1)
from cs285.infrastructure import pytorch_util as ptu
ptu.init_gpu(use_gpu=False)
# 现在可导入本次作业的 cs285 模块；报告输出请使用 ROOT / 'study/...'。
```

创建好文件后，在激活cs231n的根目录运行 `python study/experiments/hw1_checks.py`。只想交互检查时，运行 `python -i -c "import sys; sys.path.insert(0,'scripts'); from run_homework import activate_homework; activate_homework(1)"`，然后逐行导入/检查；退出后再做下一作业，避免同一解释器的模块缓存混用。

**建议每次结束留四行记录：** 完成编号；代码diff；小检查实际输出；下次从哪一步继续。执行计划与实际通过记录分开，进度表只在有证据后勾选。

### 怎样导出日志、画图和定位失败

当前只装tensorboardX即可写日志，不必为了看图另装网页服务。[export_scalars.py](scripts/export_scalars.py) 能把事件标量导出CSV（读取writer的simple_value事件；不处理图像/视频/tensor摘要，也不充当CRC完整性验证工具）：

```bash
cd /home/owl/cs285
python scripts/export_scalars.py --logdir assignments/hw1/data --output study/experiments/hw1_scalars.csv
```

先停止或flush训练writer，确保事件完整；日志不存在时会明确报错。把hw1改成对应作业；CSV包含run、event_file、tag、step、wall_time、value。不要把不同run的同名tag混成一条训练曲线。

1. HW1/HW2的event step是iteration，真实环境步在`Train_EnvstepsSoFar` tag；按同run、同iteration对齐它与`Eval_AverageReturn`再画图。
2. HW3/HW5的`eval_return` step通常已是runner的交互/更新计数；offline只有梯度步，finetune还需要你记录独立online_envsteps。HW4用`total_envsteps`映射iteration。
3. 先画每个seed原始曲线，再画均值/标准差带；评估episode std与训练seed std不要混用。平滑图与原始数据同时保留，不能用强平滑隐藏崩溃。
4. 没有曲线时先看退出码/traceback/事件文件大小；有NaN先查第一处非finite量；只有低回报时再按该阶段排错顺序检查。提交报告保留失败命令、原因和修复证据。

想用网页时再按需安装TensorBoard，并从相应作业data目录启动；视频另需moviepy/ffmpeg/渲染链。当前Pillow12已移除旧moviepy某些resize接口，安装旧moviepy不保证视频能跑，所以正式学习先保持视频关闭，绘图与数值验收独立完成。

<a id="hw1"></a>

## HW1：BC 与 DAgger

**先读：** L2；DAgger 第 2–3 节。题面：[assignments/hw1/handout.pdf](assignments/hw1/handout.pdf)。

**本阶段要回答：** 监督误差很小为什么闭环仍失败？数据来自谁的状态分布？DAgger 改变的是哪些样本？

### HW1 逐步操作：从读取一条示范到完整 DAgger

以下按顺序推进，每次只解决一个检查点。步骤里的 `cs285/...` 都相对 `assignments/hw1/`；命令始终在仓库根执行。建议把每步的输出和解释追加到 `study/notes/hw1.md`，最终整理为 `study/reports/hw1.md`。

<a id="hw1-01"></a>

#### HW1-01：先确认任务和已有数据，暂时不训练

1. 打开 [题面](assignments/hw1/handout.pdf)，顺读第 1–4 节；在笔记中列出理论、BC 两环境、超参数消融、DAgger 曲线四类交付物。
2. 打开 [L2](sources/slides/lec-2.pdf)，按关键词找 supervised learning of behaviors、distribution shift、DAgger。先回答：“示范状态由谁产生？部署状态由谁产生？哪些数据会随轮次增长？”
3. 读 [DAgger](sources/papers/DAgger.pdf) 第 2–3 节，画出训练流程，不用先读完全部证明。将论文中专家查询与本作业 `LoadedGaussianPolicy.get_action` 对应。
4. 打开 `cs285/expert_data/` 和 `cs285/policies/experts/`，先配对 Ant 的轨迹与策略。不要把策略权重 pkl 当作轨迹 pkl。
5. 在 Python 中用 `pickle.load` 读取**仓库已提供的**专家轨迹，查看 `type(paths)`、轨迹数、每条字典的 keys；对第一条输出每个数组 shape/dtype，再统计总 transition 数、每条回报与长度。不要改原数据。
6. 记录实际 observation/action 维度。加载专家后，输出其单状态与批量状态的动作 shape，验证维度匹配。专家内部有观测裁剪/补齐逻辑，不能据此忽略自己策略的输入维度。

**继续条件：** 你能解释 `observation/action/reward/next_observation/terminal/image_obs` 六项分别保存什么，能区分一条轨迹长度 T 与一个训练 batch 大小 B。启动检查先运行 `python scripts/run_homework.py hw1 -- --help`；出现缺依赖先处理环境，暂不调学习率。


<details>
<summary>参考实现 hw1_data：只读检查：把 pkl 里的内容打印出来</summary>

**改哪里：** `study/experiments/hw1_checks.py`（你新建）。在前面“选择作业1、初始化ptu”的检查脚本开头之后添加。

<!-- reference:hw1_data -->
```python
import pickle
import numpy as np
from cs285.policies.loaded_gaussian_policy import LoadedGaussianPolicy
with open('cs285/expert_data/expert_data_Ant-v4.pkl', 'rb') as f:
    paths = pickle.load(f)
print('轨迹数:', len(paths))
for key, value in paths[0].items():
    print(key, np.asarray(value).shape, np.asarray(value).dtype)
expert = LoadedGaussianPolicy('cs285/policies/experts/Ant.pkl')
obs = paths[0]['observation'][:4]
labels = expert.get_action(obs)
assert labels.shape == paths[0]['action'][:4].shape
print('批量专家动作:', labels.shape)
print('总步数:', sum(len(p['reward']) for p in paths))
```

**为什么这样写：** pickle里是轨迹列表，列表中的每个字典是一条episode；切[:4]是在时间/样本维取四个状态，不是取四个观测特征。专家输出动作只是标签，还没有调用环境step。

**怎样验证：** 运行检查脚本，逐个解释输出shape；确认labels为[4,8]。

</details>

<a id="hw1-02"></a>

#### HW1-02：沿一条数据流读代码

按下面顺序读，每个函数先在纸上写“输入 → 输出 → 调用方”，尚未实现的地方留框：

| 顺序 | 文件 / 函数 | 读完要写出的结论 |
|---|---|---|
| 1 | `scripts/run_hw1.py::main` | exp_name、logdir、BC 与 DAgger 的 n_iter 约束 |
| 2 | 同文件 `run_training_loop` | 第 0 轮读专家数据；后续轮采 learner 数据；每轮怎么加 buffer、怎么训练、怎么评估 |
| 3 | `infrastructure/utils.py::sample_trajectory` | 单状态到单动作的维度变化、一次 step 的记录次序、何时结束 |
| 4 | `infrastructure/replay_buffer.py::add_rollouts` | paths 怎样变成 obs/acs 数组；max_size 如何截取 |
| 5 | `policies/MLP_policy.py::MLPPolicySL` | mean_net、logstd、optimizer、forward/update 与 get_action 的关系 |
| 6 | `policies/loaded_gaussian_policy.py::get_action` | 专家能接受 `[O]` 或 `[B,O]`，统一输出 `[B,A]` |
| 7 | `infrastructure/logger.py`、`utils.compute_metrics` | Training Loss 与 Eval_AverageReturn 不是同一个目标；日志写到哪里 |

**本版本额外缺口：** `MLPPolicySL` 没有自己的 `get_action`，父类只会抛 `NotImplementedError`。所以只补 forward/update 仍无法评估。你需要在该策略类中增加 get_action，并明确其输出保留 batch 维：单个状态输入 `[O]`，输出 `[1,A]`；批量输入 `[B,O]`，输出 `[B,A]`。不要修改抽象 `BasePolicy` 为所有策略提供错误的默认行为，也不要去实现专家的 update。

<a id="hw1-03"></a>

#### HW1-03：先实现策略接口，再做张量验证

1. 在 `MLPPolicySL.forward` 选择一种与采样一致的返回契约。推荐先返回动作均值张量并用 MSE 完成确定性 BC；若返回 Distribution，则 update 和 get_action 都显式使用它。笔记写明你的选择，不要一处当 tensor、另一处当 Distribution。
2. 增加 `get_action`：把 NumPy 观测转换到 ptu.device；单状态加 batch 维；前向推理；转回 NumPy。采样/评估不需要梯度，训练 forward 必须保留梯度。
3. 在 `update` 中按相同 dtype/device 转换 obs/actions，先断言两个动作张量 shape 完全相等，再计算一个标量监督 loss，执行 optimizer 的清梯度、反传和更新，保留 `'Training Loss'` 键。
4. 如果采用确定性均值 MSE，logstd 不参与 loss 是你的模型约定，不强迫给它制造梯度；若采用概率 NLL，就说明 logstd 的学习与闭环动作选择。两者的结果不要不加说明混报。
5. 初始化 ptu 为 CPU，构造小网络 O=3、A=2、B=4；检查 forward 与 get_action 单/批量 shape；再用 B=1 重试，防止 squeeze 丢失维度。
6. 固定 32 个随机观测及线性标签，连续更新 200–500 次。记录起点/终点 loss 和参数最大变化；要求最终 loss 明显低于起点、所有梯度和输出有限。再用一个真实专家小批次重复。不要求拟合随机噪声的验证集。
7. 验证 `get_action` 不留下计算图；相同输入在确定性策略下输出相同值。若使用随机策略，记录该行为与种子。

把这些检查保存成你自己的 `study/experiments/hw1_checks.py`。**它是你按步骤创建的练习文件，下方给出可对照的检查代码。** 失败时先查输入转换、broadcast、loss 符号、optimizer 参数；不要立刻上完整 Ant 训练。


<details>
<summary>参考实现 hw1_policy：完整方法：先选确定性均值 BC，避免同时调两种接口</summary>

**改哪里：** [assignments/hw1/cs285/policies/MLP_policy.py](assignments/hw1/cs285/policies/MLP_policy.py)。MLPPolicySL.forward 的 raise NotImplementedError；同类新增 get_action；完整替换 update（含 loss=TODO）。

<!-- reference:hw1_policy -->
```python
def forward(self, observation):
    return self.mean_net(observation)          # [B,O] -> [B,A]

@torch.no_grad()
def get_action(self, obs):
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim == 1:
        obs = obs[None, :]                    # [O] -> [1,O]
    assert obs.ndim == 2 and obs.shape[1] == self.ob_dim
    action = self(ptu.from_numpy(obs))        # self(...) 调用 forward
    return ptu.to_numpy(action)              # [B,A]，保留 batch 维

def update(self, observations, actions):
    observations = ptu.from_numpy(np.asarray(observations, dtype=np.float32))
    actions = ptu.from_numpy(np.asarray(actions, dtype=np.float32))
    prediction = self(observations)          # 保留梯度图
    assert prediction.shape == actions.shape
    loss = F.mse_loss(prediction, actions)   # 各动作维和样本共同求均值
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()
    return {'Training Loss': ptu.to_numpy(loss)}
```

**为什么这样写：** 把三个方法放进现有MLPPolicySL类，缩进4个空格；不要新建第二个同名类。forward只描述“用当前参数算什么”，update才描述“怎么改参数”。self.mean_net由__init__构造，它不是要自己再写的一层网络；self(observations)由nn.Module转发到forward。get_action是环境边界，输入NumPy、输出NumPy且不需要导数；update是训练边界，loss必须连着mean_net。zero_grad清除上次累积梯度，backward计算导数，step使用optimizer已有的学习率改权重。这版不用随机采样，因此logstd.grad为None是合理的，保留原参数以兼容构造函数。

**如果这几行还读不顺，按这个顺序理解：**

1. `self`就是“当前这个策略对象”，`self.mean_net`是构造函数已经创建好的网络；你只需要把输入交给它，不再创建新网络。每次forward重建网络会把学习到的参数丢掉。
2. `observation`在forward中已经是torch张量；`obs`在get_action外部是NumPy数组。两个接口处理不同边界，所以转换放在get_action/update，而不是在forward里一律转NumPy。
3. `obs[None, :]`只是加一维：长度O的一维状态变成1行O列；它不是多采了一条状态。HW1的采样器随后用`ac[0]`取回单条动作，所以此处不能再squeeze掉那一维。
4. `self(observations)`相当于通过PyTorch的模块入口调用`self.forward(observations)`，保留框架的hooks等机制；它不会自动训练。
5. `prediction-actions`表示每个动作分量的误差，MSE平方后平均为单个loss；两张量必须同形，否则PyTorch可能悄悄广播出错误的大矩阵。
6. optimizer在构造函数里已经记住了哪些参数可更新。`zero_grad`清旧导数，`backward`算新导数，`step`改参数；三者不是同一件事，只有forward不会学会模仿。
7. `@torch.no_grad()`只修饰get_action，避免与环境交互时积累计算图；update不能加它。`ptu.to_numpy(loss)`是在反传/更新完成后取日志值，不会阻止刚才已经发生的训练。
8. `model.eval()`主要切换Dropout/BatchNorm的行为，本身不会关闭梯度；这份小网络没有这两种层，所以不要用eval代替no_grad，也不要为了“训练”把forward叫多遍。

**怎样验证：** 完成后马上运行下一条固定批检查，暂不启动Ant；能口述每行shape和梯度再继续。

</details>


<details>
<summary>参考实现 hw1_check：可运行检查：一次只验证策略这三个方法</summary>

**改哪里：** `study/experiments/hw1_checks.py`（你新建）。初始化作业1/ptu之后添加；这是独立检查，不改训练脚本。

<!-- reference:hw1_check -->
```python
import numpy as np
import torch
from cs285.policies.MLP_policy import MLPPolicySL
np.random.seed(0)
torch.manual_seed(0)
policy = MLPPolicySL(ac_dim=2, ob_dim=3, n_layers=1, size=32,
                     learning_rate=1e-2)
x = np.random.uniform(-1, 1, (32, 3)).astype(np.float32)
y = np.stack([x[:, 0] + .3*x[:, 1], -x[:, 2]], axis=1)
assert policy.get_action(x[0]).shape == (1, 2)
assert policy.get_action(x).shape == (32, 2)
with torch.no_grad():
    before = ((policy(ptu.from_numpy(x)) - ptu.from_numpy(y))**2).mean().item()
for _ in range(300):
    info = policy.update(x, y)
with torch.no_grad():
    after = ((policy(ptu.from_numpy(x)) - ptu.from_numpy(y))**2).mean().item()
assert np.isfinite(after) and after < before * .2, (before, after)
assert all(p.grad is None or torch.isfinite(p.grad).all()
           for p in policy.parameters())
print('固定批 MSE:', before, '->', after)
```

**为什么这样写：** 不只比较update返回的最后一个训练loss，而是在训练前后用同一个目标独立算MSE；300次只是便宜的接口检查，不是BC实验预算。no_grad只包评估，不能包训练。linear标签确保小网络确实能拟合，排除随机标签太难的问题。

**怎样验证：** 预期两项shape正确、MSE显著下降；还可以把get_action中的obs[None,:]删一次观察为何shape契约破坏，再恢复。

</details>

<a id="hw1-04"></a>

#### HW1-04：实现采样，先用假环境核对边界

1. 补 `utils.sample_trajectory` 的动作、step 与 rollout_done。已有 `ac=ac[0]`，因此策略 get_action 必须返回 `[1,A]`，而交给环境的动作是 `[A]`。
2. 每步保存的是 `(ob,action,reward,next_ob)`，最后才把 ob 更新为 next_ob；存入 terminal 的是该作业约定的“本条轨迹结束”。这里尚不做 TD bootstrap。
3. 构造一个只在第 3 步终止的简单假环境与输出固定动作的假策略：max_path_length=10 时应采 3 步；max_path_length=2 时应采 2 步。核对最后一项 terminal=1、其余为 0，第一条 next_ob 等于第二条 ob，reward/obs/action 记录长度相同。
4. `sample_trajectories(min_timesteps=5)` 可以返回 6 步，因为它收集完整轨迹；不要截断数组强凑 5。检查实际 envsteps 等于所有轨迹长度之和。
5. 用真实 Ant 和专家采一条短轨迹，先关闭 render。确认 action 数值有限，返回的 observations/actions 维度与示范一致，再恢复完整 horizon。

**常见症状：** action shape 多一维看 get_action/ac[0]；只有一条 transition 看 rollout_done；长度多 1 看 `>=` 与计数时机；专家能跑而 learner 报 NotImplementedError 看是不是漏了 get_action。


<details>
<summary>参考实现 hw1_sample：完整函数：非视频采样基线</summary>

**改哪里：** [assignments/hw1/cs285/infrastructure/utils.py](assignments/hw1/cs285/infrastructure/utils.py)。完整替换 sample_trajectory；对应 ac=TODO、env.step=TODO、rollout_done=TODO。

<!-- reference:hw1_sample -->
```python
def sample_trajectory(env, policy, max_path_length, render=False):
    if render:
        raise NotImplementedError('先完成非视频基线；视频使用原有render分支单独适配')
    ob = env.reset()
    obs, acs, rewards, next_obs, terminals = [], [], [], [], []
    for step in range(max_path_length):
        ac = policy.get_action(np.asarray(ob))[0]  # [1,A] -> [A]
        next_ob, reward, done, info = env.step(ac)
        end = bool(done or step + 1 == max_path_length)
        obs.append(np.asarray(ob).copy())
        acs.append(np.asarray(ac).copy())
        rewards.append(reward)
        next_obs.append(np.asarray(next_ob).copy())
        terminals.append(end)
        ob = next_ob
        if end:
            break
    return dict(observation=np.asarray(obs, dtype=np.float32),
                action=np.asarray(acs, dtype=np.float32),
                reward=np.asarray(rewards, dtype=np.float32),
                next_observation=np.asarray(next_obs, dtype=np.float32),
                terminal=np.asarray(terminals, dtype=np.float32),
                image_obs=np.empty((0,), dtype=np.uint8))
```

**为什么这样写：** 完整函数版替代三个局部TODO，方便直接对照；采用for循环保证最多采max_path_length步。copy防止环境复用同一观测数组而令历史全部变成最后一个状态。保存ob/action之后才把ob更新为next_ob。这里terminal是HW1轨迹结束标记；不要搬去DQN直接当真终止mask。这条参考明确仅支持render=False，与当前关闭视频的路线一致；要保留视频功能可以只把动作/step/end逻辑移入原循环，并保留原render分支。

**怎样验证：** 使用下面假环境分别采自然终止和长度截断；无需MuJoCo验证循环。

</details>


<details>
<summary>参考实现 hw1_fake：检查代码：不用物理模拟器就看清每一步记录</summary>

**改哪里：** `study/experiments/hw1_checks.py`（你新建）。同一检查文件中、作业1导入后添加。

<!-- reference:hw1_fake -->
```python
from cs285.infrastructure.utils import sample_trajectory
class ThreeStepEnv:
    def reset(self):
        self.t = 0
        return np.array([0.], dtype=np.float32)
    def step(self, action):
        self.t += 1
        return np.array([self.t], dtype=np.float32), 1., self.t == 3, {}
class ZeroPolicy:
    def get_action(self, obs):
        return np.zeros((1, 1), dtype=np.float32)
for limit, expected in [(10, 3), (2, 2)]:
    path = sample_trajectory(ThreeStepEnv(), ZeroPolicy(), limit)
    assert len(path['reward']) == expected
    np.testing.assert_array_equal(path['terminal'], [0.]*(expected-1)+[1.])
    np.testing.assert_array_equal(path['observation'][1:],
                                  path['next_observation'][:-1])
print('采样边界通过')
```

**为什么这样写：** 环境状态就是步数，因而可直接观察ob和next_ob错位；ZeroPolicy保留[1,A]维度模拟HW1的策略接口。

**怎样验证：** 两种limit均通过；再手写期望的ob=[0,1,2]和next_ob=[1,2,3]核对。

</details>

<a id="hw1-05"></a>

#### HW1-05：接上 BC 的 buffer 和训练循环

1. 先只做第 0 轮：用原专家 paths 填 buffer。查看 `buffer.obs.shape[0]` 与 `buffer.acs.shape[0]` 相等，且对应相同样本。原 `ReplayBuffer.__len__` 用 `if self.obs` 对非空 ndarray 会报真假歧义；先用 `buffer.obs.shape[0]` 检查，若要修 __len__，仅把判断改为 `self.obs is not None` 并单独记录。
2. 补 minibatch 抽样：使用同一组随机索引取 obs 和 actions，不能各自打乱。先用带样本编号的合成数据验证配对，再换真实数据。
3. 在同一个固定专家 batch 上调用 actor.update，确认日志字典值是可打印标量；随后接上每轮 num_agent_train_steps_per_iter 次更新。
4. 做一次**短流程试跑**，它只查连通性，短 horizon 回报不可作为正式结论：

```bash
cd /home/owl/cs285
python scripts/run_homework.py hw1 -- --expert_policy_file cs285/policies/experts/Ant.pkl --expert_data cs285/expert_data/expert_data_Ant-v4.pkl --env_name Ant-v4 --exp_name debug_bc_ant --n_iter 1 --num_agent_train_steps_per_iter 20 --eval_batch_size 200 --ep_len 100 --video_log_freq -1 --seed 0 --no_gpu
```

5. 检查实际输出目录、事件文件、Training Loss/Eval_AverageReturn/Train_EnvstepsSoFar 三项。第 0 轮读离线专家数据，训练交互计数为 0 可以合理；评估步数另记，不能声称没有任何环境成本。
6. 短流程通过后使用本节后面的完整 BC 命令，去掉 debug 的 ep_len，设置 eval_batch_size 至少 5000，或者明确收集 5–10 个完整回合。保存实际回合数。


<details>
<summary>参考实现 hw1_len：一行条件修正：buffer长度</summary>

**改哪里：** [assignments/hw1/cs285/infrastructure/replay_buffer.py](assignments/hw1/cs285/infrastructure/replay_buffer.py)。ReplayBuffer.__len__，原 if self.obs（非TODO，NumPy真假歧义）。

<!-- reference:hw1_len -->
```python
def __len__(self):
    return 0 if self.obs is None else self.obs.shape[0]
```

**为什么这样写：** None表示尚未装入数据；非空ndarray不能当成一个bool来判断。这里返回transition数，不是episode数。

**怎样验证：** 空buffer长度0；add_rollouts后长度等于obs数组leading维。

</details>


<details>
<summary>参考实现 hw1_batch：局部替换：用同一组索引取训练对</summary>

**改哪里：** [assignments/hw1/cs285/scripts/run_hw1.py](assignments/hw1/cs285/scripts/run_hw1.py)。训练小循环中的 ob_batch, ac_batch = TODO，保留下一行 actor.update。

<!-- reference:hw1_batch -->
```python
n = replay_buffer.obs.shape[0]
assert n > 0
indices = np.random.permutation(n)[:params['train_batch_size']]
ob_batch = replay_buffer.obs[indices]
ac_batch = replay_buffer.acs[indices]
```

**为什么这样写：** permutation先打乱样本编号，再同时索引obs和动作，标签不会错位。若可用数据少于batch，此版返回全部样本；需要固定batch大小时可用np.random.randint有放回抽样并记录差异。不要再对ac_batch单独shuffle。

**怎样验证：** 给obs首列与action首列编码同一编号，抽样后编号仍逐行一致。

</details>

<a id="hw1-06"></a>

#### HW1-06：增加 DAgger，先检查数据而非回报

1. 在 `run_training_loop` 的后续轮，用 learner actor 调 `sample_trajectories` 收状态；不是用 expert 执行动作。
2. 对每条 path 的 observation 批量查询专家，将**动作标签**替换为专家输出；reward/next_observation 仍是 learner 执行产生的原轨迹数据，不能改成“专家真的执行过”的结果。
3. 将重标记的路径加入同一个 buffer，保留已有专家数据与历轮标签，继续训练同一个 learner。记录每轮新增状态数、累计样本数、专家查询数。
4. 测试“同一个观测”的 learner 动作与 expert 标签确实可能不同；确认 buffer 中后来保存的是 expert 标签；第 1 轮累计量大于第 0 轮。buffer 容量用尽后可能截断，需说明。
5. 先用 n_iter=2、每轮 20 次更新、短评估跑通，再恢复 n_iter=10 和正式 horizon。若标签维度异常，先核对批量专家接口，别逐维拼成错位矩阵。
6. 训练回报来自 learner 采样的轨迹；监督 loss 来自聚合标签。画 DAgger 迭代—评估回报图，同时加初始 BC 与示范回报水平线，误差带标明样本单位。


<details>
<summary>参考实现 hw1_dagger：两个局部TODO：先执行learner，再查询专家标签</summary>

**改哪里：** [assignments/hw1/cs285/scripts/run_hw1.py](assignments/hw1/cs285/scripts/run_hw1.py)。后续轮 paths/envsteps=TODO 与 paths=TODO；放在各自原分支，不能在第0轮重收数据。

<!-- reference:hw1_dagger -->
```python
# 对应“collect transitions”处：
paths, envsteps_this_batch = utils.sample_trajectories(
    env, actor, params['batch_size'], params['ep_len'])

# 对应其后“relabel observations”处：
for path in paths:
    labels = expert_policy.get_action(path['observation'])
    assert labels.shape == path['action'].shape
    path['action'] = labels.astype(np.float32)
# 删除原 paths = TODO；paths列表已经原地修改。
```

**为什么这样写：** 第一段用learner得到它实际会遇到的状态；第二段只替换监督动作标签，不再step环境。保留原来的replay_buffer.add_rollouts(paths)和训练循环，所以新旧数据自然聚合。两段中间原有do_dagger条件保留；别把二者复制到for train step内。

**怎样验证：** 第0轮buffer大小为示范N；第1轮新增量等于envsteps_this_batch；检查后来的path动作等于专家在同一obs的输出。

</details>

<a id="hw1-07"></a>

#### HW1-07：完成正式矩阵、理论与复盘

按下方已有矩阵跑两个任务；先种子 0 排错，再跑 1/2。BC 调参只改变一个因素，例如训练梯度步数 100/500/1000/5000；保持数据、网络、评估协议不变并独立命名。BC 失败任务也要做 DAgger，解释是否因状态覆盖改善而获益。

理论先在纸上定义错误事件 E_t，再用 union bound 与 coupling 推状态分布差异，最后分别对末奖励和逐步奖励求回报界；用小反例解释“示范平均分类误差”并非“任何状态误差都小”。报告附假设、常数依赖与有限 horizon。

**结束前逐项确认：** 策略/采样小检查；BC 成功与失败任务；一项四档消融；两任务 DAgger；累计标签证据；理论两问；种子/命令/依赖/原始日志；解释失败结果。任一没做，就在报告标明未完成。下面保留完整实验命令、公式和交付标准供执行时核对。

### 先读什么，改什么

1. `cs285/scripts/run_hw1.py`：训练主循环、参数、专家加载、评估。
2. `cs285/infrastructure/utils.py`：trajectory 采样与张量转换。
3. `cs285/policies/MLP_policy.py`：策略构造、forward、监督更新。
4. `cs285/infrastructure/replay_buffer.py`：数据累积方式。
5. `cs285/policies/loaded_gaussian_policy.py`：理解专家接口。

结合网盘题面与 2023 README 的 TODO 列表，不要按旧 PDF 去找不存在的 `rl_trainer.py` 或 `bc_agent.py`。运行 `rg -n 'TODO|NotImplemented' cs285` 定位当前文件。

### 第一次闭环

```bash
cd /home/owl/cs285
python scripts/run_homework.py hw1 -- \
  --expert_policy_file cs285/policies/experts/Ant.pkl \
  --env_name Ant-v4 --exp_name bc_ant_s0 --n_iter 1 \
  --expert_data cs285/expert_data/expert_data_Ant-v4.pkl \
  --video_log_freq -1 --seed 0
python scripts/run_homework.py hw1 -- \
  --expert_policy_file cs285/policies/experts/Ant.pkl \
  --env_name Ant-v4 --exp_name dagger_ant_s0 --n_iter 10 --do_dagger \
  --expert_data cs285/expert_data/expert_data_Ant-v4.pkl \
  --video_log_freq -1 --seed 0
```

第二个环境可从 Hopper、HalfCheetah、Walker2d 中选：同步修改 expert_policy_file、env_name、expert_data、exp_name。题面要求展示一项 BC 达到专家回报至少 30% 的任务，以及一项 BC 表现不足的任务；若最初选的两个任务都表现良好，再选一个暴露失败的任务并分析，保持数据量、网络与训练预算的比较公平。没有 Humanoid 专家轨迹文件，虽然有专家策略，不能假定已包含其示范数据。

### 实验矩阵与验收

| 组 | 环境 | 对比 | 产出 |
|---|---|---|---|
| A | Ant + 第二环境 | expert / BC / DAgger | 均值、标准差、回合数、训练步数 |
| B | 固定一个环境 | 一项超参数 3–4 档 | 超参数—闭环回报曲线 |
| C | 同上 | DAgger 逐轮 | learner/expert/BC 同图 |

先每组单种子调试，主比较使用 0/1/2 三个训练种子；评估每个训练结果至少 5–10 个完整回合。Ant BC 达到题面的专家 30% 检查后仍应分析第二环境。检查聚合数据规模随 DAgger 轮数增长，专家仅重标记 learner 访问的状态。

报告：`study/reports/hw1.md`，包含实验表、图、完整命令、数据量、失败解释。

### 理论与验收

完成题面第 1 节：在专家分布下平均分类错误率 ε 的假设下，用 coupling/union bound 推导状态分布差异；分别说明仅末步奖励与逐步奖励的回报差距为何呈 O(Tε) 与 O(T²ε)。写清 Rmax 与适用假设，不只记数量级。

从固定批次过拟合开始，再做 BC 两环境、DAgger 两环境和超参数消融。报告中区分训练 loss 与真实闭环回报，用轨迹或状态覆盖解释分布偏移。闭卷能画出专家标注与 learner 执行的区别，且解释所有 TODO 的输入输出，才勾选通过。

### 公式与梯度核对

确定性 BC：最小化 `E_D[||πθ(s)-a_expert||²]`。概率策略可以最小化负对数似然，但应遵从作业策略类约定，不能不说明就换损失。

BC 数据由专家状态分布产生，部署状态分布由学习策略产生。小动作误差会改变后续状态，继而进入示范数据很少覆盖的区域。DAgger 循环：用当前 learner 收集状态 → 向专家请求这些状态的标签 → 加入累计 dataset → 重新训练。不要在采样时始终执行专家动作，否则看不到 learner 的状态分布。

诊断：固定批次过拟合；比较 held-out action error 与真实任务回报；画偏离专家的状态区域。低 action MSE 不能单独证明策略可靠。

<a id="hw2"></a>

## HW2：策略梯度、baseline 与 GAE

**先读：** L5–6；GAE。题面：[assignments/hw2/handout.pdf](assignments/hw2/handout.pdf)。

**本阶段要回答：** 分别推导整轨迹、reward-to-go、baseline 和 GAE；区分降低方差与引入偏差。

### HW2 逐步操作：先验证估计量，再启动策略梯度

本阶段代码路径相对 `assignments/hw2/`。沿用 `cs231n` 和统一启动器；HW1 的动作接口不能整段复制：**HW2 的 get_action 接收单个 `[O]` 状态，直接返回离散标量或连续 `[A]`，采样函数没有 HW1 的 ac[0]。**

<a id="hw2-01"></a>

#### HW2-01：把阅读拆成三轮

1. 题面第 2–3 节 + [L5](sources/slides/lec-5.pdf)：第一次只搞清 log-derivative、整轨迹回报、reward-to-go。纸上推 `∇E[R]=E[∇logπ R]`，说明哪些项不对环境求导。
2. 题面 baseline 部分 + [L6](sources/slides/lec-6.pdf)：第二次推状态 baseline 期望为零，画 actor 与 V 网络两条独立梯度流。
3. 题面 GAE 部分 + [GAE](sources/papers/GAE.pdf) 的 δ/λ-return：第三次理解 MC—TD 插值。先记正确递推，再看题面勘误。不要在 RTG 还算错时同时打开 baseline、normalization、GAE。
4. 阅读后面的实验和理论章节，建立 8 组 CartPole、HalfCheetah baseline、LunarLander 五档 λ、InvertedPendulum 默认/调优五种子、分析题清单。Humanoid 是额外加分。

<a id="hw2-02"></a>

#### HW2-02：先做纯数值函数，完全不用环境

在 `agents/pg_agent.py` 依次实现 `_discounted_return` → `_discounted_reward_to_go` → `_calculate_q_vals`。这两个 helper 原稿只是 `return None`，没有 TODO 注释也必须完成。

把以下预期写进自己的 `study/experiments/hw2_checks.py`：

| 输入 / 选项 | 应得到什么 | 查什么错误 |
|---|---|---|
| rewards=[1,2,3], γ=0.9，full return | [5.23,5.23,5.23] | full return 不是 RTG |
| 同输入，RTG | [5.23,4.7,3] | 从当前步重新计折扣，不多乘 γ^t |
| γ=0，full / RTG | [1,1,1] / [1,2,3] | 两种定义不同 |
| γ=1，RTG | [6,5,3] | 末值与逆序边界 |
| 两轨迹 [1,2] 和 [10]，γ=0.9，RTG | 两数组 [2.8,2]、[10] | 不能在 concatenation 后跨轨迹递推 |
| 所有奖励为零 | 同长度有限零数组 | 空/短序列和 dtype |

使用 `np.testing.assert_allclose`，float32 可用 atol=1e-5。`_calculate_q_vals` 返回逐轨迹数组列表，直到 update 才拼接；记录 episode 边界，禁止假设所有轨迹同长。


<details>
<summary>参考实现 hw2_returns：完整方法：先把回报数值算正确</summary>

**改哪里：** [assignments/hw2/cs285/agents/pg_agent.py](assignments/hw2/cs285/agents/pg_agent.py)。PGAgent._discounted_return/_discounted_reward_to_go 的 return None；_calculate_q_vals的两个None分支。

<!-- reference:hw2_returns -->
```python
def _discounted_reward_to_go(self, rewards):
    rewards = np.asarray(rewards, dtype=np.float32)
    out = np.zeros_like(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = float(rewards[t]) + self.gamma * running
        out[t] = running
    return out

def _discounted_return(self, rewards):
    rtg = self._discounted_reward_to_go(rewards)
    return np.full(len(rtg), rtg[0], dtype=np.float32)

def _calculate_q_vals(self, rewards):
    fn = (self._discounted_reward_to_go if self.use_reward_to_go
          else self._discounted_return)
    return [fn(episode_rewards) for episode_rewards in rewards]
```

**为什么这样写：** running表示“下一时刻开始的折扣回报”，逆序走到t时乘γ再加当前奖励。full-return使用第0步总回报填满同一episode；每条episode单独调用fn，不在拼接后跨边界递推。这里轨迹应非空，若自己的采样器会生成空轨迹应先修采样器。

**怎样验证：** 沿用上面的表：[1,2,3],γ=.9得到RTG=[5.23,4.7,3]、full=[5.23]*3；两episode分别计算。

</details>

<a id="hw2-03"></a>

#### HW2-03：补网络的 forward/get_action/update

1. `networks/policies.py::forward`：离散返回 Categorical(logits)，连续返回 Normal 或 Independent Normal。若用逐维 Normal，log_prob 在动作维求和一次；用 Independent 时已经合并，不能重复 sum。
2. `get_action`：单状态加 batch，采样，再只去掉临时 batch 维。离散动作最终要能被 Gym 接受为合法索引；连续动作保持 `[A]`。评估采样不保留图。
3. `MLPPolicyPG.update`：obs/actions/advantages 转 tensor，`-mean(log_prob*advantage)` 是标量 loss；advantages 不参与学习。原 ptu.from_numpy 总转 float，离散 action 在 log_prob 前显式转换为正确整型；别把连续动作也转 long。
4. 固定状态、固定两个离散动作，设优势分别为 +1/-1：一次小步更新后，被赋正优势的样本动作概率应增加。正负优势都用 log_prob，不能在 loss 外先 argmax。
5. 连续策略用 B=3、O=4、A=2 与 B=1 检查 log_prob shape `[B]`、finite loss、mean_net/logstd 梯度。不要比较一次高噪声环境回报作为梯度正确性测试。
6. `networks/critics.py::forward`：网络最后 `[B,1]` 只 squeeze(-1)，返回 `[B]`；update 用题面给的 q_values 为固定目标拟合 MSE。固定 32 个样本反复更新，应明显降低 loss。
7. 记录 actor 与 critic 参数集合不相交；critic.update 不应改变 actor；actor.update 不应改变 critic。


<details>
<summary>参考实现 hw2_policy：完整方法：分布、采样和策略梯度loss</summary>

**改哪里：** [assignments/hw2/cs285/networks/policies.py](assignments/hw2/cs285/networks/policies.py)。MLPPolicy.forward/get_action；MLPPolicyPG.update（不要替换基类的抽象update）。

<!-- reference:hw2_policy -->
```python
# 放在 MLPPolicy 类中：
def forward(self, obs):
    if self.discrete:
        return distributions.Categorical(logits=self.logits_net(obs))
    mean = self.mean_net(obs)
    std = self.logstd.exp().expand_as(mean)
    return distributions.Independent(distributions.Normal(mean, std), 1)

@torch.no_grad()
def get_action(self, obs):
    x = ptu.from_numpy(np.asarray(obs, dtype=np.float32))[None]
    action = self(x).sample()[0]
    return int(action.item()) if self.discrete else ptu.to_numpy(action)

# 只放在 MLPPolicyPG 子类中：
def update(self, obs, actions, advantages):
    obs = ptu.from_numpy(np.asarray(obs, dtype=np.float32))
    actions = ptu.from_numpy(np.asarray(actions))
    if self.discrete:
        actions = actions.long()
    advantages = ptu.from_numpy(np.asarray(advantages, dtype=np.float32)).detach()
    log_prob = self(obs).log_prob(actions)
    assert log_prob.shape == advantages.shape
    loss = -(log_prob * advantages).mean()
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()
    return {'Actor Loss': ptu.to_numpy(loss)}
```

**为什么这样写：** Categorical输入logits而非先softmax；Independent把A个连续动作维视为同一个事件，log_prob已是[B]。get_action在此返回单动作，与HW1保留batch维不同。负号把最大化期望回报变为最小化loss；advantages是这轮估计的固定权重，不是跟actor同时优化的变量。不要在log_prob前sample新动作，训练使用实际轨迹中的actions。

**怎样验证：** 离散log_prob和连续log_prob均[B]；B=1不变；给单个状态的指定动作正adv，一小步后该动作概率应增加。

</details>


<details>
<summary>参考实现 hw2_critic：完整方法：baseline拟合固定MC目标</summary>

**改哪里：** [assignments/hw2/cs285/networks/critics.py](assignments/hw2/cs285/networks/critics.py)。ValueCritic.forward 的 pass 与 update的loss=None。

<!-- reference:hw2_critic -->
```python
def forward(self, obs):
    return self.network(obs).squeeze(-1)

def update(self, obs, q_values):
    obs = ptu.from_numpy(np.asarray(obs, dtype=np.float32))
    target = ptu.from_numpy(np.asarray(q_values, dtype=np.float32)).detach()
    prediction = self(obs)
    assert prediction.shape == target.shape
    loss = F.mse_loss(prediction, target)
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()
    return {'Baseline Loss': ptu.to_numpy(loss)}
```

**为什么这样写：** squeeze(-1)只去掉value的单输出维，保留B=1。target原始MC q_values，按当前starter约定不使用GAE+V，也不重写目标归一化。

**怎样验证：** 固定32条数据重复拟合loss下降；actor参数不变；baseline输出shape为[B]。

</details>

<a id="hw2-04"></a>

#### HW2-04：完成 advantage 的三种分支

1. 无 baseline：优势就是 q_values；先 normalization=False，做精确数值比较。
2. 有 baseline、无 GAE：先获得更新前的 V(obs)，detach 后用 q_values−V；必须与 q_values 同 shape。当前 starter 的 critic 拟合**原始 MC q_values**，不要照别的实现擅自改为归一化 Q 或 `GAE+V`。
3. 有 baseline、GAE：按 starter 的 terminal=轨迹结束和末值=0 约定逆序递推；在每条边界同时停止下一 value 和下一 advantage 的传递。
4. 精确例子：rewards=[1,2,3]、V=[0.5,1,1.5]、terminals=[0,0,1]、γ=0.9，δ=[1.4,2.35,1.5]。λ=0 输出 δ；λ=1 输出 [4.73,3.7,1.5]，等于 RTG−V；λ=0.5 输出 [2.76125,3.025,1.5]。
5. 将两条 episode 拼在一起并把第二条奖励放大 100 倍，第一条的 GAE 不得变化。B=1 与所有优势相同也不得因标准差为零而 NaN。
6. 最后打开 normalize：检查均值近零、标准差约 1（非退化 batch）；使用同一个 batch 的统计量和小 ε。记录 NumPy std 的定义，避免不必要的无偏/有偏比较误判。
7. 末状态 bootstrap 的严格扩展留到基线完成后：需要 next_obs 和两种 mask，而非只改这一个递推函数。下面公式区保留完整说明。


<details>
<summary>参考实现 hw2_adv：完整方法：三个优势分支和边界</summary>

**改哪里：** [assignments/hw2/cs285/agents/pg_agent.py](assignments/hw2/cs285/agents/pg_agent.py)。PGAgent._estimate_advantage 内所有None/pass，整方法替换。

<!-- reference:hw2_adv -->
```python
def _estimate_advantage(self, obs, rewards, q_values, terminals):
    if self.critic is None:
        advantages = np.asarray(q_values, dtype=np.float32).copy()
    else:
        with torch.no_grad():
            values = ptu.to_numpy(self.critic(ptu.from_numpy(obs)))
        assert values.shape == q_values.shape
        if self.gae_lambda is None:
            advantages = q_values - values
        else:
            advantages = np.zeros_like(q_values, dtype=np.float32)
            carry = 0.0
            for i in reversed(range(len(rewards))):
                continuation = 1.0 - float(terminals[i])
                next_value = values[i+1] if i+1 < len(values) else 0.0
                delta = rewards[i] + self.gamma*continuation*next_value - values[i]
                carry = delta + self.gamma*self.gae_lambda*continuation*carry
                advantages[i] = carry
    if self.normalize_advantages:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return advantages
```

**为什么这样写：** 按starter粗粒度terminal约定，轨迹末端同时挡住下一value和下一adv，不串episode；这是兼容原接口的实现，严格time-limit bootstrap需改采样字段，不能仅改此函数。critic在更新前取value，用no_grad变成优势估计的固定参照。标准差加ε避免常数优势NaN。

**怎样验证：** 用前述δ=[1.4,2.35,1.5]核对λ=0/0.5/1，第二条episode奖励改大后第一条优势不变。

</details>


<details>
<summary>参考实现 checks_common：检查模板：梯度边界、参数变化和两个mask</summary>

**改哪里：** `study/experiments/hw2_checks.py`（你新建）。在公共作业选择模板后添加；其它作业复用这几个辅助函数，不复制环境。

<!-- reference:checks_common -->
```python
import numpy as np
import torch

def snapshot(module):
    return {name:p.detach().clone() for name,p in module.named_parameters()}

def changed(module,before):
    return any(not torch.equal(p.detach(),before[name])
               for name,p in module.named_parameters())

def check_all_finite(info):
    assert all(np.isfinite(float(value)) for value in info.values()),info

def gae_with_two_masks(reward,value,next_value,terminated,episode_end,gamma=.9,lam=.95):
    # 独立桥接函数：不是直接替换HW2现有接口。
    delta=reward+gamma*(1-terminated.astype(np.float32))*next_value-value
    out=np.zeros_like(reward,dtype=np.float32);carry=0.
    for t in reversed(range(len(reward))):
        carry=delta[t]+gamma*lam*(not episode_end[t])*carry
        out[t]=carry
    return out
# 时间截断：允许末状态bootstrap，但不接上下一episode的adv。
adv=gae_with_two_masks(np.array([1.,100.]),np.zeros(2),np.array([2.,0.]),
                      np.array([False,True]),np.array([True,True]))
np.testing.assert_allclose(adv,[2.8,100.])
```

**为什么这样写：** 检查网络更新时先snapshot，再调用一次对应update，比较该变的与不该变的模块；不能要求每个参数元素都变化。两个mask函数帮助理解严格time-limit bootstrap，接入HW2还需同时传next_obs/terminated/episode_end，本文HW2主实现仍遵从原接口。

**怎样验证：** 对actor更新，actor changed=True、critic参数changed=False；critic可能有残余grad但参数没step与参数被更新是两回事。

</details>

<a id="hw2-05"></a>

#### HW2-05：接上 update 与 rollout

1. `PGAgent.update`：先逐轨迹算 q_values，再一致拼接 obs/action/reward/terminal/q_values；验证总长度 B 相同。算优势、actor 更新一次、critic 按 baseline_gradient_steps 更新并合并日志。
2. baseline_gradient_steps=5 是 critic 在同一批固定目标上的五次拟合，不是重采五批轨迹，也不是 actor 重复五次。下一 iteration 重采 on-policy 数据。
3. `utils.sample_trajectory` 沿用 HW1 的记录顺序，但按照 HW2 的无 batch 动作接口；用假环境验证 2 步截断与 3 步终止，记录 terminal 的 starter 语义。
4. `run_hw2.py` 用 sample_trajectories 收至少 batch_size 步，再把轨迹列表交给 agent.update；环境步数取实际返回值。评估轨迹不加入训练 batch。
5. 检查种子：runner 只显式 seed NumPy/torch，自己给训练/评估环境和 action_space 设种子，避免把 --seed 当成覆盖全部随机源。


<details>
<summary>参考实现 hw2_update：完整方法：把列表拼成batch，再分别更新两网络</summary>

**改哪里：** [assignments/hw2/cs285/agents/pg_agent.py](assignments/hw2/cs285/agents/pg_agent.py)。PGAgent.update 中flatten、actor、critic三个TODO，整方法替换。

<!-- reference:hw2_update -->
```python
def update(self, obs, actions, rewards, terminals):
    q_values = self._calculate_q_vals(rewards)
    obs = np.concatenate(obs).astype(np.float32)
    actions = np.concatenate(actions)
    rewards = np.concatenate(rewards).astype(np.float32)
    terminals = np.concatenate(terminals).astype(np.float32)
    q_values = np.concatenate(q_values).astype(np.float32)
    assert len(obs) == len(actions) == len(rewards) == len(terminals) == len(q_values)
    advantages = self._estimate_advantage(obs, rewards, q_values, terminals)
    info = self.actor.update(obs, actions, advantages)
    if self.critic is not None:
        for _ in range(self.baseline_gradient_steps):
            critic_info = self.critic.update(obs, q_values)
            info.update(critic_info)
    return info
```

**为什么这样写：** 在拼接前算q_values保留episode边界；拼接时所有字段采用相同轨迹次序。每轮actor一步，critic可多步拟合同一固定目标；下轮必须重新收on-policy数据。

**怎样验证：** 输入两条长度不同的轨迹，检查sum长度和返回日志；baseline关闭时没有Baseline Loss键，有baseline时有。

</details>


<details>
<summary>参考实现 hw2_sample：完整函数：HW2单动作接口与采样记录</summary>

**改哪里：** [assignments/hw2/cs285/infrastructure/utils.py](assignments/hw2/cs285/infrastructure/utils.py)。sample_trajectory 三处None，完整替换为非视频版本。

<!-- reference:hw2_sample -->
```python
def sample_trajectory(env, policy, max_length, render=False):
    if render:
        raise NotImplementedError('本参考先验证非视频路径')
    ob = env.reset()
    rows = []
    for t in range(max_length):
        ac = policy.get_action(np.asarray(ob))  # 没有HW1的[0]
        next_ob, reward, done, info = env.step(ac)
        end = bool(done or t+1 == max_length)
        rows.append((np.asarray(ob).copy(), np.asarray(ac).copy(), reward,
                     np.asarray(next_ob).copy(), float(end)))
        ob = next_ob
        if end:
            break
    keys = ['observation', 'action', 'reward', 'next_observation', 'terminal']
    path = {k: np.asarray([r[i] for r in rows], dtype=np.float32)
            for i, k in enumerate(keys)}
    path['image_obs'] = np.empty((0,), dtype=np.uint8)
    return path
```

**为什么这样写：** 此处离散action存成float与原starter一致，actor update前再long；env.step拿到的仍是Python int。使用同一个rollout结束标记支撑HW2 GAE近似，不直接用于off-policy TD。

**怎样验证：** 把HW1的假策略改为返回np.zeros(1)或int，重复2步/3步边界检查。

</details>


<details>
<summary>参考实现 hw2_runner：局部TODO：收轨迹，取字段，交给agent</summary>

**改哪里：** [assignments/hw2/cs285/scripts/run_hw2.py](assignments/hw2/cs285/scripts/run_hw2.py)。trajs/envsteps=None与train_info=None，两处分别替换，已有total_envsteps累加/trajs_dict转换保留。

<!-- reference:hw2_runner -->
```python
# 采样处：
trajs, envsteps_this_batch = utils.sample_trajectories(
    env, agent.actor, args.batch_size, max_ep_len)

# 原来的 trajs_dict = ... 行之后，替换 train_info = None：
train_info = agent.update(
    obs=trajs_dict['observation'], actions=trajs_dict['action'],
    rewards=trajs_dict['reward'], terminals=trajs_dict['terminal'])
```

**为什么这样写：** 传入的是逐轨迹数组列表，而非整个轨迹dict列表；字典参数名与PGAgent.update完全对应。保留原total_envsteps更新，别在这里多加一次步数。

**怎样验证：** 短CartPole三轮跑通后再八组；可先打印每个trajs_dict字段的列表长度和第一条shape。

</details>

<a id="hw2-06"></a>

#### HW2-06：先跑 CartPole 三轮，再做正式八组

```bash
cd /home/owl/cs285
python scripts/run_homework.py hw2 -- --env_name CartPole-v0 --exp_name debug_pg --n_iter 3 --batch_size 200 --eval_batch_size 400 --use_reward_to_go --video_log_freq -1 --seed 0 --no_gpu
```

确认 Actor Loss、Train_EnvstepsSoFar、Eval_AverageReturn 均出现且 finite；参数变化；每 iteration 数据被重采。三轮未到 200 分很正常。连通后使用下方 100 iterations 正式配置，把 batch=1000/4000 × RTG on/off × norm on/off **八组全部跑齐**。

每个实验写出 4 个字段：batch、RTG、norm、seed；默认的 discount=1.0 与 learning_rate=0.005 不遗漏。使用实际环境步数比较，不把同 iteration 当成同样本量。

<a id="hw2-07"></a>

#### HW2-07：依次增加 baseline、GAE、调参

- **HalfCheetah：** 用下方 γ=.95、100 iter、batch5000 配置。先无 baseline，再有 baseline，再分别减少 baseline 学习率/更新步数。其余设置固定，不自行加 normalization。比较 critic 拟合误差与 actor 方差/回报；value loss 有量纲，不能只比较绝对大小。
- **LunarLander：** 先按环境段安装/检查 Box2D；用题面网络、300 iter、batch2000、γ=.99、lr=.001、baseline+RTG。依次扫 λ=0/.95/.98/.99/1，不加 normalization。优先看实现检查而非一口气排五条长任务。
- **InvertedPendulum：** 默认配置与调优配置都跑五训练种子，目标回报1000；先用一个验证种子小范围搜 batch/lr/网络，再冻结调优值，保留独立种子评估。画达到稳定阈值的真实样本数，没达到记“未达到”，不要用最后一点伪造 crossing。
- **Humanoid：** 仅在主线完成且预算允许后执行，明确额外加分与本机 CPU 成本。未运行就不勾完整扩展。

**排错次序：** 不动参数先看 return 小例子 → log_prob shape → 梯度符号/adv detach → actor/critic 更新次数 → rollout 边界 → 环境版本/种子 → 才调整 batch、lr、λ。

<a id="hw2-08"></a>

#### HW2-08：完成分析与输出

第 8 节先定义循环 MDP 的轨迹概率、回报与参数范围；用解析求导和 score-function 两条路得到同一梯度，再写方差与 RTG 方差。数值扫描只取合法区间内部，有限差分避开 θ=1；重要性采样明确 target/behavior 支持和 horizon，画权重分布/有效样本量，而不只写“方差很大”。

报告保存八组图、baseline 对照、五档 λ、五种子效率、理论、失败例子与完整配置。把 log 中以 iteration 为 step 的评估曲线，按同一 iteration 的 Train_EnvstepsSoFar 映射到真实步数。下面保留正式参数、矩阵与公式。

### 实现顺序

`infrastructure/pytorch_util.py` → `networks/policies.py` / `critics.py` → `agents/pg_agent.py` → `infrastructure/utils.py` → `scripts/run_hw2.py`。先读已提供的函数签名和 shape，再填 TODO。

完整题面已补齐，`hw2_template.tex` 作为报告骨架。PDF 部分说明仍有旧类名；当前 baseline 在 `networks/critics.py`，策略在 `networks/policies.py`，不寻找旧版 `MLPPolicyPG`。命令以当前 argparse 为准。

### CartPole 基线

```bash
cd /home/owl/cs285
python scripts/run_homework.py hw2 -- \
  --env_name CartPole-v0 --exp_name cartpole_rtg_na_s0 \
  --n_iter 100 --batch_size 1000 --learning_rate 0.005 \
  --use_reward_to_go --normalize_advantages --seed 0 --no_gpu
```

按下表修改 flags，复制命令时同时改 exp_name：

| 开关组合 | `--use_reward_to_go` | `--normalize_advantages` |
|---|---|---|
| full return | 不加 | 不加 |
| RTG | 加 | 不加 |
| full return + norm | 不加 | 加 |
| RTG + norm | 加 | 加 |

四个组合各用 batch=1000、4000，**共 8 组**（新补题面要求）；同步修改 exp_name。分两张图展示小/大 batch，横轴均为真实环境步数。题面使用 CartPole-v0，回报上限 200；如果主动改成 v1，horizon 与上限也改变，须另列实验，不能套用 200 的验收。

100 次迭代在两种 batch 下的交互预算不同；另加同预算对照可帮助判断样本效率。

### baseline 与 GAE

```bash
python scripts/run_homework.py hw2 -- \
  --env_name HalfCheetah-v4 --exp_name cheetah_baseline_s0 \
  --n_iter 100 --batch_size 5000 --learning_rate 0.01 \
  --discount 0.95 --use_reward_to_go --use_baseline \
  --baseline_learning_rate 0.01 --baseline_gradient_steps 5 --seed 0
python scripts/run_homework.py hw2 -- \
  --env_name LunarLander-v2 --exp_name lunar_gae095_s0 \
  --ep_len 1000 --discount 0.99 --n_iter 300 \
  --n_layers 3 --layer_size 128 --batch_size 2000 --learning_rate 0.001 \
  --use_reward_to_go --use_baseline --gae_lambda 0.95 --seed 0 --no_gpu
```

上面是有效的起始配置，不保证任何环境/实现下自动达到高分。模板要求 baseline 版本 HalfCheetah 平均回报超过 300 作为参考；GAE 最佳 LunarLander 期待接近 200（180+）。先与同 discount=0.95、同其它参数的无 baseline 配置对照，再降低 baseline 梯度步数/学习率；GAE 扫描 λ=0、0.95、0.98、0.99、1。InvertedPendulum 先做小范围学习率、batch、网络宽度搜索，选定后五种子验证；Humanoid 是模板额外加分项。

**最小检查：** 奖励递推手算匹配；baseline 不流入 actor 梯度；连续动作 log_prob 的 action 维已合并；每轮 on-policy 数据不会被不加修正地当离线数据反复使用。

starter 的 `terminal` 表示采样轨迹结束，GAE 接口未提供截断末状态 bootstrap 所需的完整信息。先遵从原题完成基线，再按本节下方的两种 mask 说明单独做终止语义改进实验；不要跨 episode 引用 value。

报告：`study/reports/hw2.md`。附模板中的 analysis 解答和至少一个失败配置，而不是只挑最高分。

### 题面必须完成的理论与补充

- 第 8 节单状态循环 MDP：推导策略梯度与直接求导的一致性；计算普通估计器与 RTG 的方差并作图；再分析长 horizon 的 importance sampling 方差。注意 θ=1 时无限期望回报，不能将有限值公式端点直接代入。
- 第 9 节 discussion 记录耗时与问题。第 7 节 Humanoid 是 extra credit，可以在主线通过后再挑战，不视为必做前置。
- InvertedPendulum 默认：100 iterations、batch=5000、RTG+baseline+advantage normalization、无 GAE；默认与调优配置均跑五种子，目标是在更少环境步数达到 1000。保持同版本与评估协议。
- 新题面部分折扣/GAE 公式存在索引和归一化笔误：整轨迹累计按第 3.1 节 `sum γ^t r_t`，reward-to-go 按 `sum γ^(t'-t)r_t'`；GAE 以 δ 递推与原论文为准。不要照第 2.2 节中前后不一致的 n-step 下标或归一化系数直接编码。

**出关：** 手算 `[1,2,3]` 的 RTG/GAE；解释 baseline 期望不改变梯度的条件；完整 8 组与 λ 五档；理论题、五种子样本效率和失败配置都在报告中。

### 公式与梯度核对

通常的有限轨迹估计（按作业定义决定是否包含外层折扣权重）：

`Lπ = -mean(logπθ(a_t|s_t) * Â_t)`。

reward-to-go 从后向前递推：`G_t = r_t + γ G_(t+1)`。整轨迹回报则同一条轨迹各时间点使用同一个轨迹 return。目标是减小与当前动作无关的过去奖励造成的噪声。

状态 baseline 的期望贡献为零，因为对固定状态 `sum_a π(a|s)∇logπ(a|s)=0`；动作相关 baseline 一般没有这个性质。value 网络拟合 return，而 actor 使用 detach 后的优势。归一化优势时加小 ε，不能把不同 episode 的回报递推串在一起。

基线检查：奖励 `[1,2,3]`、γ=0.9，reward-to-go 为 `[5.23,4.7,3]`。这里是无 bootstrap 的完整轨迹例子。

`δ_t = r_t + γ(1-terminal_t)V(s_(t+1)) - V(s_t)`。

GAE：`Â_t = δ_t + γλ * continuation_t * Â_(t+1)`。注意有两个 mask：bootstrap mask 只看是否真终止；优势递推的 continuation mask 还要阻止跨 reset 传播。时间上限截断通常可以用末状态 value bootstrap，但不能把下一条新 episode 的优势接上来。

λ=0：一步 TD；λ=1：在正确末端 bootstrap 下趋近 MC 优势形式。降低 λ 通常降低方差、增加对 critic 近似的依赖；不是无条件“更低 λ 更好”。

**2023 HW2 的限制：** starter 把 `terminal` 定义成“本条采样轨迹的结尾”，包括 `max_length`，GAE 函数只有 `obs/rewards/q_values/terminals`，还附了末 value=0 的提示。它没有提供区分真终止/截断并在末状态 bootstrap 的完整接口。先按题面约定完成基线，报告这个近似；若做正确 time-limit bootstrap 扩展，需要同时修改采样记录、保留末 `next_obs`、传递两种 mask 并验证，不能只在 GAE 循环改一个 mask，也不能误把下一条轨迹的 value 接上。

`L_V = mean((V(s)-target_return)²)`。使用 GAE 时 target_return 常取 `Â + V_old`，也可能作业另有约定；看当前函数参数，不混用不同目标。

<a id="hw3"></a>

## HW3：DQN 与 SAC

**先读：** L7–8，回查 L6；DQN、Double DQN、SAC 两篇。题面：[2023 分节源码](assignments/hw3/template/hw3_text)。

**本阶段要回答：** 分别追踪 replay、target、actor 与 critic 的数据和梯度；不能只依据 loss 判断控制效果。

### HW3 逐步操作：DQN 完整通过后再开始 SAC

环境仍为 cs231n，路径相对 `assignments/hw3/`。本作业已经提供了网络、buffer、分布类和大部分训练框架；重点是正确连接数据、目标与更新，而非重新搭整个工程。

<a id="hw3-01"></a>

#### HW3-01：先划定题面范围和阅读任务

1. 打开 [00_main.tex](assignments/hw3/template/hw3_text/00_main.tex)，确认正式引用的是 analysis、DQN、SAC。跳过未引用的 `03_on_policy_ac.tex`，保留 L6 的 actor-critic 理论学习。
2. DQN 前读 [L7](sources/slides/lec-7.pdf)、[L8](sources/slides/lec-8.pdf)，寻找 Bellman backup、function approximation、replay、target network、overestimation。再读 DQN 算法框和 Double DQN 的选择/评价分离公式。
3. SAC 前读 L6、SAC 两篇的 policy improvement/soft backup/reparameterization 小节；用纸画出 actor、online critic、target critic、buffer 的参数与梯度箭头。此时不必把自动温度或 REDQ 纳入必做。
4. 在笔记中分开列 DQN 的五项产出与 SAC 的四类对照，避免只完成 SAC 就忽略 Atari/超参数题。

<a id="hw3-02"></a>

#### HW3-02：先读配置与 replay，理解程序如何启动

1. `scripts/scripting_utils.py::make_config` 读 YAML、取 base_config、调用 `env_configs.configs`。沿 `experiments/dqn/cartpole.yaml` 到 `env_configs/dqn_basic_config.py::basic_dqn_config`，找 make_critic、make_env、total_steps、learning_starts、batch_size、target_update_period。
2. `scripts/run_hw3_dqn.py` 中找 env/eval_env/render_env 三个实例，以及 replay_buffer 创建位置。非视频模式不调用 render，但仍可能创建 render_env；这不等于已经测试渲染。
3. `ReplayBuffer.insert/sample`：输入一条 transition，输出 dict；采样有放回，早期 buffer 小于 batch_size 也可能正常。使用两条带编号数据验证 obs/actions/next_obs 配对；容量设 3 插入 5 条，检查覆盖和有效区间。
4. `ptu.from_numpy` 会保留部分 dtype；看 actions 是否 long、dones 是否 bool，目标里不要对 bool 直接写 `1-done` 导致新 torch 报错，先按公式显式转为浮点 mask。
5. 先不要运行 Atari。像素 buffer 有 `on_reset`、next-frame 和 frame history 的额外约定，在后续步骤单独处理。


<details>
<summary>参考实现 lifecycle：公共修正：环境由runner统一关闭，buffer有效长度要区分</summary>

**改哪里：** [assignments/hw3/cs285/infrastructure/utils.py](assignments/hw3/cs285/infrastructure/utils.py)。HW3/HW4/HW5的sample_trajectory中已有env.close()；ReplayBuffer.__len__返回size累计值（均非学生TODO）。

<!-- reference:lifecycle -->
```python
# HW3/HW4/HW5 utils.sample_trajectory：删掉函数内的 env.close() 那一行。
# 在拥有该env的runner最外层结束后（最好try/finally）关闭env，见微调完整函数。

# 统计buffer有效数据时，不把累计size当成实际可读数组长度：
valid_n = min(replay_buffer.size, replay_buffer.max_size)
# 只有统计/dataset审计用这个数；不要改插入函数的累计size计数。
```

**为什么这样写：** 一个采样helper结束一条轨迹不代表环境生命周期结束；由runner关闭避免评估后重用已关闭环境。buffer.size会累计超过容量，原__len__仍返回size，统计或序列转换必须显式取min。size用来确定下次插入位置，不可简单在insert里截成容量。

**怎样验证：** 容量3插5条，valid_n=3而size=5；sample能运行；评估一次后训练env状态不变。

</details>

<a id="hw3-03"></a>

#### HW3-03：实现最小 DQN learner，不接真实环境

按 `agents/dqn_agent.py` 中顺序完成：

1. **get_action：** ε=0 时取 online Q argmax，返回 Python int；ε=1 时均匀随机动作。内部已有 tensor 转 NumPy/squeeze/item 的返回路径，选择分支必须都满足这个契约。
2. **update_critic 的 target：** 在 no_grad 下计算 target Q；普通版用 target argmax，再取 target 的值；做 mask 后与 reward 相加。`target_values` 必须 `[B]`。
3. **prediction/loss：** online Q 输出 `[B,num_actions]`，按数据中的 actions gather 得 `[B]`；MSE 只对 online Q 更新。保留 critic_loss/q_values/target_values/grad_norm 日志。
4. **update：** 每次调用 critic update，按 target_update_period 执行硬同步，并返回统计；初始化已同步，不能每步都无条件同步。
5. **Double DQN：** 后加开关，让 online 网络只负责 argmax，target 网络评价选出的动作；不增加第二个独立训练的 DQN critic。

把以下例子放入自己创建的 `study/experiments/hw3_dqn_checks.py`。使用固定输出网络或 mock critic，让数值精确可控：

| 情况 | 预期 |
|---|---|
| reward=1、γ=.9、非终止、next online=[10,0]、next target=[0,5] | 普通 target=5.5，Double target=1 |
| 相同数据但 done=True | 两者 target 都=1 |
| batch actions=[1,0]，Q=[[2,7],[3,9]] | 被训练预测值=[7,3]，不是每行 max=[7,9] |
| online 更新一次，尚未到同步时点 | target state_dict 不变 |
| 到同步时点 | online 与 target 对应参数一致 |
| target 2、online 6，软同步 τ=.25（给后面 SAC 用） | 新 target=3，核对系数方向 |

另做 B=1、全部终止、全部不终止、reward 为负的检查。loss.backward 后 target 不应收到本次目标的梯度；记录不是只看 loss 可计算。


<details>
<summary>参考实现 dqn_get：完整方法：epsilon-greedy输出Python整数</summary>

**改哪里：** [assignments/hw3/cs285/agents/dqn_agent.py](assignments/hw3/cs285/agents/dqn_agent.py)。DQNAgent.get_action 的 action=...；HW5同名方法也可按此实现（默认epsilon用0.0）。

<!-- reference:dqn_get -->
```python
@torch.no_grad()
def get_action(self, observation, epsilon=0.02):
    if np.random.random() < epsilon:
        return int(np.random.randint(self.num_actions))
    obs = ptu.from_numpy(np.asarray(observation))[None]
    return int(self.critic(obs).argmax(dim=-1).item())
```

**为什么这样写：** 该整方法版直接return int，删除原函数末尾ptu.to_numpy返回语句，不能把int再按tensor转换。探索随机数由NumPy seed控制；argmax只在动作维做。默认epsilon=.02保留原HW3评估约定，不悄悄换成纯greedy；HW5默认0.0。

**怎样验证：** epsilon=0每次返回最大Q动作；epsilon=1大批采样覆盖所有动作；next_obs与像素dtype不要在此额外压成错误维度。

</details>


<details>
<summary>参考实现 dqn_loss：完整方法：Double Q差异只在选动作的网络</summary>

**改哪里：** [assignments/hw3/cs285/agents/dqn_agent.py](assignments/hw3/cs285/agents/dqn_agent.py)。DQNAgent.update_critic 所有...与Double分支raise，完整替换。

<!-- reference:dqn_loss -->
```python
def update_critic(self, obs, action, reward, next_obs, done):
    with torch.no_grad():
        next_qa = self.target_critic(next_obs)
        selecting_qa = self.critic(next_obs) if self.use_double_q else next_qa
        next_action = selecting_qa.argmax(dim=-1)
        next_q = next_qa.gather(1, next_action[:, None]).squeeze(1)
        target = reward + self.discount*(1.0-done.float())*next_q
    qa = self.critic(obs)
    q = qa.gather(1, action.long()[:, None]).squeeze(1)
    assert q.shape == target.shape == reward.shape
    loss = self.critic_loss(q, target)
    self.critic_optimizer.zero_grad()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        self.critic.parameters(), self.clip_grad_norm or float('inf'))
    self.critic_optimizer.step()
    self.lr_scheduler.step()
    return dict(critic_loss=loss.item(), q_values=q.mean().item(),
                target_values=target.mean().item(), grad_norm=grad_norm.item())

def update(self, obs, action, reward, next_obs, done, step):
    stats = self.update_critic(obs, action, reward, next_obs, done)
    if step % self.target_update_period == 0:
        self.update_target_critic()
    return stats
```

**为什么这样写：** gather的索引要[B,1]，squeeze(1)取回[B]；只对dataset动作的Q回归，不把整行Q都拉向同一target。done.float兼容新torch的bool张量；target无图，online有图。target同步发生在本次critic更新后，与step计数一致。

**怎样验证：** 上一节online=[10,0]/target=[0,5]例子分别得到target5.5与1；全终止target=reward；检查target参数不被optimizer直接改变。

</details>

<a id="hw3-04"></a>

#### HW3-04：实现 DQN runner，核对 transition 生命周期

1. 用 agent.get_action(observation,epsilon) 选动作，再 env.step。
2. **reset 条件**用 done；**buffer 的 Bellman done**用 `done and not truncated`。`next_observation` 存 step 返回的真实末状态，而非 reset 的新起点。
3. 先 insert 后 reset。之后若 done 就调用现有 reset_env_training；否则 observation=next_observation。漏更新会反复基于旧状态选动作。
4. 到 learning_starts 后 sample、转 tensor、调用 agent.update 并传 step。不要在阈值前对空 buffer 训练，也不要忘了学习率 schedule 已在 learner 更新。
5. 画一个 3 步假环境时序表，分别模拟自然结束与 time limit；给两种情况检查 buffer done。训练/评估使用独立环境，种子也分别固定。
6. 用 cartpole YAML 复制出 debug 配置，设 total_steps=2000、learning_starts=100、batch_size=32，独立 exp_name。用 make_config 后打印这些最终值，确认键被实际读取。
7. 调试时 `eval_interval=500`、`num_eval_trajectories=2`、render=0，只验证 replay 增长、loss/Q 有限、网络变化与日志；此配置不是正式收敛判据。使用启动器的 `-cfg` 指向你刚创建的文件，不引用尚未创建的路径。
8. 通过后回到原 cartpole 配置，目标接近 500；再做 lr=.05 的不稳定性实验，看 q_values/critic_loss，而非只看回报。


<details>
<summary>参考实现 dqn_runner：局部TODO：两种buffer的插入方式</summary>

**改哪里：** [assignments/hw3/cs285/scripts/run_hw3_dqn.py](assignments/hw3/cs285/scripts/run_hw3_dqn.py)。Compute action、Step、Add data、Sample、Train五组TODO；分段放回原位置。

<!-- reference:dqn_runner -->
```python
# Compute action + Step：
action = agent.get_action(observation, epsilon)
next_observation, reward, done, info = env.step(action)
# 保留原 next_observation=np.asarray(...) 与 truncated=...。

# Add data 分支：
if isinstance(replay_buffer, MemoryEfficientReplayBuffer):
    replay_buffer.insert(action=action, reward=reward,
        next_observation=next_observation[-1],
        done=bool(done and not truncated))
else:
    replay_buffer.insert(observation=observation, action=action, reward=reward,
        next_observation=next_observation, done=bool(done and not truncated))
# 保留随后原有done/reset处理。

# learning_starts门槛之后：
batch = replay_buffer.sample(config['batch_size'])
batch = ptu.from_numpy(batch)  # 原脚本已有，不再重复一行
update_info = agent.update(batch['observations'], batch['actions'],
    batch['rewards'], batch['next_observations'], batch['dones'], step)
```

**为什么这样写：** 像素buffer存的是最后一帧而非整个stack，首帧由原reset_env_training/on_reset处理。插入先于reset，所以末状态不会被新起点覆盖。示例把已有from_numpy放在一起展示；实现时保留一份。

**怎样验证：** 假环境自然终止buffer.done=True；time limit buffer.done=False但环境仍reset；sample字段一一对应update参数。

</details>

<a id="hw3-05"></a>

#### HW3-05：执行 DQN 的正式实验与 Atari 检查

- **LunarLander：** 先执行本阶段环境检查 `python scripts/env_doctor.py --box2d`。DQN、Double DQN 各用种子1/2/3；同轴画种子聚合曲线、保留崩溃种子。高回报后崩溃可能正是题目现象，不能删除曲线。
- **四档消融：** 新建 `experiments/dqn/hyperparameters/`，复制四份同一 base YAML，选 learning_rate 等一个参数改变；把四份 diff 放报告。增加/减少网络宽度属于算力变化，要另报训练耗时。
- **Atari：** 只有开始该题时才补 ALE/ROM，具体按下方环境说明。先 `gym.make('MsPacman-v0')` reset/step，再检查 wrapper 的输出是堆叠灰度 uint8、形状与卷积输入一致；4帧×84×84 不代表实际环境只走一步。
- `MemoryEfficientReplayBuffer` 每次新 episode 先 on_reset 存首帧，每次 transition 只传**下一帧**，别把 regular buffer 的 observation 参数原样照搬。用短序列查 frame history、done/reset 不跨局；保持 uint8，避免把 buffer 内存放大4倍。
- 完成后跑题面100万步配置，保存 train_return/eval_return、交互计数与 elapsed。CPU先跑一小段测吞吐再预估；不足预算的正式任务明确保留待补。

#### Atari 专用依赖：只在做到该题时按顺序补

当前没有安装ALE/ROM，也没有声称MsPacman通过。在现有cs231n中先只检查包和ROM可用性，再考虑安装：旧Gym0.25的Atari接口通常对应`ale-py~=0.7.5`；可选命令为 `python -m pip install --no-cache-dir ale-py==0.7.5 AutoROM==0.6.1`，但这是**尚未实测的旧接口分支**，并不保证旧二进制支持NumPy2。ROM按你有权使用的来源导入，可用AutoROM工具或已有本地ROM路径，不预先下载所有游戏。

顺序是：`import ale_py` → 导入所需ROM → `gym.make('MsPacman-v0')` → 单步 → 题面Atari wrapper → buffer首帧/下一帧检查 → 卷积Q一次forward/backward → 最后才长训练。每步单独记录结果。若出现NumPy1编译的扩展不能在NumPy2运行、注册缺失或ROM缺失，先判定是哪一类；不要为它降级整个cs231n。需要移植时可评估新版ALE/Gymnasium并写集中适配器，把reset/step、frame skip、life-loss、time-limit和预处理全部核对；这条移植路线需要另外实测，不能仅换环境名就声称复现旧100万步/1500分结果。当前未跑的Atari在进度表继续保持未完成，先把其余控制/离线主线完成。

<a id="hw3-06"></a>

#### HW3-06：先检查 SAC 已有分布，不急着改 actor

1. 顺读 `networks/mlp_policy.py` → `infrastructure/distributions.py` → `networks/state_action_value_critic.py`。本版网络 forward **已有实现**，不按旧题面重新填不存在的网络 TODO。
2. 构造 B=4、O=3、A=2，验证 actor 返回 Distribution；sample/rsample 得 `[4,2]`；log_prob 得 `[4]`；critic 得 `[4]`。再用 B=1。
3. tanh 和 Independent 已合并动作维并修正 Jacobian，不再手写减一遍 log(1−a²)。SAC 配置用 RescaleAction 将 [-1,1] 映到实际动作范围。
4. 状态依赖 std 使用 softplus+1e-2；不要将某个输出当 logstd 再 exp。固定 std 分支源码中把固定值写死为0.1，若使用非默认 fixed_std 实验，先修这个已提供代码的约定并记录，而不是以为传参自动生效。
5. 对 rsample 动作经过 critic 的标量 loss 反传，确认 actor 参数有梯度；普通 sample 路径不应被误当作 reparameterization。这一步可在任何真实 rollout 前完成。


<details>
<summary>参考实现 sac_distribution：检查现成网络：确认rsample路径</summary>

**改哪里：** `study/experiments/hw3_sac_checks.py`（你新建）。选择作业3并初始化ptu后添加；不修改已提供网络。

<!-- reference:sac_distribution -->
```python
import torch
from cs285.networks.mlp_policy import MLPPolicy
from cs285.networks.state_action_value_critic import StateActionCritic
actor = MLPPolicy(2, 3, False, 2, 32, use_tanh=True, state_dependent_std=True)
critic = StateActionCritic(3, 2, 2, 32)
obs = torch.zeros(4, 3)
dist = actor(obs)
action = dist.rsample()
assert action.shape == (4, 2)
assert dist.log_prob(action).shape == (4,)
loss = -critic(obs, action).mean()
loss.backward()
assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.parameters())
```

**为什么这样写：** 该检查只证明已提供模块能把Q的动作梯度传给actor，不证明你的SAC update正确；sample版本不具备相同的动作梯度。

**怎样验证：** 先清梯度，把rsample换sample重复看actor梯度，再恢复；当前Q网络也可能有梯度，但不应被actor_optimizer更新。

</details>

<a id="hw3-07"></a>

#### HW3-07：按“target → critic → entropy → 两类 actor”实现 SAC

1. **q_backup_strategy：** 输入/输出 `[K,B]`。mean/min 沿 K 维，若先得 `[B]` 则扩回 K；doubleq 交换两 critic 的 target。测试 next_qs=[[1,4],[3,2]]：mean 两行均[2,3]，min 两行均[1,2]，doubleq 两行依次[3,2]/[1,4]。REDQ是选做，不让未实现分支静默冒充已完成。
2. **update_critic：** no_grad 下从 next action distribution 采动作、算 target_critic、按 backup 策略合并、必要时加熵，再组 reward/mask；online `critic(obs,action)` 拟合这些 target。多个 critic 的 MSE 如何归约要说明，保持与学习率比较一致。
3. **entropy：** squashed distribution 未必有解析 entropy，用样本 `-log_prob` 估计。训练 actor 熵项需要可导路径，不能让整个 entropy 都在 no_grad 下。B维输出，更新中取均值。
4. **REINFORCE actor：** sample 数 S 对应 `[S,B,A]`，Q 是 `[K,S,B]`，按 starter 先在 K 维平均，Q/adv 权重 detach；log_prob `[S,B]` 反传 score-function。不能在 no_grad 内连 log_prob 都算掉。
5. **重参数化 actor：** 动作使用 rsample，critic 值对动作保留梯度；基础 loss 是负 Q。注意现有 `update_actor` 已统一减 temperature×entropy，**不要在 actor_loss_reparametrize 里再加入一次熵**。starter 的 actor Q 聚合与论文常见 min 变体分别说明，先保持一个约定完成可比基线。
6. **update：** 按 num_critic_updates 更新 critic，actor一次，硬/软target二选一，非空汇总critic日志。检查函数内部已有 scheduler.step，避免runner重复执行。
7. **run_hw3_sac.py：** random_steps 内随机，之后 actor；sample buffer → ptu.from_numpy → update；记录done/truncated与真实步数。

先用全终止样本验证 target=reward；再给固定 Q 和 log_prob 验证熵的符号：`-α logπ` 是增加 target 的熵奖励。固定 seed 对actor梯度做 finite-difference 时要复用随机噪声，否则噪声会淹没微小差分。


<details>
<summary>参考实现 sac_backup：完整方法：沿critic维合并，再扩回每个critic</summary>

**改哪里：** [assignments/hw3/cs285/agents/soft_actor_critic.py](assignments/hw3/cs285/agents/soft_actor_critic.py)。SoftActorCritic.q_backup_strategy，三处raise与REDQ选做分支。

<!-- reference:sac_backup -->
```python
def q_backup_strategy(self, next_qs):
    k, b = next_qs.shape
    assert k == self.num_critic_networks
    mode = self.target_critic_backup_type
    if mode == 'doubleq':
        assert k == 2, '交叉double-Q需要两个critic'
        return next_qs.flip(0)
    if mode == 'min':
        reduced = next_qs.min(dim=0).values
    elif mode == 'mean':
        reduced = next_qs.mean(dim=0)
    elif mode == 'redq':
        raise NotImplementedError('选做REDQ未实现，不静默退化为其它策略')
    else:
        raise ValueError(mode)
    return reduced[None].expand(k, b)
```

**为什么这样写：** dim=0是critic维；doubleq是每个critic用对方的target，不等于DQN online选动作/target评价。min/mean先得[B]再broadcast成[K,B]。

**怎样验证：** 输入[[1,4],[3,2]]，mean=[[2,3]]扩成两行；min=[[1,2]]扩成两行；doubleq交换行。

</details>


<details>
<summary>参考实现 sac_critic：完整方法：soft target与critic回归</summary>

**改哪里：** [assignments/hw3/cs285/agents/soft_actor_critic.py](assignments/hw3/cs285/agents/soft_actor_critic.py)。SoftActorCritic.update_critic 所有...，完整替换。

<!-- reference:sac_critic -->
```python
def update_critic(self, obs, action, reward, next_obs, done):
    with torch.no_grad():
        dist = self.actor(next_obs)
        next_action = dist.sample()
        next_qs = self.q_backup_strategy(self.target_critic(next_obs, next_action))
        if self.use_entropy_bonus and self.backup_entropy:
            next_qs = next_qs - self.temperature * dist.log_prob(next_action)[None]
        target = reward[None] + self.discount*(1.0-done.float())[None]*next_qs
    prediction = self.critic(obs, action)
    assert prediction.shape == target.shape
    loss = self.critic_loss(prediction, target)
    self.critic_optimizer.zero_grad()
    loss.backward()
    self.critic_optimizer.step()
    return dict(critic_loss=loss.item(), q_values=prediction.mean().item(),
                target_values=target.mean().item())
```

**为什么这样写：** target内actor、target Q和熵不需要导数；next_action的同一随机样本用于Q与log_prob。-αlogπ是熵奖励；actor动作维已由Distribution合并，不再求sum。loss对[K,B]均方平均，保留与当前学习率的对应。

**怎样验证：** 全终止target=reward的K行复制；temperature=0时关闭soft项；输出finite且target网络参数不被critic optimizer更新。

</details>


<details>
<summary>参考实现 sac_actor：完整方法：两种actor估计器与熵，只加一次</summary>

**改哪里：** [assignments/hw3/cs285/agents/soft_actor_critic.py](assignments/hw3/cs285/agents/soft_actor_critic.py)。entropy、actor_loss_reinforce、actor_loss_reparametrize；保留原update_actor。

<!-- reference:sac_actor -->
```python
def entropy(self, action_distribution):
    action = action_distribution.rsample()
    return -action_distribution.log_prob(action)  # [B]，保留可导路径

def actor_loss_reinforce(self, obs):
    dist = self.actor(obs)
    with torch.no_grad():
        action = dist.sample((self.num_actor_samples,))  # [S,B,A]
        expanded_obs = obs[None].expand(self.num_actor_samples, -1, -1)
        qs = self.critic(expanded_obs, action)          # [K,S,B]
        weight = qs.mean(dim=0)                         # [S,B]
    log_prob = dist.log_prob(action)                    # [S,B]，此处需要图
    loss = -(log_prob * weight).mean()
    return loss, self.entropy(dist).mean()

def actor_loss_reparametrize(self, obs):
    dist = self.actor(obs)
    action = dist.rsample()
    # 与上面的REINFORCE相同，基础版本actor对critic ensemble取mean。
    loss = -self.critic(obs, action).mean()
    return loss, self.entropy(dist).mean()
```

**为什么这样写：** 两者优化的基础Q聚合一致才可比较梯度估计：REINFORCE把Q当固定权重，reparam通过Q对action求导。已有update_actor会减temperature*entropy，这里不再加αlogπ。常见现代SAC actor用min Q是另一变体，本参考保留starter的mean约定并在报告说明。entropy单独采样用rsample，以支持squashed分布；估计有噪声，不要求每一步熵增加。

**怎样验证：** 固定seed用B=1和S=1/10跑，shape正确；actor反传后有梯度。critic可能积累无用梯度，但actor_optimizer只改actor；下次critic update先zero_grad。

</details>


<details>
<summary>参考实现 sac_update：完整方法：调度critic、actor、target与学习率</summary>

**改哪里：** [assignments/hw3/cs285/agents/soft_actor_critic.py](assignments/hw3/cs285/agents/soft_actor_critic.py)。SoftActorCritic.update 的三个TODO，整方法替换。

<!-- reference:sac_update -->
```python
def update(self, observations, actions, rewards, next_observations, dones, step):
    assert self.num_critic_updates >= 1
    infos = [self.update_critic(observations, actions, rewards, next_observations, dones)
             for _ in range(self.num_critic_updates)]
    actor_info = self.update_actor(observations)
    if self.soft_target_update_rate is not None:
        self.soft_update_target_critic(self.soft_target_update_rate)
    elif step % self.target_update_period == 0:
        self.update_target_critic()
    self.actor_lr_scheduler.step()
    self.critic_lr_scheduler.step()
    critic_info = {key: float(np.mean([info[key] for info in infos]))
                   for key in infos[0]}
    return {**actor_info, **critic_info,
            'actor_lr': self.actor_lr_scheduler.get_last_lr()[0],
            'critic_lr': self.critic_lr_scheduler.get_last_lr()[0]}
```

**为什么这样写：** 这是同一batch上多次critic更新的starter语义，不是每次都向环境采样。soft/hard二选一；scheduler在外层update每次一次，与原框架一致。

**怎样验证：** tau=.25,old target2,online6应变3；num_critic_updates=2时critic更新两次、actor一次。

</details>

<a id="hw3-08"></a>

#### HW3-08：分四关验证 SAC，而不是一次跑 Humanoid

1. **Pendulum critic：** 使用 sanity_pendulum。Q应与奖励/折扣量级一致，观察它是否稳定；随机/未训练actor的回报低并不说明critic错。该配置原本可运行，尚未完成actor时可在自己的debug配置/循环临时只更新critic，记录修改，避免空 actor 分支阻断先验检查。
2. **熵：** 看有界动作的熵估计能否增加；均匀[-1,1]一维微分熵为log2，不是0，也不是正态无界熵。不将任一采样误差当成严格上界违例。
3. **InvertedPendulum：** REINFORCE与reparam两份sanity配置都过，争取接近1000；检查梯度再调参。
4. **HalfCheetah：** S=1/S=10/reparam三条正式曲线；同时报动作采样的额外计算；再做Hopper single/double/min Q对照、Humanoid500K步截断。固定其它配置，不把算法对照和不同网络混为一组。

**结束条件：** analysis五节、DQN矩阵、target/mask证据、SAC分布与梯度检查、三估计器与多critic对照、Humanoid范围如实标记。报告按“理论 → 小检查 → 正式实验 → 失败分析”组织。下面保留完整题面命令和公式。


<details>
<summary>参考实现 sac_runner：局部TODO：接通SAC训练循环</summary>

**改哪里：** [assignments/hw3/cs285/scripts/run_hw3_sac.py](assignments/hw3/cs285/scripts/run_hw3_sac.py)。random_steps之后action=...；training_starts之后batch/update_info=...。

<!-- reference:sac_runner -->
```python
# random_steps之后的else分支：
action = agent.get_action(observation)

# training_starts之后：
batch = ptu.from_numpy(replay_buffer.sample(config['batch_size']))
update_info = agent.update(batch['observations'], batch['actions'],
    batch['rewards'], batch['next_observations'], batch['dones'], step)
```

**为什么这样写：** get_action已有no_grad采样逻辑；runner负责从NumPy buffer到tensor，learner只负责更新。原step/insert/reset保持，确保done mask仍排除truncated。

**怎样验证：** sanity环境先查一次update日志，确认finite，再恢复正式预算；不在runner再调用optimizer.step。

</details>

### DQN

阅读 `scripts/run_hw3_dqn.py` → `infrastructure/replay_buffer.py` → `agents/dqn_agent.py` → `env_configs/dqn_basic_config.py` → YAML。注意题面有几处把 `_config.py` 文件名写错。

```bash
cd /home/owl/cs285
python scripts/run_homework.py dqn -- \
  -cfg experiments/dqn/cartpole.yaml --seed 0 --no_gpu
python scripts/run_homework.py dqn -- \
  -cfg experiments/dqn/lunarlander.yaml --seed 1 --no_gpu
python scripts/run_homework.py dqn -- \
  -cfg experiments/dqn/lunarlander_doubleq.yaml --seed 1 --no_gpu
```

LunarLander 两配置都跑题面 1/2/3 种子。复制 cartpole.yaml 到自己的新配置再设 `learning_rate: 0.05`，不要覆盖 baseline。检查配置 base function 是否实际读取你加的键；部分函数带 `**kwargs`，拼错的键可能被保留却不生效，不能以“不报错”证明参数已使用。

Atari 正式命令：

```bash
python scripts/run_homework.py dqn -- -cfg experiments/dqn/mspacman.yaml --seed 1
```

题面参考约 100 万步 1500 分、GPU 约 3 小时/CPU 约 6 小时，是原课程机器的估计，不是当前硬件性能承诺。报告环境版本、预处理、交互计数口径；未装 ROM 时不应把报错归因于 DQN。

必须另做题面末尾的超参数敏感性实验：选一个超参数，默认加至少三个其它取值，共四组；在自己的 `experiments/dqn/hyperparameters/` 下保留四份配置，画同轴曲线并说明选择理由。CartPole 的 0.05 不稳定性例子不能自动替代这项四组实验。Atari 还需把 train_return 与 eval_return 同图，解释探索动作、包装器/奖励处理和评估协议对两者差异的影响。

### SAC

阅读 `scripts/run_hw3_sac.py` → `agents/soft_actor_critic.py` → `networks/mlp_policy.py` / `state_action_value_critic.py` → `infrastructure/distributions.py` → `env_configs/sac_config.py`。

```bash
python scripts/run_homework.py sac -- \
  -cfg experiments/sac/sanity_pendulum.yaml --seed 0 --no_gpu
python scripts/run_homework.py sac -- \
  -cfg experiments/sac/sanity_invertedpendulum_reparametrize.yaml --seed 0
python scripts/run_homework.py sac -- \
  -cfg experiments/sac/halfcheetah_reinforce1.yaml --seed 1
python scripts/run_homework.py sac -- \
  -cfg experiments/sac/halfcheetah_reinforce10.yaml --seed 1
python scripts/run_homework.py sac -- \
  -cfg experiments/sac/halfcheetah_reparametrize.yaml --seed 1
```

题面 `halfcheetah_reinforce_10.yaml` 的下划线是笔误，实际为 `halfcheetah_reinforce10.yaml`。REINFORCE 的 InvertedPendulum 检查使用现有 `sanity_invertedpendulum_reinforce.yaml`；两种 actor 梯度实现均需先在该小任务接近 1000，再做 HalfCheetah 三条曲线。

Hopper 主对比使用 `hopper.yaml`、`hopper_doubleq.yaml`、`hopper_clipq.yaml`，同时画 eval_return 与 q_values。HalfCheetah 对应还有 `halfcheetah_doubleq.yaml`、`halfcheetah_clipq.yaml`。题面一处 `humanoid_sac.yaml` 不存在，实际用 `humanoid.yaml`；选择 Hopper 对比中最好的 Q 更新设置，复制配置并将 total_steps 改为 500000 做截断比较。原配置是 5000000 步，完整行走预算更长。若没有 HW2 Humanoid 日志和课程提供的对照日志，就明确缺少该跨算法数值比较，仍需完成 SAC 曲线，不能虚构 PG 对照。

**验收：** DQN gather 对应实际动作；target 冻结并按周期同步；SAC reparam actor 用 rsample；log_prob 包括 tanh 变换；critic 与 actor loss 区分；多个 critic 的维度为 `[num_critics,B]`。题面附录将 actor 更新误写为温度 loss，正确公式见本节下方。

报告：`study/reports/hw3.md`，分开 DQN/Double DQN 与 SAC 多 critic 的比较，不只交一条最佳曲线。

### 完整性与验收

先离散 DQN 再连续 SAC：小环境的目标/shape/梯度检查通过后，按 2023 源码快照附带的 tex 逐项完成 analysis、DQN 和 SAC 问题。`00_main.tex` 只引用 `01_analysis`、`02_dqn`、`04_sac`；`03_on_policy_ac.tex` 是未引用的遗留文件，也没有对应 runner，不作为本作业任务。Actor-critic 原理仍需通过 L6、HW2 baseline/GAE 和 SAC 掌握。Atari 等重型题面实验推迟时明确标未完成；Humanoid 按题面标明的范围执行，不把训练命令可启动当作通过。

闭卷解释 Double DQN 与 clipped twin-Q 的差异、REINFORCE 与 rsample 的梯度路径、固定温度与自适应温度的区别。用相同真实步数下的多种子回报和 Q 诊断共同支持结论。

理论按 `01_analysis.tex` 的五节逐项完成：max backup 对无偏噪声的影响；N=1、N>1、N→∞ 下 on/off-policy 的表格结论；固定数据量下的方差；函数可表示性是否足以保证收敛；多步 off-policy importance sampling 的逐项概率比。题面虽有只需勾选的题，自学报告仍写出理由或小反例，并说明行为策略支持条件，不能把表格收敛结论直接套到神经网络。

### 公式与梯度核对

DQN target：`y = r + γ(1-terminal) max_a Q_target(s',a)`。

Double DQN：先 `a* = argmax_a Q_online(s',a)`，再 `y = r + γ(1-terminal)Q_target(s',a*)`。选择与评价分开，降低 max 操作在带噪估计下的过估计。

训练只对 `Q_online(s,a_dataset)` 反传，target detach。Replay 打散相关性，target network 减缓目标移动；两者解决的问题不同。检查 replay buffer 中保存的是 `next_obs` 真实末状态，而不是 reset 后的新 episode 起点。

target 更新：硬同步每 C 步复制；软同步 `θ_target ← (1-τ)θ_target + τθ_online`。不要在 target 每次优化时悄悄同步，使设定的周期失效。

Q 尺度估计：持续每步奖励约 r、无限时域 Q 约 `r/(1-γ)`；有限 horizon 或终止会改变尺度。Q 大小与回报必须结合奖励和折扣解释，不能只看绝对值。

熵正则目标最大化 `E[sum γ^t(r_t + α H(π(·|s_t)))]`。常见 clipped twin-Q 版本：

`y = r + γ(1-terminal)[min_i Q_target_i(s',a') - α logπ(a'|s')]`。

`L_Q = mean((Q_i(s,a)-y)²)`。

重参数化 actor：`L_actor = mean(α logπ(aθ|s) - min_i Q_i(s,aθ))`。

在 actor 更新中，critic 参数可以冻结以减少无用梯度，但**不能 no_grad 整个 Q 计算**，因为需要 `∂Q/∂a * ∂a/∂θ`。critic target 则用 no_grad。REINFORCE 型 actor 的 score-function 估计与重参数化的梯度路径不同，不能机械共用 detach 规则。

高斯压缩：`u~N(μ,σ)`，`a=tanh(u)`；对数概率需修正 `logπ_a(a)=logπ_u(u)-sum log(1-tanh(u)²)`。如果再按环境动作范围缩放，还有缩放的 Jacobian 常数。优先读懂本仓库的分布类，避免重复修正。

log_std 要合理限制，计算 log/exp 用稳定形式。采样训练需要 `rsample()` 才能通过动作传回 actor；常规 `sample()` 切断该路径。

这里的 log_std 是常见参数化的说明。2023 HW3 实际使用 `softplus(raw_std)+1e-2`，不是直接输出 log_std；其 `Independent(TransformedDistribution(...TanhTransform...))` 已处理 action 维与 Jacobian。先检查实际 distribution 的 `log_prob` shape，不再手动重复求和或减 Jacobian。

固定 α 是本作业支持的基础配置。自动温度属于另一个优化目标：目标熵与具体参数化的符号必须核对，不把温度 loss 当 actor loss。2023 HW3 附录正存在这一笔误，正文与论文第 5 节更可靠。

<a id="ppo"></a>

## PPO 补充：从 PG 走向可靠的 on-policy 更新

2023 主线的五次作业没有一个完整 PPO 作业。PDF 对 PPO 的强调不能替代实际训练；你应做一个自定补充实验。

**阅读：** L9、TRPO 与 PPO 论文、GAE。参考代码只在自己实现并排查过后阅读 Spinning Up 的 PPO 文件。

1. 从 HW2 复制最小 on-policy runner 到独立 `study/experiments/ppo/`。
2. 采样时固定 old log-prob 和 old value；计算 return/GAE；明确 rollout buffer 用完即弃。
3. 实现概率比、clipped surrogate、value loss、entropy 与 minibatch 多轮更新。
4. CartPole 做普通 PG/PPO 对照；再做一个连续控制环境，学习 Normal 分布与动作边界。
5. 扫描 clip ε、update epochs，记录 approximate KL、clip fraction、entropy、value loss。
6. 解释“clip 并不严格保证 KL 约束”；观察过多 epochs 是否造成策略偏移；如加入 KL early-stop，单独报告。

**产出：** 一份可独立运行的小实现、至少三种设置和三个种子、两环境曲线、一页 TRPO/PPO/SAC 比较。最少能口头回答：数据何时过时？概率比为什么需要旧策略？优势为什么不能跟 actor 一起反传？

### PPO 逐步操作：给自己建立一份可验证的作业

本单元是额外实战练习，没有上游 TODO。使用同一个 cs231n；自己创建 `study/experiments/ppo/`，不要复制任何环境/第三方源码全库。建议只有 `model.py`、`buffer.py`、`train.py`、`check.py`、`plot.py` 五个小文件和自己的配置；这些名字是待创建的学习产物，不是已经提供的脚手架。

<a id="ppo-01"></a>

#### PPO-01：读目标并确定最小范围

先读 L9 的 importance sampling、trust region、surrogate；读 TRPO 的约束形式，再读 PPO 的 clipped objective 和 Algorithm 1。写出 π_old 与 πθ 不同的时间点。第一版只支持单环境 CartPole-v0、CPU、固定horizon rollout；连续动作和并行环境等首版通过后再加。

<a id="ppo-02"></a>

#### PPO-02：先定义模型和 buffer 契约

1. `model.py` 定义 actor distribution 与 scalar V，不复用 HW2 的更新函数；PPO会多次优化同一批数据，必须显式掌控old量。
2. `buffer.py` 保存 obs、原始action、reward、真实next_obs、terminated、truncated/rollout_cut、old_log_prob、old_value。数值都在采集时冻结，除了模型参数，buffer不携带计算图。
3. 每次reset另标episode边界；批量尾部仅因rollout预算切断时bootstrap末value。分别实现bootstrap mask与GAE continuation mask，不复用HW2的粗terminal近似。
4. 写 `finish_rollout` 和 `minibatches`：GAE只算一次，return/adv随后固定；洗牌不打乱同一transition各字段对应。最后不足一个minibatch也应明确保留还是丢弃。

<a id="ppo-03"></a>

#### PPO-03：先用手工数字验证clip再反传

| advantage | ratio | ε=.2 时 surrogate 应取 |
|---|---:|---:|
| +2 | 1.5 | min(3,2.4)=2.4 |
| +2 | .5 | min(1,1.6)=1 |
| -2 | 1.5 | min(-3,-2.4)=-3 |
| -2 | .5 | min(-1,-1.6)=-1.6 |

1. 检查new=old时ratio全1、approx KL约0。clip fraction按 `abs(ratio−1)>ε` 记录；old log_prob不随epoch重算。
2. policy loss取上述surrogate的负均值；value MSE和entropy分别记录；不把总loss下降当成策略改进证据。
3. 使用手工两episode数据验证GAE，改变第二条episode不得影响第一条；时间截断时末value保留，但下一episodeadv不接续。
4. 验证actor只从自己的目标拿梯度，old_value/old_log_prob/adv无梯度；梯度范数有限。V目标可取old_value+adv，固定后不在每轮更新重新估计。

<a id="ppo-04"></a>

#### PPO-04：再建立最短训练闭环

1. 先随机actor采128–256步，保存buffer统计；只做一次minibatch更新，确认参数变化、old字段不变、loss有限。
2. 建议初始实验配置：2048 rollout步、64 minibatch、4 epochs、lr3e-4、γ=.99、λ=.95、clip=.2、value系数.5、entropy系数.01。它们是排错起点，不是官方最优超参数。
3. 先跑几轮记录rollout/评估耗时和步数；评估用独立env和固定策略采样约定。主线和HW2 PG必须统一CartPole版本/horizon。
4. 达到稳定学习后扩展连续任务，先Pendulum再选一个MuJoCo。明确Normal的raw动作、clip或tanh缩放契约；计算old/new概率时必须针对同一个已记录的随机变量。若环境执行clip动作而日志只保留clip后动作，直接代入未截断Normal log_prob会错。
5. 完成连续分布边界检查后才做clip=.1/.2/.3、epochs=1/4/10的单因素对照，各三种子。监控KL/clip fraction/entropy/value error，额外epochs增加计算量，报告walltime。


<details>
<summary>参考实现 ppo_script：完整自建基线：单环境PPO（离散与有界连续动作）</summary>

**改哪里：** `study/experiments/ppo/train.py`（你新建）。新建文件；替代原先五文件建议的单文件首版，不依赖任何作业TODO。

<!-- reference:ppo_script -->
```python
import argparse
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal, Independent
from torch.nn import functional as F
if 'bool8' not in np.__dict__:
    np.bool8 = np.bool_
import gym

def mlp(input_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, 64), nn.Tanh(),
                         nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, output_dim))

class ActorCritic(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.discrete = isinstance(env.action_space, gym.spaces.Discrete)
        dim = env.action_space.n if self.discrete else env.action_space.shape[0]
        self.actor = mlp(env.observation_space.shape[0], dim)
        self.value = mlp(env.observation_space.shape[0], 1)
        if not self.discrete:
            self.logstd = nn.Parameter(torch.zeros(dim))
            self.register_buffer('scale', torch.tensor(
                (env.action_space.high-env.action_space.low)/2, dtype=torch.float32))
            self.register_buffer('bias', torch.tensor(
                (env.action_space.high+env.action_space.low)/2, dtype=torch.float32))
    def distribution(self, obs):
        output = self.actor(obs)
        if self.discrete:
            return Categorical(logits=output)
        return Independent(Normal(output, self.logstd.exp().expand_as(output)), 1)
    def log_prob(self, dist, raw):
        if self.discrete:
            return dist.log_prob(raw.long())
        # 原始u经tanh与scale变成环境动作；使用u避免atanh(±1)。
        correction = (self.scale.log()+2*(math.log(2)-raw-F.softplus(-2*raw))).sum(-1)
        return dist.log_prob(raw)-correction
    def to_env_action(self, raw):
        if self.discrete:
            return int(raw.item())
        return (self.bias+self.scale*raw.tanh()).detach().numpy()
    def entropy(self, dist):
        if self.discrete:
            return dist.entropy()
        return -self.log_prob(dist, dist.rsample())
    @torch.no_grad()
    def act(self, observation):
        obs = torch.as_tensor(observation, dtype=torch.float32)[None]
        dist = self.distribution(obs)
        raw = dist.sample()
        return (self.to_env_action(raw[0]), raw[0].cpu(),
                self.log_prob(dist, raw)[0].item(), self.value(obs)[0, 0].item())

@torch.no_grad()
def collect(env, model, observation, count, gamma=.99, lam=.95):
    rows = []
    for _ in range(count):
        action, raw, old_logp, value = model.act(observation)
        next_ob, reward, done, info = env.step(action)
        terminated = done and not info.get('TimeLimit.truncated', False)
        next_value = model.value(torch.as_tensor(next_ob, dtype=torch.float32)[None])[0,0].item()
        delta = reward+gamma*(not terminated)*next_value-value
        rows.append((np.asarray(observation).copy(), raw, old_logp, value, delta, done))
        observation = env.reset() if done else next_ob
    advantages = np.zeros(count, dtype=np.float32)
    carry = 0.0
    for t in reversed(range(count)):
        # count末尾carry=0，但delta已经含next_value bootstrap。
        carry = rows[t][4]+gamma*lam*(not rows[t][5])*carry
        advantages[t] = carry
    old_values = torch.tensor([r[3] for r in rows], dtype=torch.float32)
    batch = dict(obs=torch.tensor(np.stack([r[0] for r in rows]), dtype=torch.float32),
        raw=torch.stack([r[1] for r in rows]),
        old_logp=torch.tensor([r[2] for r in rows], dtype=torch.float32),
        returns=old_values+torch.from_numpy(advantages),
        advantages=torch.from_numpy((advantages-advantages.mean())/(advantages.std()+1e-8)))
    return observation, batch

def update(model, optimizer, data, epochs=4, minibatch=64, clip=.2):
    logs = []
    for _ in range(epochs):
        for ix in torch.randperm(len(data['obs'])).split(minibatch):
            dist = model.distribution(data['obs'][ix])
            logp = model.log_prob(dist, data['raw'][ix])
            ratio = (logp-data['old_logp'][ix]).exp()
            adv = data['advantages'][ix]
            policy_loss = -torch.minimum(ratio*adv, ratio.clamp(1-clip,1+clip)*adv).mean()
            value_loss = F.mse_loss(model.value(data['obs'][ix]).squeeze(-1), data['returns'][ix])
            entropy = model.entropy(dist).mean()
            loss = policy_loss+.5*value_loss-.01*entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
            with torch.no_grad():
                log_ratio = logp-data['old_logp'][ix]
                kl = ((ratio-1)-log_ratio).mean()  # 非负点估计形式
                fraction = ((ratio-1).abs()>clip).float().mean()
            logs.append([policy_loss.item(),value_loss.item(),entropy.item(),kl.item(),fraction.item()])
    return np.mean(logs, axis=0)

@torch.no_grad()
def evaluate(env, model, episodes=5):
    returns=[]
    for _ in range(episodes):
        obs, done, total=env.reset(), False, 0.
        while not done:
            action, _, _, _=model.act(obs)
            obs, reward, done, info=env.step(action)
            total+=reward
        returns.append(total)
    return float(np.mean(returns))

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--env', default='CartPole-v0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--iterations', type=int, default=20)
    args=parser.parse_args()
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    env, eval_env=gym.make(args.env), gym.make(args.env)
    obs=env.reset(seed=args.seed); eval_env.reset(seed=args.seed+1000)
    model=ActorCritic(env); optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    try:
        for iteration in range(args.iterations):
            obs, data=collect(env,model,obs,2048)
            logs=update(model,optimizer,data)
            print('steps', (iteration+1)*2048, 'eval',evaluate(eval_env,model),
                  'policy/value/entropy/KL/clipfrac', logs, flush=True)
    finally:
        env.close(); eval_env.close()
```

**为什么这样写：** 此首版单文件把动作原始随机变量raw、old_logp、GAE、update与evaluate串起来，便于逐函数阅读；理解后再拆buffer/model/train文件。count末尾的delta包含next_value，adv递推从0开始；done时阻断GAE但只有真终止才阻断TD bootstrap。连续raw保存未压缩Normal样本，new/old logprob对同一raw及同一变换计算；evaluate采用随机策略，报告保持一致。这里打印日志，正式实验再按公共CSV/registry方法保存，绝不声称20轮就保证收敛。首轮检查只collect32步/update1epoch，确认ratio初值1后再正式2048步。

**怎样验证：** 先读懂ActorCritic/collect/update各自数据契约；将四个clip数字例子用torch.minimum核对。用fake env count8、horizon3验证截断；actor/value均更新、old_logp与returns不变。完整脚本创建后用python运行（该文件需你自行创建），不安装新环境。

</details>

<a id="ppo-05"></a>

#### PPO-05：读参考、写结论、迁移验证

先用上述小例子排错，再查 [Spinning Up PPO](sources/github/spinningup/spinup/algos/pytorch/ppo/ppo.py) 的buffer/get、compute_loss_pi、update。列出自己实现与参考的三个差异，判断哪些是实现错误、哪些是约定不同。

最终报告 `study/reports/ppo.md`：两环境PG/PPO同预算图；三种子；clip/epochs消融；一次KL异常的诊断；old-policy冻结证据；连续action契约。最后从空白纸写数据采集→GAE→多轮minibatch→丢弃buffer循环。只做CartPole就把连续任务保留为未完成。

### 公式与实现检查

`ratio = exp(logπ_new(a|s)-logπ_old(a|s))`。

最大化 `mean(min(ratio*Â, clip(ratio,1-ε,1+ε)*Â))`，实现 loss 时加负号。old log_prob 与 Â 在 PPO 多轮更新中固定；如训练过程中重新用 current policy 算“old”，比例会被错误压回 1。

价值损失、熵奖励与策略损失分别记录。approx KL、clip fraction、entropy 能比总 loss 更快发现问题。clip 并非硬 KL 约束，概率比被裁剪也不意味着所有状态的策略变化受控。

<a id="hw4"></a>

## HW4：模型学习、MPC、CEM 与 MBPO

**先读：** L10–12；Neural Dynamics、PETS、MBPO。题面：[assignments/hw4/handout.pdf](assignments/hw4/handout.pdf)，分析题先查 L17。

**本阶段要回答：** 预测误差小为什么控制仍可能差？规划长短、模型不确定性和真实样本效率怎样取舍？

### HW4 逐步操作：先学会预测，再让模型选择动作

**先处理启动前置：** 当前 `assignments/hw4/cs285/agents/soft_actor_critic.py` 只有一行 `raise NotImplementedError(...)`，而 runner 顶层无条件导入它，所以连纯 MPC 的 `--help` 都会被阻止。完成 HW3 后，把**你自己的已验证 SAC learner**迁入该文件，核对与 HW4 网络/ptu 的接口，再检查帮助。这个报错是课程留给你的依赖任务，不是 cs231n 环境失败；本次没有替你复制未完成或参考答案。

路径相对 `assignments/hw4/`。本次在 `model_based_agent.py` 的空 CEM for-loop 加了 `pass`，修复原稿的 IndentationError，使模块能导入；CEM算法仍由你完成。不要把可导入当作已实现。

<a id="hw4-01"></a>

#### HW4-01：分三次读材料，建立文件地图

1. 读 [完整题面](assignments/hw4/handout.pdf) 的Introduction、Analysis、Problem1–6；把各题的图/对照抄成自己的清单。
2. L10读planning、LQR/MPC；L11读学习dynamics、数据聚合、误差；L12读model-based policy learning。先完成下面独立的线性控制桥接实验，再做神经模型。
3. Neural Dynamics论文看normalization与MPC；PETS看ensemble/概率动力学与规划；MBPO看短rollout与模型偏差。区分本作业“确定性模型均值”和论文完整方法，不把同名算法简化版本说成完整复现。
4. 代码按 `run_hw4.py` → `env_configs/mpc_config.py` → `agents/model_based_agent.py` → `infrastructure/replay_buffer.py` → `envs/*::get_reward`。在纸上画real buffer、SAC buffer和预测模型的三角关系。
5. Analysis需要L17/Sampling concentration。先独立推Simulation Lemma的误差传播，再做固定V与数据依赖V的适用条件辨析；不用等待所有训练结束才做理论。

<a id="hw4-02"></a>

#### HW4-02：检查自定义环境与reward契约

```bash
cd /home/owl/cs285
python scripts/env_doctor.py --homework 4
```

doctor只检查导入、随机step和实际shape，不执行未完成的模型。打开obstacles/reacher/cheetah的`get_reward`，核对输入是预测next_obs和action，返回 `(reward,done)`；不要误套另一仓库的 `(s,a)` 约定。采一个真实transition，将其next_obs/action送get_reward并与step回报比较；有状态内含速度/信息的环境先解释该近似接口。

<a id="hw4-03"></a>

#### HW4-03：先实现统计与归一化，做人工数据往返检查

1. `update_statistics`：从obs/action拼接计算各维mean/std，从next_obs−obs计算delta统计；保持buffer/tensor所在device和shape。不要跨batch维平均成一个标量。
2. 处理常量特征：std=0时加ε，检查finite；使用torch.std时固定unbiased/correction约定，单样本尤其避免NaN。题面大批数据正常不代表边界可以不测。
3. 用人工动力学 `next_obs=obs+2*action`（先令O=A=2）造数据；手算一个小批的统计，将normalize→unnormalize往返，误差应接近数值精度。
4. `update(i,...)`：只选择第i个网络，输入normalized [obs,acs]，目标normalized delta，输出维O、MSE标量；共享optimizer持有ensemble参数，但本次梯度只应来自选中模型。
5. `get_dynamics_predictions`：同样normalize输入，网络输出反归一化成delta，再加原obs，返回NumPy `[B,O]`；不要重复加obs、漏std或把delta直接当next_obs。
6. 固定32条人工transition反复拟合一个模型，one-step误差明显下降；检查其它ensemble成员参数没被该次更新改变。再用不同种子/批次拟合成员，避免所有成员始终完全相同。


<details>
<summary>参考实现 mb_model：完整方法：统计、归一化训练、预测反变换</summary>

**改哪里：** [assignments/hw4/cs285/agents/model_based_agent.py](assignments/hw4/cs285/agents/model_based_agent.py)。ModelBasedAgent.update_statistics/update/get_dynamics_predictions 中的...与未定义pred_next_obs。

<!-- reference:mb_model -->
```python
@torch.no_grad()
def update_statistics(self, obs, acs, next_obs):
    obs, acs, next_obs = map(ptu.from_numpy, (obs, acs, next_obs))
    x = torch.cat([obs, acs], dim=-1)
    delta = next_obs - obs
    self.obs_acs_mean.copy_(x.mean(dim=0))
    self.obs_acs_std.copy_(x.std(dim=0, unbiased=False))
    self.obs_delta_mean.copy_(delta.mean(dim=0))
    self.obs_delta_std.copy_(delta.std(dim=0, unbiased=False))

def update(self, i, obs, acs, next_obs):
    obs, acs, next_obs = map(ptu.from_numpy, (obs, acs, next_obs))
    x = (torch.cat([obs, acs], dim=-1)-self.obs_acs_mean)/(self.obs_acs_std+1e-6)
    target = ((next_obs-obs)-self.obs_delta_mean)/(self.obs_delta_std+1e-6)
    prediction = self.dynamics_models[i](x)
    loss = self.loss_fn(prediction, target)
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()
    return ptu.to_numpy(loss)

@torch.no_grad()
def get_dynamics_predictions(self, i, obs, acs):
    obs, acs = map(ptu.from_numpy, (obs, acs))
    x = (torch.cat([obs, acs], dim=-1)-self.obs_acs_mean)/(self.obs_acs_std+1e-6)
    predicted_delta_norm = self.dynamics_models[i](x)
    delta = predicted_delta_norm*(self.obs_delta_std+1e-6)+self.obs_delta_mean
    return ptu.to_numpy(obs+delta)
```

**为什么这样写：** unbiased=False避免单样本std变NaN；copy_保留register_buffer的身份。训练和预测使用完全相同的ε与统计，delta反归一化后加obs。共享optimizer含所有模型，但某次loss只依赖第i个网络，zero_grad后其它模型不应更新。

**怎样验证：** 人工next=obs+2*action检查往返；固定小batch拟合loss下降，未选中模型参数不变；常量特征finite。

</details>

<a id="hw4-04"></a>

#### HW4-04：补runner，先只跑题面Problem1的模型学习

1. iteration0用RandomPolicy采initial_batch_size；之后用actor_agent采batch_size。首次没有拟合好模型前不调用MPC优化。
2. 真实轨迹通过batched_insert进入real replay；每轮重算**当前有效真实数据**的统计。回绕buffer时不能把未填充区间算进均值。
3. 每个训练step给ensemble每个成员独立sample(train_batch_size)，依次调用update(i,...)，再汇总step_losses/all_losses。不要所有模型共用同一批、不要把空loss列表取mean。
4. 用`halfcheetah_0_iter.yaml`跑Problem1；它num_iters=1、eval=0，适合在get_action/CEM没做完前检查拟合。若首次调试需缩预算，只复制debug配置，先不改官方默认。
5. 保存默认loss曲线，另选两个训练超参数值；按题面比较500更新附近loss。再单独按episode切一部分真实数据做held-out误差，统计量只用训练集；题面自带训练loss不等于泛化检查。
6. held-out fixed-input one-step与autoregressive 1/5/10/20步误差分开。后者从预测状态继续滚动，不能每步喂真状态还称多步误差。


<details>
<summary>参考实现 mb_runner：局部TODO：首次随机采集与各ensemble成员独立训练</summary>

**改哪里：** [assignments/hw4/cs285/scripts/run_hw4.py](assignments/hw4/cs285/scripts/run_hw4.py)。trajs/envsteps两处...；train dynamics models处空step_losses循环。

<!-- reference:mb_runner -->
```python
# itr==0 分支：
trajs, envsteps_this_batch = utils.sample_trajectories(
    env, utils.RandomPolicy(env), config['initial_batch_size'], ep_len)
# else分支（上面一段不要放在else）：
trajs, envsteps_this_batch = utils.sample_trajectories(
    env, actor_agent, config['batch_size'], ep_len)

# 每次训练step的 step_losses=[] 之后、all_losses.append(...)之前：
for model_i in range(mb_agent.ensemble_size):
    batch = replay_buffer.sample(config['train_batch_size'])
    loss_i = mb_agent.update(model_i, batch['observations'],
                            batch['actions'], batch['next_observations'])
    step_losses.append(float(loss_i))
```

**为什么这样写：** 两个采集片段分别放入原if/else，不是顺序执行两次。不同成员在循环内sample，所以批次独立。采集后的真实buffer插入与update_statistics原逻辑保留。

**怎样验证：** 检查itr0实际采样数≥initial_batch_size；每step_losses有K个finite标量；len(buffer)增长，原loss曲线不为空。

</details>

<a id="hw4-05"></a>

#### HW4-05：实现action sequence评分，再接random shooting

1. 输入action_sequences `[N,H,A]`，初始obs广播成 `[K,N,O]`。沿H迭代，每次取 `[N,A]`，让第i个模型预测自己的N条rollout。
2. 将next_obs和动作整理成get_reward需要的二维数组，再恢复 `[K,N]`；按模型维对齐动作，不能把同一N序列错配成另一模型的序列。
3. 累加每步reward，最后在K维平均得到 `[N]`，不是在候选维平均。先按题面忽略dones；改成终止惩罚是额外实验，不能不说明改规划目标。
4. 做一个确定性toy模型：`s_next=s+a`、horizon=2、单维动作、两候选 `[+1,+1]` 和 `[−1,−1]`，reward=next_state。起点0时总回报分别3和−3，应该选+1的**第一步**。交换候选顺序结果仍选同一实际动作。
5. 用两个完全相同的toy模型验证ensemble均值不使回报翻倍；用H=1/N=1检查squeeze问题。
6. `get_action` random分支已有采样和argmax框架，完成score后验证输出 `[A]` 且在bounds内；每次真实step之后重新规划，不能开环执行整个序列。
7. 先跑obstacles_1_iter，确认评估回报变化；再跑三环境multi_iter。看real buffer增长、模型loss/评估回报分别记录。MPC每个envstep计算很多模型步，CPU先测候选数和horizon对耗时的影响。


<details>
<summary>参考实现 mb_score：完整方法：逐模型rollout、按候选序列评分</summary>

**改哪里：** [assignments/hw4/cs285/agents/model_based_agent.py](assignments/hw4/cs285/agents/model_based_agent.py)。evaluate_action_sequences 的for acs in ... / next_obs / rewards三个TODO，整方法替换。

<!-- reference:mb_score -->
```python
def evaluate_action_sequences(self, obs, action_sequences):
    n, horizon, action_dim = action_sequences.shape
    assert action_dim == self.ac_dim
    totals = np.zeros((self.ensemble_size, n), dtype=np.float32)
    for i in range(self.ensemble_size):
        states = np.repeat(np.asarray(obs)[None], n, axis=0)
        for t in range(horizon):
            actions = action_sequences[:, t, :]
            next_states = self.get_dynamics_predictions(i, states, actions)
            rewards, _ = self.env.get_reward(next_states, actions)
            rewards = np.asarray(rewards).reshape(n)
            totals[i] += rewards
            states = next_states
    return totals.mean(axis=0)
```

**为什么这样写：** 用清楚的双循环代替难读的[K,N,O]展平：模型维、时间维顺序循环，候选N仍向量化；输出同为[N]。题目按完整horizon累加并忽略预测done，先保持此约定。

**怎样验证：** toy状态s_next=s+a，候选[1,1]/[-1,-1]、reward=s_next，输出[3,-3]；复制同一模型为两成员不翻倍。

</details>

<a id="hw4-06"></a>

#### HW4-06：再实现CEM，验证分布而不只看最终回报

1. 在get_action的cem分支从已有uniform样本评分开始；选num_elites条最高分序列，逐horizon/动作维算均值和std。精英数在1..N内，std有下限。
2. 后续轮从当前均值/std采样，按action_space边界clip，再评分/更新。cem_alpha的平滑新旧权重先在笔记定义，与代码一致；不要把0.1的含义前后颠倒。
3. 每轮记录best/mean score、elite std、clip比例。toy二次代价的最优动作已知，可核对mean是否靠近最优；B/N/H边界都能运行。
4. 最终返回你明确定义的最佳序列首动作或elite mean首动作，并在报告写明；返回整条 `[H,A]` 是接口错误。
5. CEM迭代2/4与random shooting比较时，记录N×H×K×迭代数的近似模型评估量。更多迭代更高回报不自动说明同算力更优。


<details>
<summary>参考实现 mb_cem：完整方法：random shooting与CEM共用评分函数</summary>

**改哪里：** [assignments/hw4/cs285/agents/model_based_agent.py](assignments/hw4/cs285/agents/model_based_agent.py)。get_action 的CEM空for循环；为避免尾部return遗漏，完整替换方法。

<!-- reference:mb_cem -->
```python
def get_action(self, obs):
    low, high = self.env.action_space.low, self.env.action_space.high
    shape = (self.mpc_num_action_sequences, self.mpc_horizon, self.ac_dim)
    sequences = np.random.uniform(low, high, size=shape)
    if self.mpc_strategy == 'random':
        score = self.evaluate_action_sequences(obs, sequences)
        return sequences[score.argmax(), 0]
    assert self.mpc_strategy == 'cem'
    assert self.cem_num_iters >= 1
    assert 1 <= self.cem_num_elites <= self.mpc_num_action_sequences
    alpha = float(self.cem_alpha)  # 本版alpha=旧分布保留比例
    assert 0 <= alpha <= 1
    mean = std = None
    for iteration in range(self.cem_num_iters):
        if iteration > 0:
            sequences = np.clip(np.random.normal(mean, std, size=shape), low, high)
        score = self.evaluate_action_sequences(obs, sequences)
        elite = sequences[np.argsort(score)[-self.cem_num_elites:]]
        new_mean, new_std = elite.mean(axis=0), elite.std(axis=0)
        if mean is None:
            mean, std = new_mean, new_std
        else:
            mean = alpha*mean+(1-alpha)*new_mean
            std = alpha*std+(1-alpha)*new_std
        std = np.maximum(std, 1e-3)
    return np.clip(mean[0], low, high)
```

**为什么这样写：** 第一轮uniform覆盖合法区间，后续Normal向高分精英收缩；std下限避免探索塌到一条序列。alpha的旧/新权重有多种定义，本参考明确旧保留比例，报告不要只写α=.1不解释。最后取elite均值首动作，下一真实状态重新规划；不是执行整个动作序列。

**怎样验证：** 单维二次代价toy应逐步靠近最优动作；K/N/H边界不丢维；返回[A]且合法；iterations=1也有return。

</details>

<a id="hw4-07"></a>

#### HW4-07：迁移SAC并完成MBPO模型rollout

1. 与完成的HW3逐函数diff `agents/soft_actor_critic.py`，只迁移兼容的TODO；先检查actor/distribution/critic签名，不整目录覆盖HW4。
2. `collect_mbpo_rollout`从real buffer的真实状态起步；SAC出动作，各模型预测next_obs后按题目直接平均，env.get_reward计算预测奖励，保存正确的下一状态并递推rollout_len次。
3. 返回各数组leading维必须等于rollout_len；先测1步，再测10步，不跨真实env.step。报告这不是PETS的粒子传播，也不是论文MBPO所有细节。
4. synthetic transition只进SAC buffer；real buffer保持纯真实数据用于dynamics训练和起点采样。真实数据也进SAC buffer。测试加10条synthetic后real buffer长度不变。
5. **现有run_hw4.py传给SAC update的是NumPy batch**，而HW3 learner接tensor；补runner时在这里也做 `ptu.from_numpy(batch)`，不要只复制learner后期待自动转换。
6. 用同一基础配置设rollout_len=0/1/10，独立命名。rollout0时不得进入synthetic采样分支；1和10实际插入量分别核对。原SAC YAML重复定义batch_size，PyYAML默认后值1500生效；自己复制时只保留一个键，先打印resolved配置再跑。
7. target同步step需要明确是局部每轮的i还是全局优化计数。若统一成全局计数，用同样规则跑三组；否则写出starter的原约定，不能三组混用。


<details>
<summary>参考实现 mb_rollout：完整函数：仅模型交互，不调用真实env.step</summary>

**改哪里：** [assignments/hw4/cs285/scripts/run_hw4.py](assignments/hw4/cs285/scripts/run_hw4.py)。collect_mbpo_rollout 中TODO与未定义ac/rew/next_ob，整函数替换。

<!-- reference:mb_rollout -->
```python
def collect_mbpo_rollout(env, mb_agent, sac_agent, ob, rollout_len=1):
    rows = []
    for _ in range(rollout_len):
        ac = sac_agent.get_action(np.asarray(ob))
        predictions = [mb_agent.get_dynamics_predictions(i, np.asarray(ob)[None],
                        np.asarray(ac)[None])[0]
                       for i in range(mb_agent.ensemble_size)]
        next_ob = np.mean(predictions, axis=0)
        reward, _ = env.get_reward(next_ob[None], np.asarray(ac)[None])
        rows.append((np.asarray(ob).copy(), np.asarray(ac).copy(),
                     float(np.asarray(reward).reshape(-1)[0]), next_ob.copy(), False))
        ob = next_ob
    keys = ['observation', 'action', 'reward', 'next_observation', 'done']
    return {key: np.asarray([row[j] for row in rows], dtype=np.float32)
            for j, key in enumerate(keys)}
```

**为什么这样写：** 这就是题目指定的“各模型下一状态直接均值”简化，不冒充完整MBPO模型抽样。done=False保留starter约定；rollout_len=0由runner门槛跳过，不调用此函数。synthetic只进入SAC buffer。

**怎样验证：** 用toy模型rollout1/10，结果数组长度1/10；给env.step改成主动抛异常，也应能采模型rollout证明没用真实交互。

</details>


<details>
<summary>参考实现 mb_sac_tensor：局部修正：SAC batch转换与全局计数</summary>

**改哪里：** [assignments/hw4/cs285/scripts/run_hw4.py](assignments/hw4/cs285/scripts/run_hw4.py)。进入外层itr循环之前新增sac_updates；原batch=sac_replay_buffer.sample之后转换，替换sac_agent.update最后的i。

<!-- reference:mb_sac_tensor -->
```python
# 外层 for itr ... 之前新增（只初始化一次）：
sac_updates = 0

# SAC训练小循环中替换原batch/update调用：
batch = ptu.from_numpy(sac_replay_buffer.sample(sac_config['batch_size']))
sac_agent.update(batch['observations'], batch['actions'], batch['rewards'],
                 batch['next_observations'], batch['dones'], sac_updates)
sac_updates += 1
```

**为什么这样写：** 迁入HW3完成的SAC类后，接口要求tensor；原runner传NumPy会在网络处失败。全局计数不随itr归零，让target同步周期含义固定；三种rollout组用同一计数规则。

**怎样验证：** rollout0与1两组都打印batch tensor dtype；跨两轮itr计数持续递增；确认只加载自己的SAC实现，不是复制未实现TODO。

</details>

<a id="hw4-08"></a>

#### HW4-08：按Problem1–6核对证据

保留默认+两种训练曲线；单轮obstacles；三环境多轮；Reacher默认+三个因素升降共7组；CEM2/4；MBPO0/1/10。每个实验独立配置、相同真实数据预算、三种子主比较和walltime。报告同时含one-step/multi-step误差、控制回报、规划预算、理论题。遇到“loss下降但回报恶化”先查反归一化/reward/rollout分布，再增加训练规模。

### 实现入口

新补充题面已与当前 agent/YAML/runner 对齐，直接按它执行；分析部分与代码部分都必须完成。

1. `agents/model_based_agent.py` 的 `update_statistics/update/get_dynamics_predictions`。
2. `evaluate_action_sequences/get_action` 的 random shooting 与 CEM。
3. `scripts/run_hw4.py` 的真实采样、模型训练和 MBPO 模型 rollout。
4. `env_configs/mpc_config.py` 与 `experiments/mpc/*.yaml`。
5. 从已完成 HW3 迁移必要的 SAC 实现时逐函数比较；HW4 并不会自动引用 HW3 的工作文件。

### 先补齐 L10–12 的控制与模型学习原理

在 `study/experiments/linear_control.py` 做一个二维位置/速度系统，先不训练神经网络：

1. 定义已知线性动力学 `x_next=A x+B u`，有限 horizon 的二次代价 `sum(xᵀQx+uᵀRu)+x_TᵀQ_f x_T`，设 Q/Q_f 半正定、R 正定。对照 L10 手推动态规划：值函数保持二次型，Riccati 逆序递推，最优动作 `u=-K_t x`。
2. 用直接优化整条动作序列的解核对 Riccati 的总代价。先在无噪声、无动作限制下验证，再加入动作 clip，解释为何这已改变原 LQR 的最优性条件。
3. 对照课件的局部线性化、二次近似和迭代 LQR：全局线性系统的精确解，与非线性系统局部优化的假设有什么区别？MPC 为什么每步只执行第一个动作？
4. 对真实 A/B 人为加入小偏差，比较 open-loop 计划和闭环重规划；改变 horizon，观察模型误差累积。把模型预测误差与控制代价分别画图。
5. 阅读 L12，对照“通过可微模型反传策略梯度”和“模型生成样本训练 model-free learner”。写出链式梯度路径及长 rollout 的误差/不稳定来源；说明 PETS 的模型不确定性与 HW4 确定性 ensemble 的差别。

将推导与图放进 HW4 报告。LQR 是理解控制的最小练习，不能把它当成完成了非线性 iLQR 或完整 PETS。

#### 线性控制桥接的具体检查点

在上面建议的 `linear_control.py` 中先固定 `A=[[1,.1],[0,1]]`、`B=[[0],[.1]]`、Q=I、R=[[.1]]、Q_f=I、horizon20、x0=[1,0]。不设置动作clip的首版能与无约束优化精确比较。

1. 先只写dynamics与rollout：零动作下位置保持1、速度0；给一拍动作1，下个速度增加.1。保证列向量和批次维不相互broadcast。
2. 逆序实现Riccati，P_T=Q_f，`K_t=solve(R+BᵀP_next B, BᵀP_next A)`，`P_t=Q+AᵀP_next A−AᵀP_next B K_t`。每步检查P对称、finite，优先solve而非显式inverse。
3. 正序执行u=−K_t x，累计stage cost与terminal cost；检查总代价约等于`x0ᵀP_0x0`。比较零动作代价，控制不应更差。
4. 用SciPy对20维动作序列做直接数值优化，检查最优代价与Riccati一致（例如相对误差1e-4量级，注明优化容差）；若不符先查末端cost、索引与二次项系数。
5. 然后才加动作clip或A/B扰动，画状态/动作/累计代价与horizon变化；说明这些变体已不满足首版全部最优性假设。把结果归入HW4报告而非另造重复文档。


<details>
<summary>参考实现 lqr：完整独立实验：Riccati与直接优化相互核对</summary>

**改哪里：** `study/experiments/linear_control.py`（你新建）。新建文件；无官方TODO，按HW4控制桥接步骤逐函数实现。

<!-- reference:lqr -->
```python
import numpy as np
from scipy.optimize import minimize
A=np.array([[1.,.1],[0.,1.]])
B=np.array([[0.],[.1]])
Q=np.eye(2); R=np.array([[.1]]); Qf=np.eye(2); H=20
x0=np.array([1.,0.])
P=Qf.copy(); gains=[]
for _ in reversed(range(H)):
    K=np.linalg.solve(R+B.T@P@B, B.T@P@A)
    gains.append(K)
    P=Q+A.T@P@A-A.T@P@B@K
    np.testing.assert_allclose(P,P.T,atol=1e-10)
gains=list(reversed(gains))

def cost(actions):
    x=x0.copy(); total=0.
    for u in np.asarray(actions).reshape(H,1):
        total+=float(x@Q@x+u@R@u)
        x=A@x+B@u
    return total+float(x@Qf@x)
x=x0.copy(); actions=[]
for K in gains:
    u=-K@x
    actions.append(u)
    x=A@x+B@u
lqr_cost=cost(actions)
reference=minimize(cost,np.zeros(H),method='BFGS',options={'gtol':1e-7})
np.testing.assert_allclose(lqr_cost,x0@P@x0,rtol=1e-6)
np.testing.assert_allclose(lqr_cost,reference.fun,rtol=1e-4)
print('LQR/直接优化/零动作代价:',lqr_cost,reference.fun,cost(np.zeros(H)))
```

**为什么这样写：** 反向递推解未来代价，正向用K_t控制；末P就是P0。两种计算路径都验证代价，避免只看轨迹漂亮。初版无噪声/无bounds，clip变体需另做，不能宣称仍精确最优。

**怎样验证：** 先核对零动作动力学，再比三个cost；下一步将A[0,1]从.1扰动为.12，保持控制模型不变比较MPC重新规划。

</details>

### 运行顺序

```bash
cd /home/owl/cs285
python scripts/run_homework.py hw4 -- \
  -cfg experiments/mpc/halfcheetah_0_iter.yaml --seed 0
python scripts/run_homework.py hw4 -- \
  -cfg experiments/mpc/obstacles_1_iter.yaml --seed 0 --no_gpu
python scripts/run_homework.py hw4 -- \
  -cfg experiments/mpc/obstacles_multi_iter.yaml --seed 0 --no_gpu
python scripts/run_homework.py hw4 -- \
  -cfg experiments/mpc/reacher_multi_iter.yaml --seed 0
python scripts/run_homework.py hw4 -- \
  -cfg experiments/mpc/halfcheetah_multi_iter.yaml --seed 0
python scripts/run_homework.py hw4 -- \
  -cfg experiments/mpc/halfcheetah_cem.yaml --seed 0
python scripts/run_homework.py hw4 -- \
  -cfg experiments/mpc/halfcheetah_mbpo.yaml \
  --sac_config_file experiments/sac/halfcheetah_clipq.yaml --seed 0
```

第一步 `0_iter` 配置实际 `num_iters: 1`、`num_eval_trajectories: 0`，适合模型拟合检查，不能把文件名理解成完全不训练。Reacher 消融基于 `reacher_ablation.yaml` 复制文件，分别改 `mpc_horizon`、`mpc_num_action_sequences`、`ensemble_size`。

| 问题 | 至少保存什么 |
|---|---|
| 模型拟合对不对 | held-out one-step 误差，预测与真值图 |
| 模型滚动会不会漂移 | 1/5/10/20 步误差 |
| 在线重收集是否有效 | 单批数据 vs 多轮采样学习曲线 |
| 规划超参数怎样影响性能 | horizon/候选数/ensemble 的单因素消融 |
| CEM 是否更好 | 同真实步数和接近规划计算预算的对照 |
| MBPO 是否节省真实交互 | SAC 与 MBPO 按真实环境步数对比，另报模型步数 |

报告：`study/reports/hw4.md`。自定义环境 `get_reward` 接受预测 next_obs，必须遵守本代码约定。

### 按完整题面逐项交付

| 题目 | 必须完成 | 题面参考信号（不是保证） |
|---|---|---|
| Analysis 2.1–2.2 | Alternative Simulation Lemma；逐项判断 Hoeffding/union bound 的条件，特别是 V 是否依赖同批样本 | 不能对数据依赖的拟合 V 机械套固定 V 的独立性论证 |
| Problem 1 | 默认 + 两种 dynamics 训练超参数，共 3 条拟合曲线 | 默认 loss 在 500 次更新附近低于 0.2 |
| Problem 2 | obstacles 单轮 MPC，报告 eval_return | 大于 -70 |
| Problem 3 | obstacles/reacher/cheetah 多轮数据聚合 | 分别约 -25~-20 / -300~-250 / 250~350 |
| Problem 4 | Reacher 默认 + 每个超参数升/降，共 7 组 | ensemble、候选数、horizon 分开作图 |
| Problem 5 | random shooting 与 CEM；CEM iterations=2/4 | cheetah CEM 约 800+；说明计算开销 |
| Problem 6 | 同一 SAC 基础上模型 rollout length=0/1/10 | 0=model-free，1=Dyna-style，10=此题 MBPO；10 步约 700+ |

注意 `experiments/sac/halfcheetah_clipq.yaml` 默认 `mbpo_rollout_length: 0`，只运行上面的 MBPO 命令**仍是 model-free baseline**。为三组分别复制 SAC YAML，设 0/1/10，更新 exp_name 并让 `--sac_config_file` 指向对应副本；不能只看 MPC 配置文件名。

**出关：** 模型训练、归一化、reward 接口、小批次规划检查全部过；解释 horizon 增长的利弊、预测好不等于控制好；三类 rollout 的真实/模型/梯度步独立计数。题面参考回报未达时如实分析，不挑单种子补数字。

### 公式与梯度核对

归一化输入 `x=[s,a]`，输出学习 `Δs=s'-s`：

`x_norm=(x-μ_x)/(σ_x+ε)`，`delta_norm=(Δs-μ_delta)/(σ_delta+ε)`。

预测时恢复 `s'=s + predicted_delta_norm*(σ_delta+ε)+μ_delta`。训练与推断必须完全对应。数据统计只基于训练数据；留出集用来验证泛化，不能反复调到测试集上。

Random shooting：抽 N 个长 H 的候选序列 → 每个 ensemble model 计算回报 → 按 model 维求均值 → 选最佳序列 → **只执行第一步** → 新观测后重规划。

CEM：用当前采样分布生成序列 → 选精英 → 更新分布均值/方差 → 重复若干次。精英数、平滑系数与动作范围决定稳定性。相同 N 但更多 CEM 轮数意味着更多规划计算，比较时应报告。

MBPO：真实数据训练 dynamics；从真实 buffer 状态启动短模型 rollout；真实/模型数据训练 SAC。长模型 rollout 容易利用模型错误。模型交互不是免费“真实样本”，横轴必须清楚分开。

<a id="hw5"></a>

## HW5：探索、离线 RL 与在线微调

**先读：** L13–16；RND/CQL/AWAC/IQL/Offline RL Tutorial。题面：[assignments/hw5/handout.pdf](assignments/hw5/handout.pdf)。

**本阶段要回答：** 探索数据质量和 OOD 估计如何共同决定策略效果？离线训练是否真正固定了数据？

### HW5 逐步操作：先把数据管住，再比较离线算法

路径相对 `assignments/hw5/`。Pointmass无需MuJoCo/Box2D；现有环境加Gym、tensorboardX即可进入本作业。不要为了它重复安装所有历史requirements，也不要先下载D4RL。

<a id="hw5-01"></a>

#### HW5-01：阅读与入口，先认识这份代码的实际简化

1. 题面先读Coding/Environments，再读Exploration、Offline、Finetune，列出各节产物；Analysis留独立纸笔时间。
2. [L13–14](sources/slides/lec-13.pdf)对照RND的固定target/predictor；[L15–16](sources/slides/lec-15.pdf)对照离线分布偏移。依次读RND、CQL、AWAC、IQL算法框，每读一篇就回代码找对应loss，不先读完所有附录。
3. 文件顺序：`envs/pointmass.py` → `env_configs/__init__.py`与YAML → `agents/random_agent.py` → `scripts/run_hw5_explore.py` → `infrastructure/replay_buffer.py` → `run_hw5_offline.py` → 四个learner → `run_hw5_finetune.py`。
4. 实际动作是Discrete(5)，obs是归一化二维位置；不是二维连续动作。环境里ac_dim=2等旧属性不应覆盖真正的action_space.n。
5. 原RND说明讲过两个critic，但**当前starter只有继承的一个DQN critic**，按给它的奖励学习探索。不要凭PDF扩写不存在的exploitation critic；离线阶段再用保存的真实奖励学习任务。
6. 初始环境检查：

```bash
cd /home/owl/cs285
python scripts/env_doctor.py --homework 5
```

检查三难度reset/step、坐标范围、reward、终止条件；用固定合法动作短跑，确认step不是把动作索引当连续向量。Pointmass reset(seed=0)里`if seed`不会触发seed，需显式设置NumPy/action_space seed，别依赖这个条件。

<a id="hw5-02"></a>

#### HW5-02：先实现随机策略和最小数据集

1. `RandomAgent.get_action`只在0..num_actions−1间均匀取Python整数；做1000次采样看动作覆盖，不要求每个桶精确相等。
2. 在HW5工作目录创建datasets与exploration_visualization。启动器自动cd，可在仓库根用明确路径建目录。
3. 复制easy_random配置为自己的debug版：total_steps=200、dataset_name独立、exp_name独立，输出目录也用debug子目录。先跑采集，不用任何未实现DQN loss。
4. 读取生成pkl（保存对象是ReplayBuffer，不是list），检查len、size、capacity、observations/actions/rewards/next_observations/dones。只用 `[:len(dataset)]` 的有效区间，未填充np.empty部分不是数据。
5. 检查actions均在0..4、obs维2且finite、reward保留真实值，随机探索没有外在奖励学习不表示磁盘数据reward应该被置零。
6. 保存dataset SHA256、实际N、采集seed、环境difficulty、配置和覆盖图。复制配置后明确dataset_name如何被offline引用，先不要用easy数据训练hard。


<details>
<summary>参考实现 hw5_random：完整方法：返回离散动作索引</summary>

**改哪里：** [assignments/hw5/cs285/agents/random_agent.py](assignments/hw5/cs285/agents/random_agent.py)。RandomAgent.get_action 的 return ...。

<!-- reference:hw5_random -->
```python
def get_action(self, *args, **kwargs):
    return int(np.random.randint(self.num_actions))
```

**为什么这样写：** 这里只需要合法整数，不需要网络/optimizer；不要返回二维连续向量。

**怎样验证：** 1000次动作均位于0..4；update原来就是no-op，保留。

</details>

<a id="hw5-03"></a>

#### HW5-03：从HW3迁移DQN，先验证接口变更

1. `agents/dqn_agent.py::get_action/update`迁移HW3逻辑；本作业将loss计算拆为`compute_critic_loss`，不能整文件覆盖成HW3版。
2. `compute_critic_loss`返回 `(loss,metrics,variables)`，其中variables必须包含当前online `[B,A]` 的qa_values与实际数据动作 `[B]` 的q_values，CQL会用它继续反传。别在这儿detach两个变量。
3. 复用HW3的普通/Double精确target、done mask、gather、硬同步检查；再验证`update_critic`已有optimizer/scheduler逻辑，不能额外更新两次。
4. 用固定buffer做一次offline DQN update，确认len和SHA不变，parameters改变且指标finite。离线runner只dataset.sample，不调用env.step采训练数据；评估与训练分开。
5. easy随机数据上的回报低可以是覆盖不足，不等同于算法代码错误；先检查loss/target小例子。


<details>
<summary>参考实现 hw5_dqn：完整方法：复用DQN计算，但返回可导中间量</summary>

**改哪里：** [assignments/hw5/cs285/agents/dqn_agent.py](assignments/hw5/cs285/agents/dqn_agent.py)。compute_critic_loss中的raise/省略块；get_action/update采用HW3参考（HW5默认epsilon=0）。

<!-- reference:hw5_dqn -->
```python
def compute_critic_loss(self, obs, action, reward, next_obs, done):
    with torch.no_grad():
        next_qa = self.target_critic(next_obs)
        selecting_qa = self.critic(next_obs) if self.use_double_q else next_qa
        next_action = selecting_qa.argmax(dim=-1)
        next_q = next_qa.gather(1, next_action[:, None]).squeeze(1)
        target = reward+self.discount*(1.0-done.float())*next_q
    qa = self.critic(obs)
    q = qa.gather(1, action.long()[:, None]).squeeze(1)
    assert q.shape == target.shape
    loss = self.critic_loss(q, target)
    return (loss, dict(critic_loss=loss.item(), q_values=q.mean().item(),
                      target_values=target.mean().item()),
            dict(qa_values=qa, q_values=q))

def update(self, obs, action, reward, next_obs, done, step):
    stats = self.update_critic(obs, action, reward, next_obs, done)
    if step % self.target_update_period == 0:
        self.update_target_critic()
    return stats
```

**为什么这样写：** 此处只算loss，不step优化器，原update_critic负责反传/优化；CQL继承并修改这个loss。所以variables里的qa/q不能detach，metrics里的item才是纯日志。get_action用前面HW3完整参考，并把函数默认epsilon改为0.0，删除原raise。

**怎样验证：** 同参数同batch下，HW3/HW5 DQN目标一致；variables.qa_values.requires_grad为True；单次update只step一次。

</details>

<a id="hw5-04"></a>

#### HW5-04：实现RND，先固定观测批次验证

1. `RNDAgent.__init__`已将rnd_target_net随机初始化并冻结。保存target state_dict摘要、predictor摘要；一次更新后只有predictor改变。
2. `update_rnd`输入obs，计算target与predictor输出误差，并只更新rnd_optimizer。选择L2 norm或squared-L2要与bonus/可视化对齐，按题面和代码shape确定；不要只因为论文常用平方就把已有heatmap的量纲混用。
3. 固定32个位置反复训练，误差下降；另一组未见位置误差不要求精确大于全部训练样本，但应检查整体分布。target不重新采样、不开dropout随机化。
4. `update`在no_grad下算逐样本bonus `[B]`，结合rnd_weight修改**传给探索Q的奖励**；这里采集runner默认把外在reward乘0。写清用obs还是next_obs：论文描述next-state novelty，当前starter的predictor更新调用observations，若改为next_observations需一致改训练/bonus并记录，而非两处用不同变量却不解释。
5. 先取一个batch记录raw error均值/std、bonus均值、TD target尺度，必要时明确归一化公式和running stats；不在最后一维全部sum把batch也消掉。
6. 先easy debug跑通，查看访问轨迹和RND error热图；再按正式easy/medium/hard配置采集。比较random/RND使用相同transition数，种子/数据名各自独立，不只展示一张好看的热图。
7. **代码现有问题：** explore runner评估也复用训练env，会reset环境却留下旧observation。应创建独立eval_env，并把评估轨迹限制在其中；finetune同样修。否则下次插入的transition可能是旧observation配新episode的next_observation，这是数据错误而非RL噪声。
8. RND图只用于诊断，墙内高误差不表示“应当探索墙内”；覆盖图核对可达区域。关闭不必要的高频图，及时`plt.close(fig)`，避免长跑攒图内存。


<details>
<summary>参考实现 rnd：完整方法：下一状态新颖度，predictor与bonus对齐</summary>

**改哪里：** [assignments/hw5/cs285/agents/rnd_agent.py](assignments/hw5/cs285/agents/rnd_agent.py)。RNDAgent.update_rnd和update，整方法替换；target初始化/冻结保持。

<!-- reference:rnd -->
```python
def update_rnd(self, obs):
    with torch.no_grad():
        target = self.rnd_target_net(obs)
    prediction = self.rnd_net(obs)
    loss = (prediction-target).square().mean()
    self.rnd_optimizer.zero_grad()
    loss.backward()
    self.rnd_optimizer.step()
    return loss.item()

def update(self, observations, actions, rewards, next_observations, dones, step):
    with torch.no_grad():
        error = (self.rnd_net(next_observations)-
                 self.rnd_target_net(next_observations)).norm(dim=-1)
        assert error.shape == rewards.shape
        bonus_rewards = rewards+self.rnd_weight*error
    metrics = super().update(observations, actions, bonus_rewards,
                             next_observations, dones, step)
    metrics['rnd_loss'] = self.update_rnd(next_observations)
    metrics['rnd_bonus_mean'] = error.mean().item()
    return metrics
```

**为什么这样写：** 本参考把predictor训练和bonus都统一到next_observations，修正starter原先更新observations的不一致。训练用均方误差、bonus用L2 norm，与现有heatmap的L2量一致；日志明确两者不同量纲。本版先用raw bonus与rnd_weight缩放，没有偷偷使用batch归一化；若扫描发现尺度失衡，再新增有状态running normalization并做独立消融。runner默认传零外在reward只是训练输入，磁盘buffer仍保留真实reward。

**怎样验证：** 固定next_obs重复update_rnd时误差下降，target哈希不变；rewards原tensor不被原地修改；bonus shape为[B]。

</details>


<details>
<summary>参考实现 hw5_eval：局部修正：采集与评估用不同环境，避免transition串错</summary>

**改哪里：** [assignments/hw5/cs285/scripts/run_hw5_explore.py](assignments/hw5/cs285/scripts/run_hw5_explore.py)。env构造后新增eval_env；Evaluate块把env实参改eval_env；脚本正常结束时关闭两环境。

<!-- reference:hw5_eval -->
```python
# env = config['make_env']() 之后新增：
eval_env = config['make_env']()

# Evaluate块中的采样调用替换为：
trajectories = utils.sample_n_trajectories(
    eval_env, agent, args.num_eval_trajectories, ep_len)

# 每次绘图：先保留figure，再写日志，然后关闭（替换原嵌套调用）：
fig = visualize(env.unwrapped, agent, np.stack(recent_observations))
logger.log_figure(fig, 'exploration_trajectories', step, 'eval')
import matplotlib.pyplot as plt
plt.close(fig)
recent_observations = []
# 完成最终dataset和heatmap保存后再 env.close(); eval_env.close()。
```

**为什么这样写：** 每段按所标位置替换，不把评估采样挪到初始化处。原utils.sample_trajectory还会env.close()；Pointmass非视频路径可重reset，但更稳妥是移除逐轨迹close并在拥有环境的runner末尾关闭，见公共生命周期参考。关闭图不改变训练状态。

**怎样验证：** 在evaluate前后读取训练env的状态/observation，应不变；10步采集数据的每条next_ob可追溯对应实际step。

</details>

<a id="hw5-05"></a>

#### HW5-05：实现CQL，先让α=0退回同一DQN

1. 调用super.compute_critic_loss取得TD loss和**可导**qa_values/q_values；计算离散正则，不重新取target Q冒充online Q。
2. 若cql_temperature=1，正则为batch平均 `logsumexp_a(Q)−Q_data`。其它温度用一致的 `T*logsumexp(Q/T)−Q_data` 定义，并记录；α与温度不是同一个开关。
3. 精确例子：所有动作Q都=0、动作数5、T=1，正则应为log5；把数据动作的Q从0提高，其余固定，正则应下降。用稳定logsumexp，不手写exp后再log。
4. α=0时，在相同初始参数、batch、target、optimizer状态下，CQL与DQN的loss和一步更新应一致。随机初始化不同的两次训练不能用于这个严格检查。
5. 同一个冻结medium数据跑DQN/CQL与α=0/.1/1/10；画Q与回报，保存每次数据SHA和梯度步。看保守性与性能的取舍，不以“Q越低越好”作为验收。
6. 日志要区分TD loss、CQL penalty、total loss；super返回的critic_loss原本可能只代表TD部分，自己增加明确键，不能让图名与实际量不符。


<details>
<summary>参考实现 cql：完整方法：保留TD梯度，加上稳定logsumexp</summary>

**改哪里：** [assignments/hw5/cs285/agents/cql_agent.py](assignments/hw5/cs285/agents/cql_agent.py)。CQLAgent.compute_critic_loss 的 loss=loss+...，整方法替换。

<!-- reference:cql -->
```python
def compute_critic_loss(self, obs, action, reward, next_obs, done):
    td_loss, metrics, variables = super().compute_critic_loss(
        obs, action, reward, next_obs, done)
    temperature = self.cql_temperature
    assert temperature > 0
    qa, q_data = variables['qa_values'], variables['q_values']
    penalty = (temperature*torch.logsumexp(qa/temperature, dim=-1)-q_data).mean()
    loss = td_loss+self.cql_alpha*penalty
    metrics.update(td_loss=td_loss.item(), cql_penalty=penalty.item(),
                   total_critic_loss=loss.item())
    return loss, metrics, variables
```

**为什么这样写：** 在动作维logsumexp拉低未被数据支持的Q，减去q_data避免把所有动作同等压低；它不是额外一轮optimizer。temperature负责softmax尺度，alpha负责正则强度。

**怎样验证：** 所有Q=0、5动作、T=1，penalty=log5；alpha0时同初始参数一步更新与DQN一致。

</details>

<a id="hw5-06"></a>

#### HW5-06：实现AWAC的critic、advantage和加权actor

1. `AWACAgent.compute_critic_loss`：Categorical action概率与target Q对所有离散动作求精确期望 `[B]`，TD target用reward与done mask；不是DQN argmax备份。
2. `compute_advantage`：取数据动作Q减当前策略下动作Q期望。若policy在五动作上uniform、Q=[0,1,2,3,4]，数据动作4的adv=2，动作0的adv=−2。
3. `update_actor`：Categorical log_prob(data action)×detach后的指数adv权重，取负均值；权重先用temperature约定检查，推荐明确其对应论文λ并记录上限/稳定化。
4. 固定Q与正/负adv检查概率移动方向；adv全0时权重全1，应退化普通BC。actor梯度不更新Q；critic梯度不更新actor。
5. **现有类继承缺口：** AWAC未重写get_action，继承DQN会按Q argmax评估，而非actor。为AWAC/IQL补actor的采样或argmax动作接口，并声明评估方式；否则你画的是critic greedy策略，无法证明加权actor学会了。
6. **变量缺口：** AWAC的compute_critic_loss返回variables引用qa_values，但原稿TODO区没给出完整定义；补loss时也给出正确online `[B,A]` qa_values，避免末尾NameError。
7. 使用hard同数据CQL/AWAC/IQL正式配置，AWAC exp_name原误为dqn，复制后修名；medium配置需自己从hard同步改环境/数据名。还要看resolved log_name：AWAC config会重写log_name，若同秒并发不同seed要额外加seed避免日志目录碰撞。


<details>
<summary>参考实现 awac：完整方法：精确动作期望、优势与actor更新</summary>

**改哪里：** [assignments/hw5/cs285/agents/awac_agent.py](assignments/hw5/cs285/agents/awac_agent.py)。AWACAgent.compute_critic_loss/compute_advantage/update_actor全部TODO；新增get_action；模块顶部补 import numpy as np 和 from cs285.infrastructure import pytorch_util as ptu。

<!-- reference:awac -->
```python
def compute_critic_loss(self, observations, actions, rewards, next_observations, dones):
    with torch.no_grad():
        next_dist = self.actor(next_observations)
        next_qa = self.target_critic(next_observations)
        next_q = (next_dist.probs*next_qa).sum(dim=-1)
        target = rewards+self.discount*(1.0-dones.float())*next_q
    qa = self.critic(observations)
    q = qa.gather(1, actions.long()[:, None]).squeeze(1)
    assert q.shape == target.shape
    loss = self.critic_loss(q, target)
    return (loss, dict(critic_loss=loss.item(), q_values=q.mean().item(),
                      target_values=target.mean().item()),
            dict(qa_values=qa, q_values=q))

@torch.no_grad()
def compute_advantage(self, observations, actions, action_dist=None):
    dist = self.actor(observations) if action_dist is None else action_dist
    qa = self.critic(observations)
    q_data = qa.gather(1, actions.long()[:, None]).squeeze(1)
    value = (dist.probs*qa).sum(dim=-1)
    return q_data-value

def update_actor(self, observations, actions):
    assert self.temperature > 0
    dist = self.actor(observations)
    with torch.no_grad():
        advantage = self.compute_advantage(observations, actions, dist)
        # temperature在此对应论文lambda；上限20防数值溢出，须记入协议。
        weight = torch.exp(torch.clamp(advantage/self.temperature, max=20.0))
    loss = -(dist.log_prob(actions.long())*weight).mean()
    self.actor_optimizer.zero_grad()
    loss.backward()
    self.actor_optimizer.step()
    return loss.item()

@torch.no_grad()
def get_action(self, observation, epsilon=0.0):
    if np.random.random() < epsilon:
        return int(np.random.randint(self.num_actions))
    obs = ptu.from_numpy(np.asarray(observation, dtype=np.float32))[None]
    return int(self.actor(obs).sample().item())
```

**为什么这样写：** 离散动作空间可枚举，所以用probs乘Q精确求期望，少一层采样噪声。actor是加权BC，只对数据动作log_prob求导；Q和adv不反传。get_action新增后IQL也继承它，评估终于测的是所学actor；epsilon由online runner控制，offline默认0仍是随机actor采样，不是Q greedy。clamp会改变极端优势权重，必须如实记录，不声称精确未截断AWAC。

**怎样验证：** uniform probs、Q=[0,1,2,3,4]，a4优势2/a0优势-2；adv全0时权重1；actor更新不改critic参数；动作来自actor。

</details>

<a id="hw5-07"></a>

#### HW5-07：再实现IQL，先检查expectile符号

1. `iql_expectile_loss(expectile,vs,target_qs)`令u=target_qs−vs。τ=.7、u=[+2,−2]时，逐项loss=[2.8,1.2]，mean=2；τ=.5时为0.5×MSE，注意这个固定比例不等于无系数MSE数值相等。
2. `update_v`用固定target Q(s,a_dataset)拟合expectile V；输出网络可能为`[B,1]`，显式squeeze(-1)，别与`[B]`广播。target detach，Q参数不被value_optimizer更新。
3. `update_q`用target_value_critic(next_obs)加reward/mask形成目标；无需查询数据外动作。不把AWAC的动作期望或DQN max继续用在这里。
4. `compute_advantage`返回Q_data−V，供继承的AWAC actor更新；adv/weight detach。先核对SAC/熵目标不要漏混入这个算法。
5. 当前IQL.update先Q/V、actor，再按周期同时同步Q/V target；逐一检查两个target状态。跑一步/周期前/周期后三种情况，记录哪个网络被哪个loss更新。
6. 复用刚补好的AWAC actor动作接口。对expectile=.5/.7/.9做一个可选小消融，必做主比较使用题面配置，计算预算一致。


<details>
<summary>参考实现 iql：完整方法：expectile V、V备份Q、数据动作优势</summary>

**改哪里：** [assignments/hw5/cs285/agents/iql_agent.py](assignments/hw5/cs285/agents/iql_agent.py)。IQLAgent.compute_advantage/update_q/iql_expectile_loss/update_v全部TODO；原update/update_critic/同步方法保留。

<!-- reference:iql -->
```python
@torch.no_grad()
def compute_advantage(self, observations, actions, action_dist=None):
    q_data = self.critic(observations).gather(1, actions.long()[:, None]).squeeze(1)
    return q_data-self.value_critic(observations).squeeze(-1)

@staticmethod
def iql_expectile_loss(expectile, vs, target_qs):
    residual = target_qs-vs
    weights = torch.where(residual >= 0, expectile, 1.0-expectile)
    return (weights*residual.square()).mean()

def update_q(self, observations, actions, rewards, next_observations, dones):
    with torch.no_grad():
        next_v = self.target_value_critic(next_observations).squeeze(-1)
        target = rewards+self.discount*(1.0-dones.float())*next_v
    q = self.critic(observations).gather(1, actions.long()[:, None]).squeeze(1)
    assert q.shape == target.shape
    loss = self.critic_loss(q, target)
    self.critic_optimizer.zero_grad()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        self.critic.parameters(), self.clip_grad_norm or float('inf'))
    self.critic_optimizer.step()
    return dict(q_loss=loss.item(), q_values=q.mean().item(),
                target_values=target.mean().item(), q_grad_norm=grad_norm.item())

def update_v(self, observations, actions):
    with torch.no_grad():
        target = self.target_critic(observations).gather(
            1, actions.long()[:, None]).squeeze(1)
    vs = self.value_critic(observations).squeeze(-1)
    assert vs.shape == target.shape
    loss = self.iql_expectile_loss(self.expectile, vs, target)
    self.value_critic_optimizer.zero_grad()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        self.value_critic.parameters(), self.clip_grad_norm or float('inf'))
    self.value_critic_optimizer.step()
    return dict(v_loss=loss.item(), vs=vs.mean().item(),
                vs_adv=(vs-target).mean().item(), v_grad_norm=grad_norm.item())
```

**为什么这样写：** V目标取数据动作的target Q，Q目标取target V(s_next)，二者均no_grad；不对所有动作做max。squeeze(-1)解决V网络[B,1]。这版使用starter的双target网络和更新次序，属于本作业实现约定；不是所有IQL代码都如此。IQL.compute_advantage覆盖父类，因此继承AWAC.update_actor自动换成Q−V权重。

**怎样验证：** tau.7,residual[2,-2]，逐项[2.8,1.2]、mean2；Q更新不改V，V更新不改Q；周期到时两个target同步。

</details>

<a id="hw5-08"></a>

#### HW5-08：正式数据量消融与数据完整性

在medium或hard新建四份RND采集配置，total_steps=1000/5000/10000/20000，分别保存数据。对每份用**CQL**相同training_steps训练。注意total_steps控制采集，offline的training_steps控制梯度更新，改错键可能完全不生效。所有配置打印resolved值和实际len。

离线pickle只保存buffer的dones，原Pointmass时间耗尽会done=True但没有TimeLimit.truncated；如果严格区分有限horizon或外部时间限制，需按任务定义处理并保留额外字段。不要在后续序列模型中未经检查就将所有dones当作完整episode标签；对固定采集预算切断的末轨迹和环形buffer被覆盖的开头，尤其要单独记录。


<details>
<summary>参考实现 config_data：新建小工具示例：生成配置、冻结数据、按真实步数画曲线</summary>

**改哪里：** `study/experiments/config_and_plot.py`（你新建）。新增自学工具，执行前选定want与路径；所有操作显式，不启动长训练。

<!-- reference:config_data -->
```python
from pathlib import Path
import hashlib
import csv
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]

def make_variant(source, destination, **changes):
    source, destination = ROOT/source, ROOT/destination
    if destination.exists():
        raise FileExistsError(destination)  # 不覆盖自己的已有配置
    config = yaml.safe_load(source.read_text())
    config.update(changes)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(config, sort_keys=False))
    return config

def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def hw12_xy(csv_file, run):
    with Path(csv_file).open() as f:
        rows = [r for r in csv.DictReader(f) if r['run'] == run]
    steps = {int(r['step']): float(r['value']) for r in rows
             if r['tag'] == 'Train_EnvstepsSoFar'}
    points = sorted((steps[int(r['step'])], float(r['value'])) for r in rows
                    if r['tag'] == 'Eval_AverageReturn' and int(r['step']) in steps)
    if not points:
        raise ValueError('run或tag不匹配，请先查看CSV')
    return np.asarray(points).T  # x真实步数，y回报

# 示例：同一个脚本中在你确认需要时调用，不在import时自动生成全部变体。
if __name__ == '__main__':
    config = make_variant('assignments/hw5/experiments/exploration/pointmass_medium_rnd.yaml',
        'assignments/hw5/experiments/exploration/medium_rnd_n1000_s0.yaml',
        total_steps=1000, dataset_name='medium_rnd_n1000_s0', exp_name='rnd_n1000_s0')
    print(config)
```

**为什么这样写：** 配置变体用独立文件，yaml.safe_load遇重复键默认只保留后值，所以HW4原重复batch_size复制后显式设成想要值。HW1/2的CSV横轴映射按同run、同iteration连接；DQN/offline可用事件step但明确其含义。多seed先各自xy再在共同范围对齐，避免外推。run命名仍可能被AWAC等config覆盖，启动时检查resolved log_name。

**怎样验证：** 先生成一份debug配置再读回核对；hash函数对同文件两次相同；画图示例：x,y=hw12_xy(...); plt.plot(x,y); plt.savefig(ROOT/"study/reports/hw2.png")。不要让生成配置的main在只想画图时重复执行。

</details>

<a id="hw5-09"></a>

#### HW5-09：完成offline-to-online，明确补全部缺失环节

`run_hw5_finetune.py`不是“只缺一行在线采样”：它没有加载离线数据，epsilon、recent_observations、reward开关、评估env等都需要你接好。

1. 参照offline runner按dataset_name读pkl，检查环境/动作/奖励/长度与SHA；建足够容量的新buffer，把**有效离线transition**逐条或按批插入，保留数据，不取np.empty未填充区。
2. 在0≤step<offline_steps时只从buffer.sample训练，**不执行训练env.step**。允许单独eval_env评估，但评估数据不回流。
3. epsilon在所有分支都有定义；离线阶段无探索schedule时设None。探索阶段按明确online计数取schedule，而非不经思考用含100K离线步的全局step。
4. step达到offline_steps时reset训练env作为新在线起点；使用actor/critic对应策略采一个真实动作、step、保存transition到原buffer、处理终止，再从混合buffer更新。不清空旧数据，不让加载量超过buffer容量立刻被意外覆盖。
5. **外在reward开关：** 当前代码读取`config.get('use_reward',False)`，CLI `--use_reward`未自动合入config，默认微调YAML也没有use_reward。应在配置/runner中明确微调使用真实reward并实际打印；只在命令行加flag不保证有效，否则会零奖励训练。
6. 建独立eval_env；每步加入recent_observations只在真正在线阶段，离线阶段没有在线轨迹时跳过`np.stack([])`和对应图。绘图用到的env_pointmass在保存前明确初始化；最终目录是`exploration/`而非exploration_visualization，统一或创建它。
7. target update和buffer/dataset输出文件不要覆盖输入原数据；新名字加finetuned和seed。输出横轴拆offline_updates与online_envsteps，新增环境步从0起计，标出切换点。
8. 短验证：复制配置使offline_steps=10、total_steps=30、batch小。计数器应显示前10次没有训练环境step，后20次恰好20步；离线数据保留，online计数20，评估轨迹未插入。
9. 连通后恢复正式预算，hard目标稳定约−20，使用相同离线起点比较不同在线预算；没达到就保存失败分析而非挑选最高点。


<details>
<summary>参考实现 finetune：完整函数：把缺失的离线/在线微调闭环接齐</summary>

**改哪里：** [assignments/hw5/cs285/scripts/run_hw5_finetune.py](assignments/hw5/cs285/scripts/run_hw5_finetune.py)。完整替换run_training_loop（包含原TODO、未定义epsilon、空buffer、reward开关和评估生命周期问题）；不保留原函数后半段重复执行。

<!-- reference:finetune -->
```python
def run_training_loop(config, logger, args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ptu.init_gpu(use_gpu=not args.no_gpu, gpu_id=args.which_gpu)
    env, eval_env = config['make_env'](), config['make_env']()
    agent = agent_types[config['agent']](env.observation_space.shape,
               env.action_space.n, **config['agent_kwargs'])
    source = os.path.join(args.dataset_dir, config['dataset_name']+'.pkl')
    with open(source, 'rb') as f:
        dataset = pickle.load(f)
    n = min(dataset.size, dataset.max_size)
    assert n > 0
    offline_steps, total_steps = config['offline_steps'], config['total_steps']
    assert 0 <= offline_steps <= total_steps
    online_budget = total_steps-offline_steps
    replay_buffer = ReplayBuffer(capacity=n+online_budget+1)
    for j in range(n):
        replay_buffer.insert(observation=dataset.observations[j],
            action=dataset.actions[j], reward=dataset.rewards[j],
            next_observation=dataset.next_observations[j], done=dataset.dones[j])
    schedule = config.get('exploration_schedule')
    ep_len = eval_env.spec.max_episode_steps or eval_env.max_episode_steps
    observation = None
    online_steps = 0
    try:
        for step in range(total_steps):
            epsilon = None
            if step >= offline_steps:
                if observation is None:
                    observation = env.reset()
                epsilon = schedule.value(online_steps) if schedule is not None else None
                action = (agent.get_action(observation) if epsilon is None else
                          agent.get_action(observation, epsilon))
                next_observation, reward, done, info = env.step(action)
                replay_buffer.insert(observation=np.asarray(observation), action=action,
                    reward=reward, next_observation=np.asarray(next_observation),
                    done=bool(done and not info.get('TimeLimit.truncated', False)))
                online_steps += 1
                observation = env.reset() if done else next_observation
            batch = ptu.from_numpy(replay_buffer.sample(config['batch_size']))
            # 微调学习真实任务奖励，不能再乘默认的0。
            metrics = agent.update(batch['observations'], batch['actions'],
                batch['rewards'], batch['next_observations'], batch['dones'], step)
            metrics['online_envsteps'] = online_steps
            if epsilon is not None:
                metrics['epsilon'] = epsilon
            if step % args.log_interval == 0:
                for key, value in metrics.items():
                    logger.log_scalar(value, key, step)
                logger.flush()
            # 在在线交互前记录离线起点；独立eval_env不改变训练状态。
            if ((step+1) % args.eval_interval == 0 or step+1 == offline_steps
                    or step+1 == total_steps):
                trajectories = utils.sample_n_trajectories(
                    eval_env, agent, args.num_eval_trajectories, ep_len)
                returns = [t['episode_statistics']['r'] for t in trajectories]
                logger.log_scalar(np.mean(returns), 'eval_return', step)
                logger.log_scalar(online_steps, 'online_envsteps_at_eval', step)
        output = os.path.join(args.dataset_dir,
                 config['dataset_name']+f'_finetuned_s{args.seed}.pkl')
        with open(output, 'wb') as f:
            pickle.dump(replay_buffer, f)
        print('offline samples:', n, 'online envsteps:', online_steps, 'saved:', output)
        assert online_steps == online_budget
    finally:
        env.close()
        eval_env.close()
```

**为什么这样写：** 这里给出CPU非视频最小完整闭环，保留标量评估、去掉原稿会空栈/未定义变量的在线热图；热图可以事后读输出buffer用visualize生成，不影响算法。只在online阶段step；离线阶段也要实际加载数据。capacity保留离线+全部新transition，顺序被环形buffer打乱不影响随机TD；序列模型还需要额外episode字段。微调直接使用真实reward，CLI --use_reward在此无需再补。AWAC/IQL先完成上面的actor动作接口。不要重用输入文件名保存输出；代码差异/评估频率/无热图需在报告说明。

**怎样验证：** offline_steps10,total_steps30时online_steps=20；输入数据SHA不变；离线起点eval的online横轴=0；以假环境计数step断言离线训练没有采样。

</details>

<a id="hw5-10"></a>

#### HW5-10：按问题交付，做一次数据审计

报告至少含随机/RND三难度覆盖、medium的α与Q/回报、同数据AWAC/IQL actor曲线、CQL四数据量、微调切换图。附数据路径与SHA、采集/优化/评估种子、总真实交互、梯度步和walltime。

Analysis三问分别推KL奖励bonus、一般f-divergence换测度、状态轨迹分布KL；用有限MDP可枚举样例核对平均bonus与约束项的关系，写明行为策略支持、初始分布/动力学相同等假设。它们不能简单用“多加熵”代替。

最后挑一条具体transition从采集pkl追踪到TD target与actor样本，解释每个字段的来源。离线训练期间输入SHA不变、len不变、在线后真实步明确，这些证据比单条高分曲线更能说明你理解了完整pipeline。

### 先处理文件和数据流

先读 `assignments/hw5/handout.pdf`，再对照作业内的 `template/hw5.tex`、`scripts/run_hw5_explore.py`、`run_hw5_offline.py`、`run_hw5_finetune.py`、`envs/pointmass.py`、`env_configs/`。新代码没有某些旧说明中的 `ArgmaxPolicy` 类，按 agent 的 `get_action` 接口实现。

```bash
cd /home/owl/cs285
mkdir -p assignments/hw5/datasets assignments/hw5/exploration_visualization assignments/hw5/exploration
python scripts/run_homework.py explore -- \
  -cfg experiments/exploration/pointmass_medium_random.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
python scripts/run_homework.py explore -- \
  -cfg experiments/exploration/pointmass_medium_rnd.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
python scripts/run_homework.py offline -- \
  -cfg experiments/offline/pointmass_medium_dqn.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
python scripts/run_homework.py offline -- \
  -cfg experiments/offline/pointmass_medium_cql.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
python scripts/run_homework.py offline -- \
  -cfg experiments/offline/pointmass_medium_iql.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
```

easy/hard 用对应现有 YAML。AWAC 仓库提供的是 hard 配置，先采集 hard RND 数据，再运行：

```bash
python scripts/run_homework.py explore -- \
  -cfg experiments/exploration/pointmass_hard_rnd.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
python scripts/run_homework.py offline -- \
  -cfg experiments/offline/pointmass_hard_awac.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
python scripts/run_homework.py finetune -- \
  -cfg experiments/finetuning/pointmass_hard_cql_finetune.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
```

想比较 medium AWAC，就复制 hard YAML，将 env_name、exp_name、dataset_name 同步修改为 medium；不要引用不存在的 `pointmass_medium_awac.yaml`。hard AWAC 原始 `exp_name` 误写为 dqn，自己复制配置时修正实验名，避免结果混淆。

### 探索方法的原理对照（L13–14）

在五状态链或小网格固定同一真实交互预算，比较 ε-greedy 与 count bonus `β/sqrt(N(s)+1)`，各跑三个种子，画覆盖和外在回报；解释状态离散化对计数的影响。再读课件，做一张表区分：乐观奖励/UCB、posterior sampling、prediction error（RND）、information gain。预测误差高不一定意味着可减少的认知不确定性；用含随机观测的状态说明 noisy-TV 问题。说明 pseudo-count 的密度模型假设、后验采样如何产生时间一致的探索，以及为何仅增大动作噪声不能保证深度探索。将此对照和下面的 RND 结果放在同一报告，不额外复现所有大规模探索论文。

#### 计数探索桥接的具体检查点

复用五状态链，单独保存 `study/experiments/exploration_lab.py`，不改bootcamp原记录。先用计数N(s)计算bonus，规定是访问前还是访问后计数：若按访问前、初始N=0，β=1时同状态连续访问的bonus依次为1、1/√2、1/√3。TD训练使用外在reward+bonus，评估只报外在reward；另记录coverage，不把带bonus的训练return当任务成功率。固定环境步预算，用同样三个seed比较ε-greedy与count bonus，再加入随机观测状态验证prediction-error与information-gain的区别；状态离散化固定后再比较。输出覆盖、回报、bonus尺度三图，解释访问次数、不可约随机性与可减少认知不确定性。


<details>
<summary>参考实现 count_lab：完整小实验：探索bonus与评估奖励分开</summary>

**改哪里：** `study/experiments/exploration_lab.py`（你新建）。新建文件，零依赖小环境；不改bootcamp原输出。

<!-- reference:count_lab -->
```python
import numpy as np

def train(seed, beta, budget=3000):
    rng=np.random.default_rng(seed)
    q=np.zeros((5,2)); visits=np.zeros(5,dtype=int)
    s=0; episode_steps=0; covered=set()
    for _ in range(budget):
        a=int(rng.integers(2)) if rng.random()<.2 else int(q[s].argmax())
        ns=min(s+1,4) if a==1 else max(s-1,0)
        terminal=ns==4
        reward=float(terminal)
        bonus=beta/np.sqrt(visits[ns]+1)
        visits[ns]+=1; covered.add(ns)
        target=reward+bonus+.95*(not terminal)*q[ns].max()
        q[s,a]+=.1*(target-q[s,a])
        episode_steps+=1
        s=0 if terminal or episode_steps==20 else ns
        if terminal or episode_steps==20: episode_steps=0
    # 不含bonus的固定预算评估。
    s=0; true_return=0.
    for _ in range(20):
        a=int(q[s].argmax())
        s=min(s+1,4) if a==1 else max(s-1,0)
        if s==4:
            true_return=1.;break
    return len(covered),true_return,visits
for beta in [0.,.1,1.]:
    for seed in range(3): print(beta,seed,train(seed,beta))
```

**为什么这样写：** 访问前计数计算bonus，随后更新counts；环境step预算固定，评估不带bonus。time limit是采样截断，TD target仍可bootstrap，reset只控制采集。强bonus可能奖励原地循环，这本身也是要解释的结果。

**怎样验证：** 初N0连续访问同状态bonus是β、β/√2、β/√3；比较多seed覆盖和真实return，不要求大β总更好。

</details>

### 必做矩阵

1. random/RND × easy/medium/hard，保存访问分布与 RND 误差图。
2. medium 同数据：DQN/CQL α=0、0.1、1、10；同时画 Q 与回报。
3. hard 同数据：CQL/AWAC/IQL；如需也补 medium AWAC 公平比较。
4. 在 medium 或 hard 采集 RND 数据量 1000/5000/10000/20000，按题面使用 CQL 和相同优化预算比较。
5. offline-to-online 图，标出切换点与新增真实交互数。

同一个 `dataset_name` 重跑会覆盖 pkl。每种采集算法、采集种子、数据量的组合使用独立数据名；离线算法主比较共用同一份冻结数据，并让 YAML 明确引用该数据。多种子采集实验不要同时争写同一个文件。

### 第五次作业特别容易踩的坑

RND 探索命令默认不使用外在奖励，符合无奖励探索；offline 学习使用数据里保存的真实 reward。CLI `--use_reward` 与 config 的使用位置要读源码，不要只看参数名。离线评估可访问环境，但评估轨迹不得混入训练数据。

官方 `run_hw5_finetune.py` 明确留了训练循环 TODO。没有实现就调用 runner 不代表已完成微调。检查 buffer 保留旧数据、online 新数据持续加入，横轴区分纯梯度步和真实交互步。

报告：`study/reports/hw5.md`，包括 dataset SHA-256、采样种子/步数、配置、算法种子和完整题面要求。

### 理论与验收

完成新题面第 1 节全部 bonus/分布约束分析，将 KL/f-divergence、状态分布与轨迹分布的假设写清；不把在线 SAC 熵奖励等同于离线行为约束。

报告至少包括 random/RND 三难度可视化、medium 的 α 扫描、AWAC/IQL 对照、数据量四档及微调切换点。同数据主比较使用相同数据哈希和优化预算；训练环境评估轨迹不得回流离线训练。hard 微调按题面争取稳定到 -20，达不到也要保留结果与诊断。

### 公式与梯度核对

固定随机 target `f` 与可训练 predictor `g`；新颖度奖励取预测误差，例如 `||g(s')-f(s')||²`。只训练 g，f 的随机参数必须冻结，不是每一步重新随机生成。输入/误差归一化影响奖励尺度。target error 高不总等价于任务上有价值的未知状态；讨论 noisy-TV 与不可达区域问题。

探索覆盖、外在奖励与 predictor loss 是不同指标。RND loss 下降但任务回报不变可能合理，也可能数据采集坏了，要用访问分布图区分。

**离线**意味着训练数据固定，不能通过当前策略在线纠正 OOD 动作的 Q 估计。off-policy 仍可以不断与环境交互，因此不等同于 offline。

本作业离散 CQL：

`L = L_TD + α E_s[logsumexp_a Q(s,a) - Q(s,a_dataset)]`。

使用数值稳定的 logsumexp。α=0 应退化到同配置的普通离线 DQN；若不一致，先检查是否改变了别的设置。离散枚举公式不能不作近似就搬去连续动作空间。

AWAC：加权 BC，`L_actor=-E_D[w(s,a)logπ(a|s)]`，`w=exp(A/λ)`。权重 detach，记录裁剪策略与温度定义。本仓库参数名 `temperature` 的实现约定要与论文的 λ 对照，不凭名字判断是乘法还是除法。

IQL：用 expectile 学 V：`L_V=E[|τ-I(u<0)|u²]`，`u=Q(s,a)-V(s)`；Q 通过 `r+γV(s')` 拟合；actor 用优势加权 BC。τ=0.5 类似均方回归到条件均值，更大 τ 偏向数据支持范围内的较高 Q，并不是直接对所有 OOD 动作做 max。

数值检查：当 u 正/负时 expectile 权重是否符合预期；critic target 是否固定；指数权重是否溢出；离线数据支持之外的动作是否被错误赋予高置信度。

<a id="advanced"></a>

## 课程进阶：补齐五次作业之外的内容

L17–23 对应理论、推断、IRL、迁移与研究问题。下面的小实验是自学的最低可检查产出，不要求把每篇研究论文的大规模 benchmark 全部复现。每个单元完成报告与闭卷解释，再决定是否深入。

### L17：理论怎样帮助解释深度 RL 的失败

**读什么：** `sources/slides/lec-17.pdf`；Szepesvári 教材中 MDP、价值函数近似与批量学习相关小节；RL Theory 教材按目录检索 Bellman operator、concentration、distribution shift。先读概念与定理假设，不必第一次通读所有证明。

**按顺序做：**

1. 在五状态链上枚举转移，写出 Bellman optimality operator。任取两个价值向量，验证无穷范数下的 γ-contraction；说明为什么 γ<1、有限奖励是这里的条件。
2. 手推 `||V*-V||∞ <= ||TV-V||∞/(1-γ)` 的三角不等式过程。这里 T 是精确算子，不能把训练集 TD loss 直接代入当作全状态误差界。
3. 构造一个两步 MDP：起点有安全/未知动作，数据只覆盖安全动作。给未知动作设置不同真实奖励，两种环境在数据上完全一致。解释为何任何只见该数据的算法都无法辨别。
4. 把 HW5 的覆盖图、CQL α 消融与反例对应起来：保守性牺牲什么、需要什么覆盖假设、有限数据能否保证最优。
5. 用固定数据量重复估计同一策略价值，改变样本量，绘制误差散点；区分估计噪声、函数近似偏差、优化误差。

**验收：** `study/reports/theory.md` 包含 contraction 推导、反例转移表、误差图和一段对 HW3/HW5 的解释。能够说清“表格条件下收敛”不能自动推出神经网络离线训练收敛。

#### L17 操作顺序：先建精确答案，再看有限数据

1. 创建自己的 `study/experiments/theory_lab.py`，只用NumPy；定义`P[S,A,S]`、`R[S,A]`、`gamma=.9`。先断言P每行和为1、奖励有界，注明吸收终止状态的转移/奖励。
2. 写`bellman_optimality(V)`与`evaluate_policy(pi)`；后一项可解线性方程 `(I−γP_pi)V=r_pi`，作为独立参考，不让两个方法调用同一段出错递推。
3. 随机取100对V/W，比较 `||TV−TW||∞` 与 `γ||V−W||∞`，允许小数误差；再用迭代与线性方程核对一个固定策略的价值。终止奖励不能被吸收状态无限重复计算。
4. 用精确V*人为加扰动，计算Bellman residual和实际误差，检查后面的误差界。然后构造只在部分状态拟合很好、其它状态很差的V，解释为何训练平均TD误差不能替代sup-norm residual。
5. 建起点安全/未知两动作的两环境，日志只采安全动作；打印两份日志完全相同却有不同最优策略的证据。把它画成转移表，明确不可识别源于数据而非算力。
6. 对固定策略采N=10/100/1000轨迹，各重复20次估计价值，画绝对误差分布；改变N时保持策略/环境不变。不要用一条随训练变化的策略混入采样误差实验。
7. 报告逐项对应：contraction的条件、residual界的适用范围、覆盖反例、估计曲线、HW3/HW5中观察的关联。闭卷用一个“假设不成立”的例子反驳过度泛化结论。


<details>
<summary>参考实现 theory_lab：完整数值核心：精确Bellman与残差界</summary>

**改哪里：** `study/experiments/theory_lab.py`（你新建）。新建文件；之后按原步骤添加覆盖反例和采样重复实验。

<!-- reference:theory_lab -->
```python
import numpy as np
rng=np.random.default_rng(0)
P=rng.dirichlet(np.ones(3),size=(3,2))  # [S,A,S]
R=np.array([[0.,1.],[.2,0.],[0.,.5]])
gamma=.9
assert np.allclose(P.sum(-1),1)
def backup(v):
    return (R+gamma*np.einsum('sak,k->sa',P,v)).max(axis=1)
v=np.zeros(3)
for _ in range(1000):
    new=backup(v)
    if np.max(np.abs(new-v))<1e-12: v=new;break
    v=new
vstar=v.copy()
for _ in range(100):
    v,w=rng.normal(size=(2,3))
    assert np.max(np.abs(backup(v)-backup(w))) <= gamma*np.max(np.abs(v-w))+1e-12
v=vstar+np.array([.1,-.3,.4])
error=np.max(np.abs(v-vstar))
bound=np.max(np.abs(backup(v)-v))/(1-gamma)
assert error<=bound+1e-9
policy=np.array([0,1,0]); ppi=P[np.arange(3),policy]; rpi=R[np.arange(3),policy]
exact=np.linalg.solve(np.eye(3)-gamma*ppi,rpi)
v=np.zeros(3)
for _ in range(1000): v=rpi+gamma*ppi@v
np.testing.assert_allclose(v,exact,atol=1e-9)
print('residual界:',error,bound,'固定策略价值:',exact)
# 数据只覆盖动作0，两个MDP在日志上完全相同。
observed=[(0,0,0.,1)]*10
for unknown_reward in [-1.,10.]:
    print('相同日志',observed[0],'未见动作1的真实奖励',unknown_reward)
# 固定策略下N条完整折扣rollout，重复估计起点价值。
for n in [10,100,1000]:
    estimates=[]
    for repeat in range(20):
        values=[]
        for episode in range(n):
            state=0; total=0.; weight=1.
            for t in range(120):
                action=policy[state]; total+=weight*R[state,action]
                state=rng.choice(3,p=P[state,action]); weight*=gamma
            values.append(total)
        estimates.append(np.mean(values))
    print('N/平均绝对误差',n,np.mean(np.abs(np.asarray(estimates)-exact[0])))
```

**为什么这样写：** einsum明确对下一状态求期望，不把动作维也求和；contraction与残差界用sup norm。MC固定策略、horizon120引入很小截断偏差，须与随机方差分开说明。随机数重复用于每组新采样，不要每episode重置同一seed得到完全重复轨迹。

**怎样验证：** contraction与线性方程检查通过；加一个只在未采状态出错的V可演示训练均方残差≠全状态误差。样本数增加是统计趋势，不保证每次单调。

</details>

### L18：变分推断与表示学习

**读什么：** L18 课件的概率模型、ELBO、KL 与重参数化部分。深度学习背景薄弱时先补 encoder/decoder、交叉熵与高斯对数似然。

建议做一个不依赖图像下载的小实验：生成两个二维高斯簇，学习一维连续潜变量 VAE。它只是理解推断的桥梁，不声称复现复杂视觉模型。

1. 写联合分布 `pθ(x,z)=p(z)pθ(x|z)`，明确先验、后验近似 `qφ(z|x)` 与 likelihood 的角色。
2. 从 `log p(x)=ELBO+KL(q(z|x)||p(z|x))` 推出下界。说明非负 KL 为什么得到 lower bound。
3. encoder 输出 μ、log variance，采样 `z=μ+σ ε`，用重参数化传播梯度；decoder 用固定观测噪声的高斯 likelihood。
4. 分别记录 reconstruction 与 KL，扫描 β=0、0.1、1；画重建、潜空间与先验采样。β 不等于 1 时说明优化目标已变化。
5. 解释 posterior collapse、KL 方向、为何重参数化和 SAC 的动作采样具有相似梯度结构。

**验收：** `study/reports/inference.md` 包含手推 ELBO、网络输入输出 shape、两项 loss 曲线与三种 β 的图。能指出哪些样本经过随机节点，哪些参数从哪个 loss 得到梯度。若只完成离散潜变量的精确枚举版本，要明确记录未做神经 VAE。

#### L18 操作顺序：把ELBO写成可检查的训练目标

1. 创建 `study/experiments/inference_lab.py`，在cs231n直接用NumPy/torch生成两簇二维高斯数据；先固定seed、训练/验证划分，例如2000/500，不下载MNIST。
2. 先做纸笔推导：在同一页写 `log p(x)`、ELBO、`KL(q||posterior)`，每个期望注明采样来自哪个分布。把重建项和KL项的正负与“最大ELBO/最小negative ELBO”对应。
3. encoder可用2→32→32→2输出一维μ/logvar，decoder用1→32→32→2输出观测均值，先固定观测σ=.2。用连续高斯NLL而非图像BCE；记录对batch和特征维的sum/mean方式。
4. 写reparameterize、analytic_prior_kl、reconstruction_nll三函数。μ=0/logvar=0时KL应=0；任意有限输入KL≥0（数值误差除外）；用同一epsilon多次计算做梯度检查，重建loss要能传到encoder。
5. 先固定一个小batch过拟合，确认decoder输出/梯度有限；再按固定预算训练β=0/.1/1。分别记录reconstruction、KL、验证ELBO，不只画总loss。
6. 画原始/重建点、z均值与簇标签的关系、标准正态先验采样经decoder的分布；β=0可能重建好但先验采样坏，解释目标变化。
7. 人为关闭重参数梯度或把z detach一次，观察encoder梯度改变后恢复；记录你验证梯度路径的证据。将本练习和SAC的rsample区别讲清：后者还通过Q评价动作。
8. 报告列出模型/目标/shape/三β结果、posterior collapse诊断。仅跑精确离散latent替代时保持“神经VAE未完成”，不要混写。


<details>
<summary>参考实现 vae：完整小VAE：明确重建项、KL和随机路径</summary>

**改哪里：** `study/experiments/inference_lab.py`（你新建）。新建文件，无额外数据和依赖。

<!-- reference:vae -->
```python
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def experiment(beta, seed=0):
    torch.manual_seed(seed)
    centers=torch.tensor([[-1.,0.],[1.,0.]])
    labels=torch.randint(2,(2500,))
    data=centers[labels]+.2*torch.randn(2500,2)
    train,valid=data[:2000],data[2000:]
    encoder=nn.Sequential(nn.Linear(2,32),nn.Tanh(),nn.Linear(32,2))
    decoder=nn.Sequential(nn.Linear(1,32),nn.Tanh(),nn.Linear(32,2))
    optimizer=torch.optim.Adam(list(encoder.parameters())+list(decoder.parameters()),lr=1e-3)
    def terms(x, epsilon=None):
        mu,logvar=encoder(x).chunk(2,dim=-1)
        logvar=logvar.clamp(-10,10)
        if epsilon is None: epsilon=torch.randn_like(mu)
        z=mu+torch.exp(.5*logvar)*epsilon
        reconstruction=((decoder(z)-x).square()/(2*.2**2)).sum(-1).mean()
        kl=.5*(mu.square()+logvar.exp()-1-logvar).sum(-1).mean()
        return reconstruction,kl,mu,z
    for step in range(1000):
        x=train[torch.randint(len(train),(64,))]
        reconstruction,kl,_,_=terms(x)
        loss=reconstruction+beta*kl
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step%200==0: print(beta,step,reconstruction.item(),kl.item())
    with torch.no_grad():
        reconstruction,kl,mu,z=terms(valid)
        samples=decoder(torch.randn(500,1))
        print('beta/验证NLL省略常数/KL',beta,reconstruction.item(),kl.item())
        return dict(data=valid.numpy(), reconstruction=decoder(mu).numpy(),
                    latent=mu.numpy(), samples=samples.numpy())
if __name__=='__main__':
    for beta in [0.,.1,1.]:
        result=experiment(beta)
        # 仅保存小型数组，后续按result四字段画图。
        from pathlib import Path
        output=Path(__file__).with_name(f'vae_beta{beta}.npz')
        np.savez(output,**result)
```

**为什么这样写：** Gaussian NLL省略固定观测噪声的常数不影响训练，但绝对ELBO要补常数；KL未省略。用同seed/同数据逐β比较，独立重新初始化网络。reconstruction用随机z训练，展示decoder(mu)是确定性重建，二者区分。

**怎样验证：** mu0/logvar0的KL0；固定epsilon检查encoder梯度；先把1000改10验证运行，再全预算。不要把β0目标叫标准ELBO。

</details>

### L19：Control as Inference 与最大熵 RL

**读什么：** L19、[Control as Inference](sources/papers/Control_as_Inference.pdf)，然后回看 SAC。

1. 在 3–5 状态、2 动作、已知转移的小 MDP 实现普通 value iteration。
2. 换成 soft backup：`V(s)=α logsumexp_a(Q(s,a)/α)`；策略为 `softmax(Q/α)`。在有限 horizon 或 γ<1 下迭代，固定同一奖励。
3. α 取 0.01、0.1、1，展示策略熵、环境回报和熵正则目标；三个指标分别记录。
4. 验证 α 趋近 0 时接近 max backup，使用减去最大值的稳定 logsumexp，避免 exp 溢出。
5. 从“最优性变量”的概率解释推到 soft Bellman，并注明转移动力学的处理与变分近似条件；不要把任意 stochastic dynamics 下的后验推断直接等同于期望回报最优控制。
6. 把 SAC 的 Q target、actor loss 与上面的 soft policy improvement 对照。

**验收：** `study/reports/control_as_inference.md` 含普通/soft 的表格、温度扫描、公式到 SAC 的对应图；能区分策略随机性、环境随机性与探索需要。

#### L19 操作顺序：用表格结果核对soft Bellman

1. 复用L17的P/R，另建 `study/experiments/soft_control.py`，实现hard backup与soft backup，两者只改变动作聚合项。保留gamma<1，终止状态按同一约定处理。
2. 对Q=[0,0]，soft V应为αlog2，策略[.5,.5]；对Q=[0,1]，核对π2/π1=exp(1/α)，检查稳定logsumexp和softmax。
3. α=.01/.1/1迭代至明确residual容差，比较普通V*与soft V；soft值含熵，不能拿它直接当环境回报说“超过最优”。
4. 固定得到的策略分别算原始reward return、累计entropy、二者正则目标，数值核对目标分解。α趋0时策略靠近greedy，但平局动作可以保持随机。
5. 阅读Control as Inference论文最优性变量与变分推断部分，写清随机动力学的处理。将推导每一项对应到HW3target、actor、temperature，解释为什么不是直接拟合一个任意后验就解决控制。
6. 在报告给出温度扫图、精确target例子、soft策略评估与SAC公式映射。所有图必须标明环境回报还是regularized objective。


<details>
<summary>参考实现 soft_lab：完整小实验：soft值与环境回报分开</summary>

**改哪里：** `study/experiments/soft_control.py`（你新建）。新建文件。

<!-- reference:soft_lab -->
```python
import numpy as np
from scipy.special import logsumexp, softmax
P=np.zeros((3,2,3)); P[:,:,0]=1
P[0,0]=[0,1,0];P[0,1]=[0,0,1]
R=np.array([[0.,0.],[.1,1.],[.5,.2]])
gamma=.9

def solve(alpha):
    v=np.zeros(3)
    for _ in range(2000):
        q=R+gamma*np.einsum('sak,k->sa',P,v)
        new=q.max(-1) if alpha==0 else alpha*logsumexp(q/alpha,axis=-1)
        if np.max(np.abs(new-v))<1e-12: v=new;break
        v=new
    q=R+gamma*np.einsum('sak,k->sa',P,v)
    pi=np.eye(2)[q.argmax(-1)] if alpha==0 else softmax(q/alpha,axis=-1)
    ppi=np.einsum('sa,sak->sk',pi,P)
    reward=(pi*R).sum(-1)
    entropy=-(pi*np.log(np.maximum(pi,1e-300))).sum(-1)
    inv=np.eye(3)-gamma*ppi
    environment=np.linalg.solve(inv,reward)
    cumulative_entropy=np.linalg.solve(inv,entropy)
    np.testing.assert_allclose(v,environment+alpha*cumulative_entropy,atol=1e-8)
    return pi,environment,cumulative_entropy,v
for alpha in [0.,.01,.1,1.]: print(alpha,solve(alpha))
assert np.isclose(.1*logsumexp(np.array([0.,0.])/.1),.1*np.log(2))
```

**为什么这样写：** P是同一真实动力学，soft Bellman只改变动作聚合；pi评估后用线性方程分别算原奖励与熵，再核对soft v的分解。

**怎样验证：** 随机策略/greedy策略都正规化；alpha0硬值不应小于任何soft策略的原奖励价值；soft正则值可能更大。

</details>

### L20：IRL、奖励不可辨识与对抗模仿

**读什么：** L20 的 MaxEnt IRL；[Deep MaxEnt IRL](sources/papers/Deep_MaxEnt_IRL.pdf)、[GAIL](sources/papers/GAIL.pdf)、[AIRL](sources/papers/AIRL.pdf) 选关键目标。以下采用**有限 horizon、轨迹分布**的 MaxEnt 小实验；不与无限 horizon MaxCausalEnt 的递推混用。

1. 建一个 3×3 网格、固定起点、4 个动作、horizon=5 的确定性环境。固定非法移动规则，枚举所有动作序列形成有限轨迹集；定义状态访问计数特征 φ(τ)。规模约 4^5，可直接枚举。
2. 用已知线性奖励 `r_w(s)=wᵀφ(s)` 生成专家轨迹分布 `p_w(τ) ∝ exp(wᵀφ(τ))`，抽取示范。明确这是用于验证的人工专家，未假设真实专家恰好最优。
3. 对所有轨迹算 log partition，最大化示范对数似然。手推梯度为“示范平均特征 − 当前模型期望特征”，用有限差分验证一维梯度。
4. 比较示范数量、错误示范比例和特征表达；报告 held-out 轨迹 likelihood、特征匹配误差与学习奖励下的策略表现。
5. 给所有轨迹奖励加同一个常数，观察归一化分布不变；再读 potential-based shaping，说明为什么逐状态奖励不必还原成生成奖励的唯一数值。
6. 在纸上画 GAIL discriminator/occupancy matching 的循环，与 HW1 的 BC、DAgger 比较：谁提供动作标签，谁需要环境交互，学到的是策略还是奖励。

**验收：** `study/reports/irl.md` 有梯度数值核对、奖励/访问热图、两种数据条件、不可辨识例子。完整神经 GAIL 可选，不把读懂公式标作已实现。

#### L20 操作顺序：先在可枚举轨迹上把梯度做对

1. 创建 `study/experiments/irl_lab.py`；定义网格合法动作、越界规则、固定horizon5、状态访问特征。用itertools.product枚举4^5动作序列，逐条rollout记录φ(τ)。不按访问去重删除动作序列，否则会改变基准轨迹分布。
2. 设一个已知w，计算score=φw，用logsumexp得logZ，再归一化概率；断言非负且sum=1。确定性环境与固定初始状态下，每条动作序列的基准权重一致，解释这一设定。
3. 根据分布采示范，按完整轨迹切训练/验证。首先用所有轨迹的精确期望特征代替采样示范，测试理论梯度在真实w附近的行为；再加入有限示范噪声。
4. 定义negative log likelihood及其梯度，在float64下用中心有限差分epsilon1e-5检查每个w维；目标至少在约1e-4量级相对/绝对容差内一致，失败先查sum/mean和符号。
5. 用梯度下降学w；比较10/100/1000示范、少量错误示范及特征缺失条件。保存验证NLL/特征匹配误差/访问图/学得奖励下策略回报。
6. 给每条等长轨迹加同一奖励常数，验证概率不变；对奖励平移或potential shaping的条件作解释，不能要求w逐元素等于生成值才算成功。
7. 接着读GAIL/AIRL的目标函数：画discriminator与policy循环，标出专家状态/动作、learner交互、reward来源；解释occupancy matching与可迁移reward识别的差别。
8. 基础验收为可枚举MaxEnt+理论比较。若选做神经GAIL，另立预算/稳定性检查，不能只画框图就称已实现GAIL/AIRL。


<details>
<summary>参考实现 irl_lab：完整可枚举MaxEnt：轨迹特征与梯度检查</summary>

**改哪里：** `study/experiments/irl_lab.py`（你新建）。新建文件；这是有限等长轨迹的MaxEnt示例。

<!-- reference:irl_lab -->
```python
import itertools
import numpy as np
from scipy.special import logsumexp
rng=np.random.default_rng(0)
features=[]
for actions in itertools.product(range(4),repeat=5):
    state=np.array([0,0]); feature=np.zeros(9)
    for action in actions:
        delta=np.array([[1,0],[-1,0],[0,1],[0,-1]])[action]
        state=np.clip(state+delta,0,2)
        feature[state[0]*3+state[1]]+=1
    features.append(feature)
phi=np.asarray(features)
wtrue=np.linspace(-.3,.3,9)
scores=phi@wtrue; probs=np.exp(scores-logsumexp(scores))
train=phi[rng.choice(len(phi),size=500,p=probs)]
valid=phi[rng.choice(len(phi),size=200,p=probs)]
expert_mean=train.mean(0)
def loss_grad(w):
    score=phi@w; logz=logsumexp(score)
    p=np.exp(score-logz)
    return logz-expert_mean@w, p@phi-expert_mean
w=np.zeros(9)
loss,gradient=loss_grad(w)
for j in range(9):
    d=np.eye(9)[j]*1e-5
    difference=(loss_grad(w+d)[0]-loss_grad(w-d)[0])/2e-5
    np.testing.assert_allclose(difference,gradient[j],atol=1e-6)
for _ in range(500):
    loss,gradient=loss_grad(w);w-=.1*gradient
print('训练/验证NLL:',loss,logsumexp(phi@w)-valid.mean(0)@w)
p0=np.exp(phi@w-logsumexp(phi@w))
p1=np.exp(phi@(w+3)-logsumexp(phi@(w+3)))
np.testing.assert_allclose(p0,p1,atol=1e-12)
print('梯度和平移不可辨识检查通过；生成/学习奖励:',wtrue,w)
```

**为什么这样写：** 动作序列不去重，同一状态轨迹可由不同动作序列产生，它们各有基准权重。特征计数在每个执行动作后的状态累计。等长5步，给每状态奖励加3令每轨迹增加15，所以归一化分布不变；w不必逐项等于生成w。

**怎样验证：** 先检查1024条轨迹、各特征和=5、概率和1；有限差分与解析梯度一致；改变示范量后比较验证NLL与占用。GAIL/AIRL仍需另实现，下一条给出可选更新核。

</details>


<details>
<summary>参考实现 gail_core：选做更新核：GAIL discriminator与AIRL结构</summary>

**改哪里：** `study/experiments/irl_adversarial.py`（你新建）。新建扩展；discriminator更新与策略更新分开，策略可复用自己的PPO。

<!-- reference:gail_core -->
```python
import torch
from torch import nn
from torch.nn import functional as F

class GAILDiscriminator(nn.Module):
    def __init__(self,obs_dim=2,actions=5):
        super().__init__();self.actions=actions
        self.net=nn.Sequential(nn.Linear(obs_dim+actions,64),nn.Tanh(),nn.Linear(64,1))
    def forward(self,obs,action):
        onehot=F.one_hot(action.long(),self.actions).to(obs.dtype)
        return self.net(torch.cat([obs,onehot],-1)).squeeze(-1)
    @torch.no_grad()
    def reward(self,obs,action):
        # D高表示像专家；-log(1-D)=softplus(logit)。
        return F.softplus(self(obs,action))

def discriminator_step(discriminator,optimizer,expert_obs,expert_actions,obs,actions):
    expert_logits=discriminator(expert_obs,expert_actions)
    learner_logits=discriminator(obs.detach(),actions.detach())
    loss=(F.binary_cross_entropy_with_logits(expert_logits,torch.ones_like(expert_logits))+
          F.binary_cross_entropy_with_logits(learner_logits,torch.zeros_like(learner_logits)))
    optimizer.zero_grad();loss.backward();optimizer.step()
    return loss.item()

class AIRLScore(nn.Module):
    def __init__(self,obs_dim=2):
        super().__init__()
        self.reward_net=nn.Sequential(nn.Linear(obs_dim,64),nn.Tanh(),nn.Linear(64,1))
        self.potential=nn.Sequential(nn.Linear(obs_dim,64),nn.Tanh(),nn.Linear(64,1))
    def forward(self,obs,next_obs,terminated,log_pi,gamma=.99):
        # 状态奖励版本，AIRL discriminator的logit=f-log_pi。
        r=self.reward_net(obs).squeeze(-1)
        h=self.potential(obs).squeeze(-1)
        hn=self.potential(next_obs).squeeze(-1)
        f=r+gamma*(1-terminated.float())*hn-h
        return f-log_pi.detach()
```

**为什么这样写：** GAIL每轮先用固定专家与当前learner数据更新D，再冻结D为PPO采集的数据计算reward并更新策略；PPO的GAE要以同一轮固定D奖励重算。AIRL额外显式使用当前策略在专家/learner动作上的log_pi，不把GAIL的logits直接叫“可迁移奖励”。以上是训练核，不是完整benchmark复现；完整循环/环境迁移验证仍是选做工作。

**怎样验证：** D训练时不更新policy，policy更新时不更新D；常数logit0时GAIL reward=log2；AIRL终止时下一potential项为0。

</details>

### 序列模型：补上官网 L21 错配的内容

网页把 L21 标成 RL with Sequence Models，但本地 `lec-21.pdf` 实际是 Transfer and Multi-Task Learning。**序列模型要读 [Decision Transformer](sources/papers/Decision_Transformer.pdf) 与 [Trajectory Transformer](sources/papers/Trajectory_Transformer.pdf)**；前者的代码快照在 `sources/github/decision-transformer/`。

先做低成本的 return-conditioned behavior cloning，再做短序列 Transformer。不要第一步就下载大型 D4RL 数据和安装旧 MuJoCo-py。

1. 用 HW5 Pointmass 的随机/RND 数据组成不同质量的离线数据集，冻结数据，保存 SHA-256。记录奖励、时间截断、episode 边界。
2. 对每条完整轨迹反向累计 **undiscounted return-to-go**，明确与 HW2 折扣 return 的区别。训练/验证按完整轨迹切分，不能把相邻切片随机拆到两边。
3. 先做状态 BC，再做 `(s,RTG,timestep)` 条件 MLP，最后用短上下文 causal Transformer，输入按 `(RTG,state,action)` token 组织；预测动作时只能访问当前 state 及历史动作。
4. 单元检查 causal mask：改动未来 token 不应改变当前动作输出；padding 不进入 loss；跨 episode 不拼接上下文。
5. 推理时输入目标 RTG，每步减去实际奖励；对低/中/高且在训练支持范围内的目标回报进行评估，再单独展示超出支持范围的失败。
6. 与同数据、同种子的 BC/CQL/IQL 比较；报告额外模型容量、训练更新数和计算时间，不能用更大模型隐藏预算。
7. 对照 TT：DT 通常以序列监督学习直接预测动作；TT 建模轨迹并在模型内搜索。说明二者的数据建模、规划和泛化假设。

**验收：** `study/reports/sequence.md` 含数据切分、mask 检查、目标 RTG 扫描、同数据基线和一项 context-length 消融。若仅完成条件 MLP，序列 Transformer 项仍保持未完成。

#### 序列模型操作顺序：先补轨迹边界，再训练Transformer

1. 阅读DT的token顺序/return conditioning/causal训练和TT的建模/搜索区别。先只用现有Pointmass数据，环境与离线baseline全部复用HW5。
2. **先检查数据可用性：** 只含环形ReplayBuffer的文件可能没有完整episode边界、预算末尾截断标记和原始采集顺序。创建 `study/experiments/sequence/data.py` 时，不可用“数组相邻”推断同一轨迹。最好从采集阶段另外保存episode_id、timestep、terminated、truncated、真实next_obs到小型npz；若原数据不够，就明确重新采集，而非凭空补RTG。
3. 按完整episode拆train/validation/test，同源切片不跨集合；去掉无法重建的首尾残片，记录实际剩余N。逐轨迹逆序undiscounted累计，手查rewards=[−1,−1,0]的RTG=[−2,−1,0]。
4. 先创建state-only BC，固定held-out cross entropy与闭环回报基线；接 `(s,RTG,t)` MLP，验证改变目标RTG会改变输出，标签仍是实际数据动作。
5. Transformer自己创建 `model.py`，先用小配置：embedding64、2层、4 heads、context10、dropout0便于mask检查；离散动作交叉熵，不引入不必要的连续预测head。建立RTG/state/action三token嵌入与timestep编码，state token位置预测当前action。
6. 做四个检查：改变未来token不改当前预测；改变当前action token不影响预测该action的state位置；padding不计入loss；新的episode清空context。eval模式dropout关闭后再精确比较mask。
7. 固定16条序列过拟合到明显低loss；然后同预算训练BC/条件MLP/Transformer。测试对padding长度/上下文K的消融，不只扩大模型。
8. rollout时设置目标RTG，每步扣实际reward更新RTG；保存完整历史，不把未来真实action传入模型。目标取数据回报分位数25/50/75，再另列超出支持范围的失败。
9. 对同数据CQL/IQL比较环境步与更新预算、模型容量和walltime。报告必须同时含supervised指标与闭环结果；高likelihood不保证满足目标RTG。
10. 最后才对照 [DT参考模型](sources/github/decision-transformer/gym/decision_transformer/models/decision_transformer.py) 的stacked_inputs、attention_mask和action_preds；不安装其整套旧benchmark依赖。TT先完成算法比较，完整TT实现为进阶选做。


<details>
<summary>参考实现 sequence_data：轨迹数据参考：在采集时保存边界，按episode拆分</summary>

**改哪里：** `study/experiments/sequence/data.py`（你新建）。新建；采集端调用record_episode，训练端调用make_windows；不从环形buffer猜轨迹。

<!-- reference:sequence_data -->
```python
from pathlib import Path
import numpy as np

def record_episode(env, policy, max_steps):
    obs=env.reset(); states=[]; actions=[]; rewards=[]
    for t in range(max_steps):
        action=int(policy.get_action(obs))
        next_obs,reward,done,info=env.step(action)
        states.append(np.asarray(obs).copy()); actions.append(action); rewards.append(reward)
        obs=next_obs
        if done: break
    # 主动预算截断也单独保存一条片段，之后明确是否允许用于RTG。
    return dict(states=np.asarray(states,dtype=np.float32),
                actions=np.asarray(actions,dtype=np.int64),
                rewards=np.asarray(rewards,dtype=np.float32),
                complete=bool(done), last_observation=np.asarray(obs))

def save_episodes(path, episodes):
    # 不依赖allow_pickle；每episode一个压缩小文件，不重复复制大buffer。
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    for i,episode in enumerate(episodes):
        np.savez_compressed(path/f'episode_{i:05}.npz',**episode)

def make_windows(episodes, context=10):
    windows=[]
    for ep in episodes:
        if not ep['complete']: continue  # 此首版只用完整episode的RTG
        reward=ep['rewards']
        rtg=np.cumsum(reward[::-1],dtype=np.float32)[::-1].copy()
        for end in range(1,len(reward)+1):
            begin=max(0,end-context); length=end-begin
            states=np.zeros((context,2),dtype=np.float32)
            actions=np.zeros(context,dtype=np.int64)
            returns=np.zeros((context,1),dtype=np.float32)
            time=np.zeros(context,dtype=np.int64)
            mask=np.zeros(context,dtype=bool)
            states[:length]=ep['states'][begin:end]
            actions[:length]=ep['actions'][begin:end]
            returns[:length,0]=rtg[begin:end]
            time[:length]=np.arange(begin,end)
            mask[:length]=True
            windows.append(dict(states=states,actions=actions,returns=returns,time=time,mask=mask))
    return windows
# 先按episode ID拆训练/验证/测试，再分别调用make_windows；不能反过来。
```

**为什么这样写：** 右padding使每个有效state token前没有全被mask的query，避免某些attention实现对全遮挡行产生NaN。例子固定二维obs/五动作适配Pointmass，扩到其它环境要参数化dim。complete以本任务done为完整终点；若外部time limit只代表截断，需要保留更细字段并明确定义RTG目标，这版不凭空bootstrap序列回报。所有窗口都保留会重复监督同一transition，可改为每epoch随机采窗口；比较时记录更新预算。

**怎样验证：** rewards[-1,-1,0]得到RTG[-2,-1,0]；不同episode不拼；先split IDs再window，验证集合ID不相交。

</details>


<details>
<summary>参考实现 sequence_model：完整小模型：state位置预测action，future action不能泄漏</summary>

**改哪里：** `study/experiments/sequence/model.py`（你新建）。新建；数据来自上一参考，同一cs231n无需huggingface或D4RL。

<!-- reference:sequence_model -->
```python
import torch
from torch import nn
from torch.nn import functional as F

class TinyDT(nn.Module):
    def __init__(self, obs_dim=2, actions=5, width=64, max_time=1000):
        super().__init__()
        self.state=nn.Linear(obs_dim,width); self.rtg=nn.Linear(1,width)
        self.action=nn.Embedding(actions,width); self.time=nn.Embedding(max_time,width)
        layer=nn.TransformerEncoderLayer(width,4,width*4,dropout=0.,batch_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.head=nn.Linear(width,actions)
    def forward(self, states, actions, returns, time, mask):
        b,k,_=states.shape
        assert mask[:,0].all(), '有效token靠左，首位置不能全是padding'
        t=self.time(time)
        tokens=torch.stack([self.rtg(returns)+t,self.state(states)+t,
                            self.action(actions)+t],dim=2).reshape(b,3*k,-1)
        causal=torch.triu(torch.ones(3*k,3*k,device=states.device,dtype=torch.bool),diagonal=1)
        padding=~mask.repeat_interleave(3,dim=1)
        hidden=self.encoder(tokens,mask=causal,src_key_padding_mask=padding)
        return self.head(hidden[:,1::3])  # state token之后才是当前action token

def supervised_loss(model, batch):
    logits=model(**batch)
    return F.cross_entropy(logits[batch['mask']],batch['actions'][batch['mask']])

def train_epoch(model, optimizer, batches):
    model.train(); losses=[]
    for batch in batches:
        loss=supervised_loss(model,batch)
        optimizer.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step();losses.append(loss.item())
    return sum(losses)/len(losses)

@torch.no_grad()
def choose_action(model, states, past_actions, returns, context=10):
    # 三个列表长度均T；最后一个past_actions只是待预测位置的占位0。
    device=next(model.parameters()).device
    start=max(0,len(states)-context)
    x=torch.as_tensor(states[start:],dtype=torch.float32,device=device)[None]
    a=torch.as_tensor(past_actions[start:],dtype=torch.long,device=device)[None]
    r=torch.as_tensor(returns[start:],dtype=torch.float32,device=device)[None,:,None]
    times=torch.arange(start,len(states),device=device)[None]
    mask=torch.ones(a.shape,dtype=torch.bool,device=device)
    model.eval()
    return int(model(x,a,r,times,mask)[0,-1].argmax().item())

def rollout(env,model,target_return,context=10):
    obs=env.reset(); states=[]; actions=[]; returns=[]; total=0.; remaining=target_return
    while True:
        states.append(obs.copy()); actions.append(0); returns.append(remaining)
        action=choose_action(model,states,actions,returns,context)
        actions[-1]=action
        obs,reward,done,info=env.step(action)
        remaining-=reward;total+=reward
        if done: return total
```

**为什么这样写：** inputs中包含真实当前action token，但因果mask与state位置的预测head保证看不到它；这比只说“用了Transformer”更关键。padding不进入loss，time不能超过embedding容量。RTG必须在训练/推理使用同一缩放，初版原始Pointmass回报，之后可选缩放但要两端一致。BC用nn.Linear(2,5)的MLP/交叉熵，条件MLP拼[s,RTG,t]再同样交叉熵，训练循环直接复用train_epoch的优化三步。

**怎样验证：** model.eval后更改future state/action，当前logits不变；改当前action token也不改其state logits；padding标签变化不改变loss；固定16窗口可过拟合。

</details>


<details>
<summary>参考实现 sequence_train：完整训练连接：BC / RTG条件MLP / TinyDT使用同一数据划分</summary>

**改哪里：** `study/experiments/sequence/train.py`（你新建）。新建在前面data.py/model.py同目录；所有文件由你自己按参考建立后再运行。

<!-- reference:sequence_train -->
```python
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from model import TinyDT, supervised_loss, rollout
from data import make_windows

class Baseline(nn.Module):
    def __init__(self, conditional=False):
        super().__init__();self.conditional=conditional
        self.net=nn.Sequential(nn.Linear(4 if conditional else 2,64),nn.Tanh(),nn.Linear(64,5))
    def forward(self, states, actions, returns, time, mask):
        inputs=states
        if self.conditional:
            # 固定的RTG/时间缩放，在训练与rollout共用同一forward。
            inputs=torch.cat([states,returns/100.,time[...,None].float()/150.],-1)
        return self.net(inputs)

def batches(windows, batch_size=64, shuffle=False):
    order=np.random.permutation(len(windows)) if shuffle else np.arange(len(windows))
    for start in range(0,len(order),batch_size):
        selected=[windows[i] for i in order[start:start+batch_size]]
        yield {key:torch.as_tensor(np.stack([w[key] for w in selected]))
               for key in selected[0]}

def fit(episodes, mode='dt', epochs=20):
    assert len(episodes)>=10, '先采至少10条完整episode，再按episode切分'
    order=np.random.default_rng(0).permutation(len(episodes))
    n=len(order);train_ids=order[:int(.7*n)];valid_ids=order[int(.7*n):int(.85*n)]
    test_ids=order[int(.85*n):]
    train=make_windows([episodes[i] for i in train_ids])
    valid=make_windows([episodes[i] for i in valid_ids])
    test=make_windows([episodes[i] for i in test_ids])
    assert train and valid and test
    model=TinyDT() if mode=='dt' else Baseline(conditional=mode=='rtg')
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    def score(windows):
        model.eval();weighted=0.;count=0
        with torch.no_grad():
            for batch in batches(windows):
                size=int(batch['mask'].sum());count+=size
                weighted+=supervised_loss(model,batch).item()*size
        return weighted/count
    for epoch in range(epochs):
        model.train()
        for batch in batches(train,shuffle=True):
            loss=supervised_loss(model,batch)
            optimizer.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
        print(mode,epoch,'validation CE',score(valid))
    print('冻结训练后的test CE:',score(test))
    return model,dict(train=train_ids.tolist(),valid=valid_ids.tolist(),test=test_ids.tolist())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--model',choices=['bc','rtg','dt'],default='bc')
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--checkpoint',type=Path,required=True)
    args=parser.parse_args()
    np.random.seed(0);torch.manual_seed(0)
    episodes=[]
    for path in sorted(args.data.glob('episode_*.npz')):
        with np.load(path) as f: episode={key:f[key] for key in f.files}
        if bool(episode['complete']): episodes.append(episode)
    model,split=fit(episodes,args.model,args.epochs)
    args.checkpoint.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(model=model.state_dict(),split=split,mode=args.model),args.checkpoint)
```

**为什么这样写：** 按episode ID切分后再创建窗口，训练/验证/测试相邻片段不会泄漏。Baseline返回同样的[B,K,A]接口，因而可共用supervised_loss和model.rollout；不看actions参数是有意的BC约定。验证loss按有效token数加权，不能把最后一个小batch与大batch等权平均。正式对照最好每种网络相同seed列表和预算；本首版三者模型容量不完全相同，须报告。

**怎样验证：** 先在临时合成10条episode上训练1轮确认可运行，再使用真实冻结数据；三种mode应使用相同split。保存checkpoint与split；按model.rollout在独立Pointmass上扫目标RTG，test CE只在冻结后查看，不用于调参。

</details>

### L21–L22：迁移、多任务、元学习

**读什么：** 实际 L21 与 L22；[MAML](sources/papers/MAML.pdf)、[PEARL](sources/papers/PEARL.pdf)。

把任务定义清楚：状态/动作空间不变，目标位置或动力学系数变化。用 Pointmass 自建一族目标任务，训练目标与测试目标分开；修改环境应另存新模块并记录参数。

1. 建 8 个训练任务、4 个验证任务、4 个保留测试任务。先检查每个任务的最优/可达行为，防止测试任务本来不可达。
2. 比较单任务模型、参数共享但不输入任务信息、多任务 `π(a|s,goal)`。讨论部分可观测性：未提供目标时，策略可能无法辨别不同任务。
3. 在新目标上评估 zero-shot 和相同交互预算的 fine-tune；画适应曲线，区分预训练成本与测试时成本。
4. 做**一阶元学习桥接实验**：任务内用若干 BC 示范适应，任务外更新初始化。明确这是监督 imitation 元学习，不能称为完整 MAML-RL 复现。
5. 纸上写 MAML 的 inner/outer loop，标出二阶梯度；对照 PEARL 的任务上下文推断。若深入实现 MAML-RL，必须处理 on-policy 数据与 meta-gradient 估计，而不是机械把 BC loss 换成 REINFORCE。
6. 对动力学扰动做 train/test 划分，讨论 domain randomization 的覆盖范围、负迁移与任务冲突。

**验收：** `study/reports/transfer_meta.md` 有任务划分表、zero-shot/适应曲线、相同预算、失败任务；能区分多任务、迁移、meta-learning 和普通 warm start。

#### 迁移/元学习操作顺序：先检查任务定义，再谈泛化

1. 阅读实际L21中的negative transfer/task conditioning与L22的inner/outer loop；MAML读梯度目标，PEARL读context与任务后验。先写下“适应数据从哪里来”，不要把普通fine-tune改名meta-learning。
2. 在 `study/experiments/transfer/` 创建Pointmass任务工厂；沿用相同墙图、状态/动作维度，仅改变可达goal或明确的动力学参数。goal改变时同步reward、成功阈值、最短路/专家接口；原 `get_optimal_action` 内用fixed_goal，不能只改某个展示属性。
3. 预先列8训练/4验证/4测试任务，固定任务ID和goal坐标，画可达性图；用独立规划/专家确认不是在墙里、不可达或超horizon。
4. 先在每任务独立训练BC得到基线；再比较参数共享无goal、输入goal的多任务策略。无goal可能是部分可观测，不把它的失败直接叫负迁移。
5. 用相同测试任务和0/10/50/100条适应transition，比较scratch与pretrained fine-tune；训练/验证任务用于选lr，测试任务不调参。画适应样本—回报而非只报最终值，预训练成本另表。
6. 做监督BC的first-order元学习桥接：每任务分support/query、从共同初始化独立做inner更新、只用query做outer目标；先在两个任务上检查inner不污染另一任务状态、support不进入query评估。
7. 如实现完整MAML，用create_graph与函数化参数检查meta-gradient非零；first-order省去二阶时在报告明说。PEARL阶段先解释latent context怎样从transition推断，不要求把此监督练习称meta-RL。
8. 记录三类失败：任务不可辨识、训练/测试覆盖不足、适应过拟合。报告包括任务划分、zero-shot/适应曲线、统一预算与inner/outer梯度示意。完整MAML-RL/PEARL复现仍须单独实现并验证，不能用桥接替代。


<details>
<summary>参考实现 meta_lab：可执行训练核：多任务BC与first-order MAML</summary>

**改哪里：** `study/experiments/transfer/meta.py`（你新建）。新建；输入每任务support/query张量，先用监督示范桥接，区别于MAML-RL。

<!-- reference:meta_lab -->
```python
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

def make_policy(input_dim=4, num_actions=5):
    return nn.Sequential(nn.Linear(input_dim,64),nn.Tanh(),nn.Linear(64,num_actions))

def supervised_step(model, optimizer, obs, labels):
    loss=F.cross_entropy(model(obs),labels.long())
    optimizer.zero_grad();loss.backward();optimizer.step()
    return loss.item()

def meta_step(model, optimizer, tasks, inner_lr=.1, inner_steps=1, second_order=False):
    # 每任务是(support_x,support_y,query_x,query_y)，均不重叠。
    base=dict(model.named_parameters())
    optimizer.zero_grad(); logs=[]
    first_order={name:torch.zeros_like(p) for name,p in base.items()}
    meta_losses=[]
    for sx,sy,qx,qy in tasks:
        fast=(dict(base) if second_order else
              {n:p.detach().clone().requires_grad_() for n,p in base.items()})
        for _ in range(inner_steps):
            inner=F.cross_entropy(functional_call(model,fast,(sx,)),sy.long())
            grads=torch.autograd.grad(inner,tuple(fast.values()),create_graph=second_order)
            fast={n:p-inner_lr*g for (n,p),g in zip(fast.items(),grads)}
            if not second_order:
                fast={n:p.detach().requires_grad_() for n,p in fast.items()}
        outer=F.cross_entropy(functional_call(model,fast,(qx,)),qy.long())
        logs.append(outer.item())
        if second_order:
            meta_losses.append(outer)
        else:
            grads=torch.autograd.grad(outer,tuple(fast.values()))
            for name,g in zip(fast,grads): first_order[name]+=g.detach()/len(tasks)
    if second_order:
        torch.stack(meta_losses).mean().backward()
    else:
        for name,p in base.items(): p.grad=first_order[name]
    optimizer.step()
    return sum(logs)/len(logs)

# 自检：两个人工分类任务；真正实验换成冻结的Pointmass分任务示范。
if __name__=='__main__':
    torch.manual_seed(0)
    model=make_policy(); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    tasks=[]
    for shift in [0,1]:
        x=torch.randn(32,4);y=((x[:,0]>0).long()+shift)%5
        tasks.append((x[:16],y[:16],x[16:],y[16:]))
    print('FOMAML query loss:',meta_step(model,opt,tasks))
```

**为什么这样写：** first-order不是把support与query混在一起做BC：每任务从base复制fast，在support适应，再用query对fast的梯度近似初始化的meta-gradient。second_order=True则保留inner更新计算图，通过fast回到base。每任务都有新fast，不能一个任务适应后的参数当另一个起点。此核无BatchNorm/Dropout buffer，functional_call只传参数够用；复杂网络需另外管理buffers。

**怎样验证：** 固定任务重复训练query loss可下降；inner更新不改base直到outer step；second_order两种模式都finite且base被更新；任务ID与support/query划分写入报告。

</details>


<details>
<summary>参考实现 task_factory：任务/示范参考：同步目标、reward与专家</summary>

**改哪里：** `study/experiments/transfer/tasks.py`（你新建）。新建；运行前按公共模板选择作业5，使用当前Pointmass，不复制环境。

<!-- reference:task_factory -->
```python
import numpy as np
import torch
from cs285.envs.pointmass import Pointmass

def make_task(normalized_goal):
    env=Pointmass(difficulty=1)
    goal=np.asarray(normalized_goal,dtype=float)
    raw=env._unnormalize_obs(goal)
    assert not env._is_blocked(raw), '目标在墙内或边界外'
    env.fixed_goal=raw
    assert np.isfinite(env._get_distance(env.fixed_start,raw)), '目标不可达'
    return env

def demonstrations(env, episodes=10):
    features=[];labels=[]
    for _ in range(episodes):
        obs=env.reset()
        for _ in range(env.max_episode_steps):
            action=int(env.get_optimal_action(obs))
            features.append(np.concatenate([obs,env.goal]))
            labels.append(action)
            obs,reward,done,info=env.step(action)
            if done: break
    return torch.tensor(np.asarray(features),dtype=torch.float32),torch.tensor(labels)

# 多任务goal条件BC使用4维features；无goal比较只用features[:,:2]。
# 每个task独立先采support episodes和query episodes，不从同一episode切两半。
```

**为什么这样写：** fixed_goal是reward、专家、goal展示共同使用的内部目标，normalized_goal须先换回原始坐标。最短路专家仍受环境动作噪声影响，不保证每episode都成功，收集时也保存回报/成功率做数据诊断。少样本适应曲线每个预算从同一个pretrained模型重新复制，不能沿一个run累积后声称独立比较。

**怎样验证：** 先打印goal、是否blocked、专家10回合成功率；8/4/4任务坐标由你从可达空格挑选并冻结，不能把示例坐标当成已验证的任务集合。

</details>

### L23：把结课变成可研究的问题

阅读 L23，列出三项真实部署挑战：奖励设计与投机、分布变化、数据与安全成本。每项写一个你自己实验中观察到的实例、一个可量化指标和一个尚不能解决的限制。

原始 PDF 还提到 A2C/A3C、DDPG/TD3、Prioritized Replay、Rainbow 和 RLHF。这些不是五次作业全部直接覆盖的算法，做一张比较表：目标函数、数据分布、梯度估计、稳定化措施、计算预算。最低要求阅读本地 A3C/DDPG/TD3/PER/Rainbow 的算法框；选一个实现消融（建议 PER 或 TD3），其余标明“已阅读/未实现”。本仓库不再附加大模型训练路线，集中完成 CS285 的控制与决策主线。

#### L23 与算法比较操作顺序

1. 读L23，每个挑战关联一项自己已保存的失败实验，写“现象—证据—可能机制—尚不能排除的解释”；没有实际证据的列为待测假设。
2. 为A3C/DDPG/TD3/PER/Rainbow各读本地论文的算法框与一张核心实验图，在 `study/reports/algorithm_comparison.md` 写目标、数据分布、稳定化措施和新增预算。TRPO/PPO/SAC也作为参照。
3. 选PER时：在自己完成的DQN副本里新增按TD-error优先级抽样与importance权重；先在3条transition手算采样概率，α=0应退均匀；β=1时加权估计按定义纠正偏差；训练时只回传loss，不对采样概率反传。最后与同预算均匀buffer比较，记录额外时间。
4. 选TD3时：在自己SAC衍生的确定性actor副本做双Q min、target policy smoothing、delayed actor update；先核对延迟计数、噪声clip/action bounds、target冻结；不要保留SAC熵项后仍称标准TD3。对照Spinning Up TD3逐项查差异。
5. 两条实现选一条即可，另一个保留已阅读/未实现标记；未实现A3C/Rainbow不声称全部算法掌握到工程复现程度。课程核心与研究变体的深度在报告里区分清楚。


<details>
<summary>参考实现 per：选做完整核心：小容量PER，先不实现sum-tree</summary>

**改哪里：** `study/experiments/per_buffer.py`（你新建）。新建于自己的DQN扩展副本，不覆盖官方ReplayBuffer；替换抽样/TD-loss权重后比较。

<!-- reference:per -->
```python
import numpy as np
class PER:
    def __init__(self,capacity,alpha=.6):
        self.capacity=capacity;self.alpha=alpha;self.data=[]
        self.priority=np.zeros(capacity,dtype=float);self.position=0
    def insert(self,transition):
        p=self.priority[:len(self.data)].max() if self.data else 1.
        if len(self.data)<self.capacity: self.data.append(transition)
        else: self.data[self.position]=transition
        self.priority[self.position]=max(p,1e-6)
        self.position=(self.position+1)%self.capacity
    def sample(self,n,beta=1.):
        values=self.priority[:len(self.data)]**self.alpha
        probs=values/values.sum()
        indices=np.random.choice(len(self.data),n,p=probs)
        weights=(len(self.data)*probs[indices])**(-beta)
        return [self.data[i] for i in indices],indices,weights
    def update_priorities(self,indices,td_error):
        # 相同索引重复采样时取本批最大误差，而非由赋值顺序决定。
        for i in np.unique(indices):
            self.priority[i]=np.max(np.abs(np.asarray(td_error)[indices==i]))+1e-6

# learner局部：先算per_item_loss=(q-target).square()，然后
# loss=(torch.as_tensor(weights,device=q.device)*per_item_loss).mean()
# 最后把detach后的(q-target)送update_priorities。
```

**为什么这样写：** β1且不额外normalize weights时，采样加权期望等于均匀数据期望；工程常除最大weight以限幅会多一个公共尺度，应写明。此实现O(N)抽样适合小环境理解，不宣称适合百万像素buffer。只存一份transition，避免额外复制大数据。

**怎样验证：** priority[1,2,3]、alpha1，probs=[1/6,2/6,3/6]；alpha0退均匀；β1时sum(p*w*x)=mean(x)。

</details>


<details>
<summary>参考实现 td3：选做更新核心：deterministic actor、双Q、延迟更新</summary>

**改哪里：** `study/experiments/td3_update.py`（你新建）。放入你自己的TD3衍生实现；使用HW3 StateActionCritic和有界确定性actor，不调用SAC原update_actor。

<!-- reference:td3 -->
```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def polyak(target,online,tau=.005):
    for tp,p in zip(target.parameters(),online.parameters()):
        tp.mul_(1-tau).add_(p,alpha=tau)

def td3_step(actor,actor_target,q1,q2,q1_target,q2_target,
             actor_optimizer,critic_optimizer,batch,step,
             gamma=.99,delay=2,noise=.2,noise_clip=.5):
    obs,action,reward,next_obs,done=batch
    # actor输出[-1,1]，环境用RescaleAction处理真实范围。
    with torch.no_grad():
        next_action=actor_target(next_obs)
        eps=(torch.randn_like(next_action)*noise).clamp(-noise_clip,noise_clip)
        next_action=(next_action+eps).clamp(-1,1)
        target=reward+gamma*(1-done.float())*torch.minimum(
            q1_target(next_obs,next_action),q2_target(next_obs,next_action))
    critic_loss=F.mse_loss(q1(obs,action),target)+F.mse_loss(q2(obs,action),target)
    critic_optimizer.zero_grad();critic_loss.backward();critic_optimizer.step()
    if step%delay==0:
        # actor目标只用Q1；没有SAC熵项。
        loss=-q1(obs,actor(obs)).mean()
        actor_optimizer.zero_grad();loss.backward();actor_optimizer.step()
        polyak(actor_target,actor);polyak(q1_target,q1);polyak(q2_target,q2)
    return critic_loss.item()
```

**为什么这样写：** 先把actor定义为MLP+tanh，用deepcopy建三个target，初值完全同步；critic_optimizer持有q1和q2。target smoothing噪声加在目标动作而非训练数据动作；延迟同时控制actor和targets。采集探索噪声是另一项，不能跟这里的target噪声混用。

**怎样验证：** delay2时检查step1仅Q变、step2 actor/target也变；终止样本target=reward；保存与SAC对照的相同真实交互预算。

</details>

<a id="project"></a>

## 最终项目：覆盖不足如何影响离线学习与在线适应

使用已经完成的 HW5 与小环境，研究一个清晰问题：**在相同离线数据量下，数据覆盖和算法保守性怎样共同决定离线回报与少量在线微调收益？** 这条路线复用最多已有能力，避免把项目时间全部花在安装新 benchmark。

### 项目逐步操作：将前面作业变成一个可复现研究结果

#### 项目-01：先审查已有成果，选一个可完成的问题

建立 `study/experiments/project/`，将已完成HW5的算法实现以明确版本/commit引用，避免复制整个sources/环境。列出“已通过小检查/已有baseline/缺数据/未测试”的四列；如果核心算法还没通过，就回到对应作业，而不是增加模型复杂度。

复制现有proposal模板，填写：问题一句话、可证伪假设、主要因变量、对照组、固定条件、可能混杂、最大训练小时、磁盘上限。示例假设要同时写可能推翻它的结果。研究题不以“跑出CQL曲线”为终点。

#### 项目-02：先造一个完整pilot，不铺全矩阵

1. 只选medium、一个固定数据量、一份random与一份RND数据、DQN/CQL/IQL中两种算法、一个seed，跑完整采集→离线→短在线→评估→图。
2. 输出数据/配置/代码SHA，确认同一份数据被各算法使用；检查离线step从不插入新transition；在线目标reward非零、actor评估正确。
3. 测每次采集/1000updates/1000online steps/评估的walltime和磁盘增量；用实测估主矩阵预算。CPU遇到不可接受的耗时，先减少无必要绘图/并行任务，再缩研究范围并说明。
4. 规定最低成功运行条件：finite指标、数据不泄漏、可重复输出图；它不是要求假设一定被支持。

#### 项目-03：冻结数据与实验表

在registry中逐行列任务ID、环境、采集方式、N、数据seed、算法、超参数、训练seed、online预算、输出目录、状态。示例主矩阵为2环境×2覆盖×3算法×3训练seed=36次；这些训练种子共享固定数据时只估计训练随机性，若要估采集随机性，另设多数据seed且明确新增预算。

选择验证seed/环境调α或lr，保留测试seed；主矩阵前冻结值。把调参运行也计入成本。BC是额外基线时，写清它的模型容量/更新预算，不要只比较不可靠的离线DQN以制造收益。

#### 项目-04：跑主实验，审查每条曲线再聚合

每条完成后立刻登记退出状态、N、actual updates/online envsteps、日志路径与异常。保留负结果；NaN/crash单列实现失败，不悄悄替换成更好的seed。三seed都完成才画均值，未完成的运行不按0填补。

同图只在共有的横轴范围比较；每seed先把iteration映射真实步数或直接读取online计数，再在相同网格做明确的插值。不要跨越缺失大段插值，不用均值曲线的最后一项混合不同实际预算。


<details>
<summary>参考实现 plot_seeds：完整绘图核：只在共同横轴范围内聚合独立种子</summary>

**改哪里：** `study/experiments/project/plot.py`（你新建）。新增；HW1至最终项目均可复用，xy数组来自前面的CSV解析或你的原始日志。

<!-- reference:plot_seeds -->
```python
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_seeds(curves, destination, xlabel='Training environment steps'):
    # curves: [(seed0_x,seed0_y), (seed1_x,seed1_y), ...]
    assert len(curves)>=2
    cleaned=[]
    for x,y in curves:
        x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
        assert x.shape==y.shape and len(x)>1
        assert np.isfinite(x).all() and np.isfinite(y).all()
        order=np.argsort(x);x,y=x[order],y[order]
        assert np.all(np.diff(x)>0), '重复x须先按自己的评估协议合并，不静默覆盖'
        cleaned.append((x,y))
    left=max(x[0] for x,y in cleaned);right=min(x[-1] for x,y in cleaned)
    assert right>left, '种子横轴没有公共范围'
    grid=np.linspace(left,right,100)
    values=np.stack([np.interp(grid,x,y) for x,y in cleaned])
    mean=values.mean(0);std=values.std(0,ddof=1)
    fig,ax=plt.subplots()
    for x,y in cleaned:ax.plot(x,y,alpha=.25)
    ax.plot(grid,mean,label=f'Mean of {len(curves)} training seeds')
    ax.fill_between(grid,mean-std,mean+std,alpha=.2,label='Training seeds: +/- 1 std')
    ax.set(xlabel=xlabel,ylabel='Evaluation return');ax.legend()
    fig.savefig(destination,bbox_inches='tight');plt.close(fig)
    return grid,mean,std
```

**为什么这样写：** 只在共同区间插值，不外推缺失的长训练结果；原曲线同时保留。std是独立训练种子间差异，不是同一个训练run的多个评估回合，也不是95%置信区间。大段缺失时不应靠100点插值掩盖，需要先标记缺失或画散点。图内使用英文标签以复用现有字体；若自行改中文，先配置机器已有的中文字体。

**怎样验证：** 给两条常数曲线1和3，均值2；检查输出文件存在、图中原始线保留；offline传xlabel="梯度更新步数"，finetune传新增online步，不能沿用默认真实训练步数标签。

</details>

#### 项目-05：做能支持机制解释的消融

1. 固定N比较random/RND覆盖，至少记录占用网格数/到达关键通道比例，而不是只用收集方法的名字当覆盖指标。
2. 固定数据扫α，记录OOD与dataset动作Q及实际回报；“Q更保守”与“回报更高”的因果解释要对照其它配置。
3. 固定离线起点做少量在线预算，x=0保留离线评估；观察同样新增步数下是否改善。换算法的同时换数据就无法单独归因。
4. 对一项失败做最小复现，至少排除数据错误、评估策略错误和reward开关错误，再讨论理论限制。

#### 项目-06：从新输出目录复现，不复制整个环境

保存 `python -m pip freeze`、解释器路径、配置、代码diff/commit、数据SHA与绘图脚本；新建的是**实验输出目录**，不是venv/conda。选择一条主run，在同一个cs231n中从空输出开始重跑，确保不读旧checkpoint/buffer。比较离线起点、步数、图形生成流程；非确定性数值差异记录容差。

只保留必要checkpoint和原始标量；视频少量采样，重复权重可删前先确认索引/图不依赖它。数据用一份只读冻结文件供多个算法引用，不复制36份。


<details>
<summary>参考实现 project_manifest：项目审计参考：冻结输入哈希、配置和每次输出</summary>

**改哪里：** `study/experiments/project/audit.py`（你新建）。新建，按自己的实际路径调用，不复制环境。

<!-- reference:project_manifest -->
```python
from pathlib import Path
import hashlib,json,subprocess,sys

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def write_manifest(output,inputs):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    result={'python':sys.executable,
            'files':{str(Path(p).resolve()):sha256(p) for p in inputs},
            'freeze':subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)}
    output.write_text(json.dumps(result,indent=2))

def verify_manifest(manifest):
    result=json.loads(Path(manifest).read_text())
    for path,expected in result['files'].items():
        assert sha256(path)==expected, f'输入已变化: {path}'
    return result
# 在pilot前冻结data/config/自己的算法文件；复现前verify，输出写新目录。
```

**为什么这样写：** 哈希证明输入没改，不能证明方法本身正确；freeze记录共享cs231n的实际包，不要求创建新环境。一个只读数据文件可以供全部算法引用，不复制36份。项目-01到05的任务表、pilot、比较矩阵和消融可复用上面的make_variant/hash与CSV工具，不再另造互相矛盾的训练器。

**怎样验证：** 手工改一份临时配置后verify应失败；恢复输入后通过；不要改真实数据来测试。

</details>

#### 项目-07：写报告并进行独立答辩

按下方6–10页结构写，所有图注含样本单位、seeds、预算、环境/依赖版本；图表数字由脚本生成，能追到raw data。附一个从根目录开始的命令序列，清楚列出哪些脚本是自己创建的，哪些来自官方runner。

答辩随机抽一个结论，依次展示数据来源、实现目标、对照、公平预算、统计局限和反证条件。研究假设被否定也可以完整通过；关键是结果能被复现且解释不超出证据。

### 第 1–2 天：冻结问题与协议

复制 `study/templates/project_proposal.md`，写一个可证伪假设，例如“高覆盖数据使适度 CQL 比无保守正则的离线 DQN 更稳定，但过强正则降低后续微调速度”。这是假设，结果相反也有价值。

冻结 easy/medium/hard 中至少两个环境；数据预算例如 5K/20K，采集方式 random/RND；算法 BC（自行补）、DQN、CQL、IQL。先在 medium 做 pilot，再冻结最终设置。验证种子用于调参，最终测试种子预先保留。

### 第 3–5 天：先得到可信基线

完成环境/数据/shape/目标/梯度检查。保存每份数据的覆盖图、实际 transition 数、采样配置、SHA。相同数据必须喂给所有离线算法。先一个种子验证全流程，再扩种子。

不要一口气跑全笛卡尔积：主矩阵可用 2 环境×2 覆盖条件×3 算法×3 种子=36 次离线训练；数据量消融和 α 扫描先在一个环境做。先测一次耗时，再计算总小时，超预算时减少矩阵并说明，保留核心对照与多种子。

### 第 6–10 天：主结果与消融

至少回答：固定量下覆盖怎样影响效果；α 改变 Q 值和回报的关系；离线起点更好是否一定带来更快在线适应。在线预算可先设 5K/20K，最终以 pilot 的可观察学习信号调整并冻结。

保存四类图：覆盖热图；离线更新步—回报；α—Q/回报；新增在线环境步—回报。在线图明确 x=0 时的离线性能，预训练成本另列；不把 offline updates 当成免费环境交互收益。

### 第 11–14 天：复现与写报告

从新输出目录重跑一个完整主实验；检查没有读取旧 buffer/checkpoint。整理一个命令入口或任务清单、完整依赖、配置快照、原始数据索引与绘图脚本。报告解释负结果、混杂变量、未达到的目标，不只展示最佳曲线。

**报告建议 6–10 页：** 问题和假设；相关方法；实现与公式；协议；主结果；消融；局限；复现说明。数字页数是本仓库的自学建议，不是 2023 官方提交要求。

### 可替换方向

| 方向 | 必须保留的基线 | 最小研究问题 | 主要风险 |
|---|---|---|---|
| 模型误差与规划 | SAC / random shooting / CEM | horizon 增大何时损害控制 | 预测误差指标与控制错位 |
| PPO 稳定性 | PG / PPO | epochs、clip、KL 的交互 | 调参预算不公平 |
| 序列离线学习 | BC / IQL / 条件模型 | RTG 条件何时有用 | 数据泄漏、模型容量差异 |
| 迁移适应 | scratch / pretrained fine-tune | 新任务少样本是否受益 | 训练/测试任务重叠 |

2023 完整项目原题未取得；按上述提案—基线—主实验—报告的自学协议执行，不依赖校内服务。五次作业之外的独立项目仍是结课验收的一部分。

<a id="assessment"></a>

## 结课验收：用产出判断掌握程度

在 [进度表](study/PROGRESS.md) 里逐项附上报告或日志路径。建议毕业前做一次两小时闭卷答辩：

1. 从空白纸写 BC、PG、DQN、SAC、MPC、CQL、IQL、PPO 的更新与数据流。
2. 随机抽一个自己写的函数，说明输入/输出形状、每个梯度的去向、时间复杂度和一个失败案例。
3. 拿出一个失败实验，判断是实现 bug、环境问题、估计噪声还是假设不适用，并给证据。
4. 比较 on-policy、off-policy、offline、model-based 在真实数据预算下的取舍。
5. 抽一篇没读过的相关论文，90 分钟内写出问题、方法、关键假设、实验缺口和可做的小复现。
6. 在新环境上迁移一种算法，不通过读取参考实现直接完成第一次修改。
7. 从全新实验目录重现最终项目主图；检查结论有没有依赖挑选种子、挑选 checkpoint 或不同预算。

### 最后的执行检查：把“读完”换成四轮证据

1. **第一轮，索引审查（30分钟）：** 打开进度表，每个已勾项目给出代码、配置、原始日志/图、报告四类路径。缺一项就写补做计划，不让“我记得跑过”代替证据。
2. **第二轮，闭卷（约60分钟）：** 从BC/PG/DQN/SAC/PPO/MPC/CQL/IQL中随机抽三种，每种写目标、伪代码、shape、梯度边界与一次失败。对照报告纠正后，第二天重新写错的部分。
3. **第三轮，修改（1–2天）：** 换一个规模相近的未用环境或数据质量条件，先写预期、补接口、做小检查，再跑单seed。记录哪些理解能迁移、哪些依赖调参记忆；不要先查参考实现再说独立迁移。
4. **第四轮，复现与回访：** 按项目-06重跑主图；一周后抽HW2的GAE边界、HW3的DoubleQ例子、HW5的offline数据流各解释一次。说不清的回到对应编号步骤补，不重学已过的全部内容。

掌握标准是独立实现、定位错误、解释数据/梯度、设计公平实验和迁移知识。文档给出训练路径与验收，不承诺仅依靠阅读就自动获得全部研究能力。

五次作业报告、PPO 补充、进阶小实验、最终项目和这次答辩共同构成掌握证据。薄弱项进入下一轮针对性训练，不用重头听整门课。
