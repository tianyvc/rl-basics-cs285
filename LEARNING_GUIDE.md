# CS285：不看视频的完整实战学习指南

这是一份从准备环境到课程项目的单一执行手册。你已经学过《强化学习的数学原理》，因此只在诊断暴露问题时补基础，学习主线直接进入实现、对照实验和论文。公式、命令、调试规范与验收条件都放在对应阶段，不需要在多份指南之间跳转。

**阅读顺序：** [开始与环境](#start) → [统一实验规范](#protocol) → [HW1](#hw1) → [HW2](#hw2) → [HW3](#hw3) → [PPO](#ppo) → [HW4](#hw4) → [HW5](#hw5) → [课程进阶](#advanced) → [最终项目](#project) → [结课验收](#assessment)。课件、题面和论文的本地入口只查 [资源索引](RESOURCES.md)，完成情况只记 [进度表](study/PROGRESS.md)。

## 怎样判断自己学会了

每单元按同一个顺序执行：先写问题和成功标准 → 查课件/论文 → 手写伪代码与梯度路径 → 最小例子核对 → 基线训练 → 单因素消融 → 保存数据与报告 → 次日闭卷解释。读懂一页不等于能实现，一次高回报不等于结果可靠。

目标是能独立实现关键更新、解释每个估计量与梯度、用公平实验判断成败、设计可复现项目。下面按证据验收；未达标就补对应环节，不用重新听整门视频。课程知识覆盖与开放研究能力都有明确练习，研究方向的所有变体不要求逐一复现。

建议每周 12–18 小时，约 **18–24 周、220–380 小时主动学习**。五次作业是主要投入，进阶约 35–55 小时，最终项目约 35–50 小时。长训练等待和环境排错另外计；按验收推进，不按周数强行结束。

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
5. 依照下面的环境步骤创建正式作业环境。运行环境检查，保存结果；若检查失败先修环境。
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

### 安装正式作业环境

主线保留旧版 `gym==0.25.2`，使用 **Python 3.10 + NumPy 1.x**。当前系统默认 Python 3.14 不适合安装这套旧依赖；它只用于无第三方依赖的仓库工具。Gymnasium 的 reset/step、MuJoCo-v5 等接口不能直接替换原作业。先完成一条稳定旧环境链，再考虑现代化移植。

每个作业使用独立虚拟环境：五个目录里的包都叫 `cs285`，把它们同时 editable 安装到同一个环境会导入错误版本。下面用已存在的 Python 3.10 解释器创建工作区内环境，不修改你已有的课程环境。

#### HW1 安装

在根目录执行：

```bash
cd /home/owl/cs285
/home/owl/miniconda3/envs/cs231n/bin/python --version
/home/owl/miniconda3/envs/cs231n/bin/python -m venv .venvs/hw1
source .venvs/hw1/bin/activate
python -m pip install pip==23.3.2 setuptools==65.5.0 wheel==0.38.4
python -m pip install numpy==1.23.5 protobuf==3.19.6 Pillow==9.5.0
python -m pip install torch==1.12.1 --index-url https://download.pytorch.org/whl/cpu
cd assignments/hw1
python -m pip install swig==4.0.2
python -m pip install -r requirements.txt
python -m pip install -e .
cd /home/owl/cs285
python scripts/env_doctor.py --mujoco
python -m pip check
python -m pip freeze > study/experiments/hw1_environment.txt
```

这些是按官方依赖和已知旧版兼容性整理的安装步骤，尚未在本次会话完成全部包的安装。`pip check` 与 doctor 通过后才记录“环境通过”。CPU 包适合先学习，不需要 CUDA。`--index-url` 这一步仅用于 torch，随后 requirements 使用默认包源；如 GPU 已可用且需要加速，按机器的驱动与对应 torch 版本选择其兼容构建，记录完整版本，不直接照搬其它年份的 CUDA 命令。

#### HW2–HW5 安装

每个作业重复独立环境步骤，torch 使用 `1.13.1`，例如：

```bash
cd /home/owl/cs285
deactivate
/home/owl/miniconda3/envs/cs231n/bin/python -m venv .venvs/hw2
source .venvs/hw2/bin/activate
python -m pip install pip==23.3.2 setuptools==65.5.0 wheel==0.38.4
python -m pip install numpy==1.23.5 protobuf==3.19.6 Pillow==9.5.0
python -m pip install torch==1.13.1 --index-url https://download.pytorch.org/whl/cpu
cd assignments/hw2
python -m pip install swig==4.0.2
python -m pip install -r requirements.txt
python -m pip install -e .
cd /home/owl/cs285
python scripts/env_doctor.py --mujoco
python -m pip check
python -m pip freeze > study/experiments/hw2_environment.txt
```

将上面所有 `hw2` 一致换为 `hw3`、`hw4`、`hw5`。如果尚未激活环境，不执行 `deactivate` 即可。Atari ROM、Box2D 和渲染是额外的可选环境检查，doctor 不覆盖它们。

### 每次开始做作业

以 HW3 为例：

```bash
cd /home/owl/cs285
source .venvs/hw3/bin/activate
cd assignments/hw3
python -c "import cs285; print(list(cs285.__path__))"
python cs285/scripts/run_hw3_dqn.py --help
```

打印路径必须指向 `assignments/hw3/cs285`。切换作业时先 `deactivate` 再激活对应环境。用脚本的 `--help` 检查参数；不要用环境外的 `pip`，始终用 `python -m pip`。

### 常见环境问题

| 症状 | 检查与处理 |
|---|---|
| torch/matplotlib 没有匹配 wheel | 确认是 Python 3.10，不是系统 3.14 |
| NumPy 2、`np.bool8`、旧二进制 ABI 报错 | 回到 NumPy 1.23.5，重装受影响包并 `pip check` |
| tensorboard/protobuf 报错 | 确认 protobuf 3.19.6，避免无上限升级旧 TensorBoard |
| Gym reset 返回 tuple、step 返回五项 | 检查 Gym 版本和 `new_step_api`；按作业旧接口运行，迁移时需集中适配 |
| 无显示器、GLFW 错误 | 先关闭视频；有可用 EGL 驱动时 `export MUJOCO_GL=egl`，否则尝试 OSMesa 并检查系统库 |
| Box2D 安装失败 | 检查编译器与 `swig`，原 requirements 的顺序未必保证构建时已安装 SWIG，可先安装其固定版本再重试 |
| Atari 找不到 ROM | 单独完成 ROM 获取与安装；在有权使用 ROM 的情况下使用相应工具，记录 ROM/环境版本；这不是网盘专家数据缺失 |
| 第五次作业保存热图失败 | 在 HW5 工作目录建立 `exploration_visualization/`；指南命令已包含此步骤 |
| 旧 notebook 下载 mujoco200 / homework_fall2020 | 不执行该过期单元；以本地 `.py` 和 2023 依赖为主 |
| 安装始终失败 | 保存完整命令、Python/pip 版本和最先出现的错误；先诊断环境，再调算法 |

当前 2023 作业不需要旧商业版 MuJoCo 许可证和 `mujoco-py`；官方依赖使用 `mujoco==2.2.0`。不要因为陈旧 notebook 让自己多走一套安装流程。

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
| 不同作业出现奇怪 import | 激活环境与 editable 包是否指向正确 `assignments/hwN` |

### 自学报告最低结构

一页问题与方法，关键公式/伪代码，实验协议，主图/表，至少一项消融，失败分析，结论适用范围，复现命令。官方题面需要的全部图和问题另逐项勾选。作业不需要写成大论文，但不能只贴截图。

阅读论文每篇记录六件事：问题；假设；更新目标；数据分布；核心证据；你能做的最小复现。先写自己的理解，再查参考代码。参考实现用于验证设计，不能让“看懂别人的答案”替代自己的实现练习。

每周用 20 分钟复盘：哪项假设被证伪？哪个 bug 有最小复现？还有哪些混杂变量？下一周只做哪三项实验？每两周闭卷写一个算法。

### 统一 shape 与更新循环

记号：批量大小 B、观测维度 O、连续动作维度 A、critic 数 K；γ 是折扣；公式中的 `terminal` 表示 MDP 真终止，实际 starter 的同名变量必须另查语义。以下是实现检查材料，不是官方作业完整答案。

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

<a id="hw1"></a>

## HW1：BC 与 DAgger

**先读：** L2；DAgger 第 2–3 节。题面：[assignments/hw1/handout.pdf](assignments/hw1/handout.pdf)。

**本阶段要回答：** 监督误差很小为什么闭环仍失败？数据来自谁的状态分布？DAgger 改变的是哪些样本？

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
source .venvs/hw1/bin/activate
cd assignments/hw1
python cs285/scripts/run_hw1.py \
  --expert_policy_file cs285/policies/experts/Ant.pkl \
  --env_name Ant-v4 --exp_name bc_ant_s0 --n_iter 1 \
  --expert_data cs285/expert_data/expert_data_Ant-v4.pkl \
  --video_log_freq -1 --seed 0
python cs285/scripts/run_hw1.py \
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

### 实现顺序

`infrastructure/pytorch_util.py` → `networks/policies.py` / `critics.py` → `agents/pg_agent.py` → `infrastructure/utils.py` → `scripts/run_hw2.py`。先读已提供的函数签名和 shape，再填 TODO。

完整题面已补齐，`hw2_template.tex` 作为报告骨架。PDF 部分说明仍有旧类名；当前 baseline 在 `networks/critics.py`，策略在 `networks/policies.py`，不寻找旧版 `MLPPolicyPG`。命令以当前 argparse 为准。

### CartPole 基线

```bash
cd /home/owl/cs285
source .venvs/hw2/bin/activate
cd assignments/hw2
python cs285/scripts/run_hw2.py \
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
python cs285/scripts/run_hw2.py \
  --env_name HalfCheetah-v4 --exp_name cheetah_baseline_s0 \
  --n_iter 100 --batch_size 5000 --learning_rate 0.01 \
  --discount 0.95 --use_reward_to_go --use_baseline \
  --baseline_learning_rate 0.01 --baseline_gradient_steps 5 --seed 0
python cs285/scripts/run_hw2.py \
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

### DQN

阅读 `scripts/run_hw3_dqn.py` → `infrastructure/replay_buffer.py` → `agents/dqn_agent.py` → `env_configs/dqn_basic_config.py` → YAML。注意题面有几处把 `_config.py` 文件名写错。

```bash
cd /home/owl/cs285
source .venvs/hw3/bin/activate
cd assignments/hw3
python cs285/scripts/run_hw3_dqn.py \
  -cfg experiments/dqn/cartpole.yaml --seed 0 --no_gpu
python cs285/scripts/run_hw3_dqn.py \
  -cfg experiments/dqn/lunarlander.yaml --seed 1 --no_gpu
python cs285/scripts/run_hw3_dqn.py \
  -cfg experiments/dqn/lunarlander_doubleq.yaml --seed 1 --no_gpu
```

LunarLander 两配置都跑题面 1/2/3 种子。复制 cartpole.yaml 到自己的新配置再设 `learning_rate: 0.05`，不要覆盖 baseline。检查配置 base function 是否实际读取你加的键；部分函数带 `**kwargs`，拼错的键可能被保留却不生效，不能以“不报错”证明参数已使用。

Atari 正式命令：

```bash
python cs285/scripts/run_hw3_dqn.py -cfg experiments/dqn/mspacman.yaml --seed 1
```

题面参考约 100 万步 1500 分、GPU 约 3 小时/CPU 约 6 小时，是原课程机器的估计，不是当前硬件性能承诺。报告环境版本、预处理、交互计数口径；未装 ROM 时不应把报错归因于 DQN。

必须另做题面末尾的超参数敏感性实验：选一个超参数，默认加至少三个其它取值，共四组；在自己的 `experiments/dqn/hyperparameters/` 下保留四份配置，画同轴曲线并说明选择理由。CartPole 的 0.05 不稳定性例子不能自动替代这项四组实验。Atari 还需把 train_return 与 eval_return 同图，解释探索动作、包装器/奖励处理和评估协议对两者差异的影响。

### SAC

阅读 `scripts/run_hw3_sac.py` → `agents/soft_actor_critic.py` → `networks/mlp_policy.py` / `state_action_value_critic.py` → `infrastructure/distributions.py` → `env_configs/sac_config.py`。

```bash
python cs285/scripts/run_hw3_sac.py \
  -cfg experiments/sac/sanity_pendulum.yaml --seed 0 --no_gpu
python cs285/scripts/run_hw3_sac.py \
  -cfg experiments/sac/sanity_invertedpendulum_reparametrize.yaml --seed 0
python cs285/scripts/run_hw3_sac.py \
  -cfg experiments/sac/halfcheetah_reinforce1.yaml --seed 1
python cs285/scripts/run_hw3_sac.py \
  -cfg experiments/sac/halfcheetah_reinforce10.yaml --seed 1
python cs285/scripts/run_hw3_sac.py \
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

### 公式与实现检查

`ratio = exp(logπ_new(a|s)-logπ_old(a|s))`。

最大化 `mean(min(ratio*Â, clip(ratio,1-ε,1+ε)*Â))`，实现 loss 时加负号。old log_prob 与 Â 在 PPO 多轮更新中固定；如训练过程中重新用 current policy 算“old”，比例会被错误压回 1。

价值损失、熵奖励与策略损失分别记录。approx KL、clip fraction、entropy 能比总 loss 更快发现问题。clip 并非硬 KL 约束，概率比被裁剪也不意味着所有状态的策略变化受控。

<a id="hw4"></a>

## HW4：模型学习、MPC、CEM 与 MBPO

**先读：** L10–12；Neural Dynamics、PETS、MBPO。题面：[assignments/hw4/handout.pdf](assignments/hw4/handout.pdf)，分析题先查 L17。

**本阶段要回答：** 预测误差小为什么控制仍可能差？规划长短、模型不确定性和真实样本效率怎样取舍？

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

### 运行顺序

```bash
cd /home/owl/cs285
source .venvs/hw4/bin/activate
cd assignments/hw4
python cs285/scripts/run_hw4.py \
  -cfg experiments/mpc/halfcheetah_0_iter.yaml --seed 0
python cs285/scripts/run_hw4.py \
  -cfg experiments/mpc/obstacles_1_iter.yaml --seed 0 --no_gpu
python cs285/scripts/run_hw4.py \
  -cfg experiments/mpc/obstacles_multi_iter.yaml --seed 0 --no_gpu
python cs285/scripts/run_hw4.py \
  -cfg experiments/mpc/reacher_multi_iter.yaml --seed 0
python cs285/scripts/run_hw4.py \
  -cfg experiments/mpc/halfcheetah_multi_iter.yaml --seed 0
python cs285/scripts/run_hw4.py \
  -cfg experiments/mpc/halfcheetah_cem.yaml --seed 0
python cs285/scripts/run_hw4.py \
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

### 先处理文件和数据流

先读 `assignments/hw5/handout.pdf`，再对照作业内的 `template/hw5.tex`、`scripts/run_hw5_explore.py`、`run_hw5_offline.py`、`run_hw5_finetune.py`、`envs/pointmass.py`、`env_configs/`。新代码没有某些旧说明中的 `ArgmaxPolicy` 类，按 agent 的 `get_action` 接口实现。

```bash
cd /home/owl/cs285
source .venvs/hw5/bin/activate
cd assignments/hw5
mkdir -p datasets exploration_visualization
python cs285/scripts/run_hw5_explore.py \
  -cfg experiments/exploration/pointmass_medium_random.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
python cs285/scripts/run_hw5_explore.py \
  -cfg experiments/exploration/pointmass_medium_rnd.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
python cs285/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_medium_dqn.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
python cs285/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_medium_cql.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
python cs285/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_medium_iql.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
```

easy/hard 用对应现有 YAML。AWAC 仓库提供的是 hard 配置，先采集 hard RND 数据，再运行：

```bash
python cs285/scripts/run_hw5_explore.py \
  -cfg experiments/exploration/pointmass_hard_rnd.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
python cs285/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_hard_awac.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
python cs285/scripts/run_hw5_finetune.py \
  -cfg experiments/finetuning/pointmass_hard_cql_finetune.yaml \
  --dataset_dir datasets --seed 0 --no_gpu
```

想比较 medium AWAC，就复制 hard YAML，将 env_name、exp_name、dataset_name 同步修改为 medium；不要引用不存在的 `pointmass_medium_awac.yaml`。hard AWAC 原始 `exp_name` 误写为 dqn，自己复制配置时修正实验名，避免结果混淆。

### 探索方法的原理对照（L13–14）

在五状态链或小网格固定同一真实交互预算，比较 ε-greedy 与 count bonus `β/sqrt(N(s)+1)`，各跑三个种子，画覆盖和外在回报；解释状态离散化对计数的影响。再读课件，做一张表区分：乐观奖励/UCB、posterior sampling、prediction error（RND）、information gain。预测误差高不一定意味着可减少的认知不确定性；用含随机观测的状态说明 noisy-TV 问题。说明 pseudo-count 的密度模型假设、后验采样如何产生时间一致的探索，以及为何仅增大动作噪声不能保证深度探索。将此对照和下面的 RND 结果放在同一报告，不额外复现所有大规模探索论文。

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

### L18：变分推断与表示学习

**读什么：** L18 课件的概率模型、ELBO、KL 与重参数化部分。深度学习背景薄弱时先补 encoder/decoder、交叉熵与高斯对数似然。

建议做一个不依赖图像下载的小实验：生成两个二维高斯簇，学习一维连续潜变量 VAE。它只是理解推断的桥梁，不声称复现复杂视觉模型。

1. 写联合分布 `pθ(x,z)=p(z)pθ(x|z)`，明确先验、后验近似 `qφ(z|x)` 与 likelihood 的角色。
2. 从 `log p(x)=ELBO+KL(q(z|x)||p(z|x))` 推出下界。说明非负 KL 为什么得到 lower bound。
3. encoder 输出 μ、log variance，采样 `z=μ+σ ε`，用重参数化传播梯度；decoder 用固定观测噪声的高斯 likelihood。
4. 分别记录 reconstruction 与 KL，扫描 β=0、0.1、1；画重建、潜空间与先验采样。β 不等于 1 时说明优化目标已变化。
5. 解释 posterior collapse、KL 方向、为何重参数化和 SAC 的动作采样具有相似梯度结构。

**验收：** `study/reports/inference.md` 包含手推 ELBO、网络输入输出 shape、两项 loss 曲线与三种 β 的图。能指出哪些样本经过随机节点，哪些参数从哪个 loss 得到梯度。若只完成离散潜变量的精确枚举版本，要明确记录未做神经 VAE。

### L19：Control as Inference 与最大熵 RL

**读什么：** L19、[Control as Inference](sources/papers/Control_as_Inference.pdf)，然后回看 SAC。

1. 在 3–5 状态、2 动作、已知转移的小 MDP 实现普通 value iteration。
2. 换成 soft backup：`V(s)=α logsumexp_a(Q(s,a)/α)`；策略为 `softmax(Q/α)`。在有限 horizon 或 γ<1 下迭代，固定同一奖励。
3. α 取 0.01、0.1、1，展示策略熵、环境回报和熵正则目标；三个指标分别记录。
4. 验证 α 趋近 0 时接近 max backup，使用减去最大值的稳定 logsumexp，避免 exp 溢出。
5. 从“最优性变量”的概率解释推到 soft Bellman，并注明转移动力学的处理与变分近似条件；不要把任意 stochastic dynamics 下的后验推断直接等同于期望回报最优控制。
6. 把 SAC 的 Q target、actor loss 与上面的 soft policy improvement 对照。

**验收：** `study/reports/control_as_inference.md` 含普通/soft 的表格、温度扫描、公式到 SAC 的对应图；能区分策略随机性、环境随机性与探索需要。

### L20：IRL、奖励不可辨识与对抗模仿

**读什么：** L20 的 MaxEnt IRL；[Deep MaxEnt IRL](sources/papers/Deep_MaxEnt_IRL.pdf)、[GAIL](sources/papers/GAIL.pdf)、[AIRL](sources/papers/AIRL.pdf) 选关键目标。以下采用**有限 horizon、轨迹分布**的 MaxEnt 小实验；不与无限 horizon MaxCausalEnt 的递推混用。

1. 建一个 3×3 网格、固定起点、4 个动作、horizon=5 的确定性环境。固定非法移动规则，枚举所有动作序列形成有限轨迹集；定义状态访问计数特征 φ(τ)。规模约 4^5，可直接枚举。
2. 用已知线性奖励 `r_w(s)=wᵀφ(s)` 生成专家轨迹分布 `p_w(τ) ∝ exp(wᵀφ(τ))`，抽取示范。明确这是用于验证的人工专家，未假设真实专家恰好最优。
3. 对所有轨迹算 log partition，最大化示范对数似然。手推梯度为“示范平均特征 − 当前模型期望特征”，用有限差分验证一维梯度。
4. 比较示范数量、错误示范比例和特征表达；报告 held-out 轨迹 likelihood、特征匹配误差与学习奖励下的策略表现。
5. 给所有轨迹奖励加同一个常数，观察归一化分布不变；再读 potential-based shaping，说明为什么逐状态奖励不必还原成生成奖励的唯一数值。
6. 在纸上画 GAIL discriminator/occupancy matching 的循环，与 HW1 的 BC、DAgger 比较：谁提供动作标签，谁需要环境交互，学到的是策略还是奖励。

**验收：** `study/reports/irl.md` 有梯度数值核对、奖励/访问热图、两种数据条件、不可辨识例子。完整神经 GAIL 可选，不把读懂公式标作已实现。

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

### L23：把结课变成可研究的问题

阅读 L23，列出三项真实部署挑战：奖励设计与投机、分布变化、数据与安全成本。每项写一个你自己实验中观察到的实例、一个可量化指标和一个尚不能解决的限制。

原始 PDF 还提到 A2C/A3C、DDPG/TD3、Prioritized Replay、Rainbow 和 RLHF。这些不是五次作业全部直接覆盖的算法，做一张比较表：目标函数、数据分布、梯度估计、稳定化措施、计算预算。最低要求阅读本地 A3C/DDPG/TD3/PER/Rainbow 的算法框；选一个实现消融（建议 PER 或 TD3），其余标明“已阅读/未实现”。本仓库不再附加大模型训练路线，集中完成 CS285 的控制与决策主线。

<a id="project"></a>

## 最终项目：覆盖不足如何影响离线学习与在线适应

使用已经完成的 HW5 与小环境，研究一个清晰问题：**在相同离线数据量下，数据覆盖和算法保守性怎样共同决定离线回报与少量在线微调收益？** 这条路线复用最多已有能力，避免把项目时间全部花在安装新 benchmark。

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

五次作业报告、PPO 补充、进阶小实验、最终项目和这次答辩共同构成掌握证据。薄弱项进入下一轮针对性训练，不用重头听整门课。
