# CS285 资源索引与版本说明

主线为 **Berkeley CS285 Fall 2023**，整理日期 2026-10-25。学习步骤、公式、实验和验收统一放在 [学习指南](LEARNING_GUIDE.md)，完成证据记在 [进度表](study/PROGRESS.md)。此页只负责找到材料和避免版本误用。

## 题面与代码：先确定使用哪份

你的两个分享已明确：[课件包](https://pan.quark.cn/s/25f63a74d541)、[作业包](https://pan.quark.cn/s/5ae77b3cb238)。作业包的 5 份 PDF 已核对并合入各自的 `assignments/hwN/handout.pdf`，HW2、HW4 的完整题面已补齐。课件已从官方镜像归档 L1–L23，不需要重复下载网盘课件才能开始。这里没有声称比对过课件网盘内的逐文件目录。

| 作业 | 本地题面 | 核对结果与优先级 | 可修改代码 |
|---|---|---|---|
| HW1 | [handout.pdf](assignments/hw1/handout.pdf)，4 页 | 页眉 2023；优先此版，包含源码内旧 PDF 没有的理论题 | [hw1](assignments/hw1) |
| HW2 | [handout.pdf](assignments/hw2/handout.pdf)，13 页 | 页眉 2023；完整实验与理论要求；tex 只是报告模板 | [hw2](assignments/hw2) |
| HW3 | [handout.pdf](assignments/hw3/handout.pdf)，11 页 | 页眉 2022；仅作辅助。任务范围以快照内 [00_main.tex](assignments/hw3/template/hw3_text/00_main.tex) 引用的 analysis、DQN、SAC 为准 | [hw3](assignments/hw3) |
| HW4 | [handout.pdf](assignments/hw4/handout.pdf)，13 页 | 无明确年份页眉；仓库链接、agent/YAML、六项实验与 2023 代码相符，优先此版 | [hw4](assignments/hw4) |
| HW5 | [handout.pdf](assignments/hw5/handout.pdf)，7 页 | 页眉 2023；优先此版，并对照现有配置勘误 | [hw5](assignments/hw5) |

源码固定提交为 `f401a13ce9139d633c1d242c2557ae29506a7e05`：[官方原件](sources/github/homework_fall2023)、[ZIP](sources/github/homework_fall2023.zip)、[提交记录](sources/github/homework_commit.json)。只在 `assignments/` 写作业；上游原件保留以便比较或恢复。HW3 的 tex 页眉也沿用 2022，所谓“2023 题面源码”指收录它的源码快照年份，不是新写的 2023 PDF。

## 23 份课件

L1 第一页直接从问题示例开始，标题采用官网课程概览名称；其余以 PDF 实际标题为准。课件适合按实验查阅，不要求先从 L1 顺读到 L23。

| Lecture | 本地 PDF 与实际主题 | 页数 | 对应阶段/用途 |
|---|---|---:|---|
| L1 | [Introduction and Course Overview](sources/slides/lec-1.pdf) | 50 | 0；浏览课程问题 |
| L2 | [Supervised Learning of Behaviors](sources/slides/lec-2.pdf) | 44 | 1；BC/DAgger |
| L3 | [PyTorch and Neural Nets](sources/slides/lec-3.pdf) | 7 | 0；按需补深度学习 |
| L4 | [Introduction to Reinforcement Learning](sources/slides/lec-4.pdf) | 46 | 0/2；概念诊断 |
| L5 | [Policy Gradients](sources/slides/lec-5.pdf) | 40 | 2；PG |
| L6 | [Actor-Critic Algorithms](sources/slides/lec-6.pdf) | 35 | 2/3；baseline/GAE/SAC |
| L7 | [Value Function Methods](sources/slides/lec-7.pdf) | 28 | 3；Bellman/Q |
| L8 | [Deep RL with Q-Functions](sources/slides/lec-8.pdf) | 41 | 3；DQN |
| L9 | [Advanced Policy Gradients](sources/slides/lec-9.pdf) | 25 | 4；TRPO/PPO |
| L10 | [Optimal Control and Planning](sources/slides/lec-10.pdf) | 46 | 5；规划 |
| L11 | [Model-Based Reinforcement Learning](sources/slides/lec-11.pdf) | 41 | 5；dynamics/MPC |
| L12 | [Model-Based Policy Learning](sources/slides/lec-12.pdf) | 33 | 5；模型辅助策略学习 |
| L13 | [Exploration (Part 1)](sources/slides/lec-13.pdf) | 46 | 6；探索 |
| L14 | [Exploration (Part 2)](sources/slides/lec-14.pdf) | 30 | 6；内在奖励 |
| L15 | [Offline Reinforcement Learning](sources/slides/lec-15.pdf) | 32 | 6；分布偏移 |
| L16 | [Offline Reinforcement Learning Part 2](sources/slides/lec-16.pdf) | 28 | 6；离线算法 |
| L17 | [Reinforcement Learning Theory Basics](sources/slides/lec-17.pdf) | 21 | 7；理论 |
| L18 | [Variational Inference and Generative Models](sources/slides/lec-18.pdf) | 34 | 7；ELBO |
| L19 | [Reframing Control as an Inference Problem](sources/slides/lec-19.pdf) | 45 | 7；最大熵 |
| L20 | [Inverse Reinforcement Learning](sources/slides/lec-20.pdf) | 33 | 7；奖励学习 |
| L21 | [Transfer and Multi-Task Learning](sources/slides/lec-21.pdf) | 51 | 7；实际 PDF 内容，网页标题错配 |
| L22 | [Meta-Learning & Transfer Learning](sources/slides/lec-22.pdf) | 56 | 7；任务适应 |
| L23 | [Challenges and Open Problems](sources/slides/lec-23.pdf) | 50 | 7/8；研究问题 |

## 按需查教材

| 教材 | 本地文件/页数 | 建议阅读 |
|---|---|---|
| Sutton & Barto, Reinforcement Learning: An Introduction, 2nd ed. | [PDF](sources/books/Sutton_Barto_RL_2020.pdf)，548 页；CMU 公开镜像 | 第 3–6 章只补诊断薄弱处；第 9–11 章函数近似与稳定性；第 12 章 traces；第 13 章 PG。印刷页码与 PDF 页码不同 |
| Szepesvári, Algorithms for Reinforcement Learning | [作者 draft](sources/books/Szepesvari_Algorithms_for_RL.pdf)，98 页 | HW2–3 后读 value approximation、policy search；L17 回读误差与假设 |
| Agarwal/Jiang/Kakade/Sun, Reinforcement Learning: Theory and Algorithms | [V3 working draft](sources/books/RL_Theory_AJKS.pdf)，205 页 | L17 按目录查 Bellman、sample complexity、approximation；不要求初次逐页通读 |
| Goodfellow/Bengio/Courville, Deep Learning | [官方在线版](https://www.deeplearningbook.org/)，未缓存全书 | 第 6–8 章网络/正则/优化；序列模型与生成模型按需查 |
| Bertsekas, Dynamic Programming and Optimal Control I/II | [作者/出版方入口](http://www.athenasc.com/dpbook.html) | 控制/DP 深入参考；非主线必购，未下载商业扫描版 |
| Puterman, Markov Decision Processes | [官网列出的出版方入口](http://www.wiley.com/WileyCDA/WileyTitle/productCd-0471727822.html) | 严格 MDP 理论深入参考，入口可能随站点迁移 |
| Powell, Approximate Dynamic Programming | [作者入口](http://adp.princeton.edu/) | ADP 深入参考；主线已有可替代教材 |

官网还链接 David Silver、CS231n 等先修课程。你已经学过 RL 数学且了解 CS231n，不需要为“齐全”再下载另一整套先修课程。

## 论文：只保留路线直接使用的 30 篇

“必读”读清问题、目标函数、算法与关键实验；“专题必读”在相应进阶阶段读；“选读算法框”只需先比较方法并选择一项消融；“题面参考”用于解释 HW4 的 CEM。不是要求先读完全部论文再写作业。使用 [论文笔记模板](study/templates/paper_note.md) 留下自己的推导。

DQN 本地文件是 2013 *Playing Atari*，不是 2015 Nature 论文；PETS 为 1805.12114，1909.11652 是 *Deep Dynamics Models for Learning Dexterous Manipulation*。每篇的原始 URL 和哈希都在 [资源清单](sources/metadata/downloads.json)。

| 阶段 | 阅读要求 | 本地论文 | 页数 |
|---|---|---|---:|
| HW1 | 必读 | [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](sources/papers/DAgger.pdf) | 9 |
| HW2/PPO | 必读 | [High-Dimensional Continuous Control Using Generalized Advantage Estimation](sources/papers/GAE.pdf) | 14 |
| HW3 | 必读 | [Playing Atari with Deep Reinforcement Learning](sources/papers/DQN.pdf) | 9 |
| HW3 | 必读 | [Deep Reinforcement Learning with Double Q-learning](sources/papers/Double_DQN.pdf) | 13 |
| HW3 | 必读 | [Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor](sources/papers/SAC.pdf) | 14 |
| HW3 | 必读 | [Soft Actor-Critic Algorithms and Applications](sources/papers/SAC_Algorithms.pdf) | 17 |
| PPO | 必读 | [Trust Region Policy Optimization](sources/papers/TRPO.pdf) | 16 |
| PPO | 必读 | [Proximal Policy Optimization Algorithms](sources/papers/PPO.pdf) | 12 |
| HW4 | 必读 | [Neural Network Dynamics for Model-Based Deep Reinforcement Learning with Model-Free Fine-Tuning](sources/papers/Neural_Dynamics.pdf) | 10 |
| HW4 | 必读 | [Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models](sources/papers/PETS.pdf) | 17 |
| HW4 | 必读 | [When to Trust Your Model: Model-Based Policy Optimization](sources/papers/MBPO.pdf) | 18 |
| HW5 | 必读 | [Exploration by Random Network Distillation](sources/papers/RND.pdf) | 17 |
| HW5 | 必读 | [Conservative Q-Learning for Offline Reinforcement Learning](sources/papers/CQL.pdf) | 31 |
| HW5 | 必读 | [AWAC: Accelerating Online Reinforcement Learning with Offline Datasets](sources/papers/AWAC.pdf) | 17 |
| HW5 | 必读 | [Offline Reinforcement Learning with Implicit Q-Learning](sources/papers/IQL.pdf) | 13 |
| HW5 | 必读 | [Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems](sources/papers/Offline_RL_Tutorial.pdf) | 43 |
| L19 | 专题必读 | [Reinforcement Learning and Control as Probabilistic Inference: Tutorial and Review](sources/papers/Control_as_Inference.pdf) | 22 |
| L20 | 专题必读 | [Maximum Entropy Deep Inverse Reinforcement Learning](sources/papers/Deep_MaxEnt_IRL.pdf) | 10 |
| L20 | 专题必读 | [Generative Adversarial Imitation Learning](sources/papers/GAIL.pdf) | 14 |
| L20 | 专题必读 | [Learning Robust Rewards with Adversarial Inverse Reinforcement Learning](sources/papers/AIRL.pdf) | 15 |
| 序列 | 专题必读 | [Decision Transformer: Reinforcement Learning via Sequence Modeling](sources/papers/Decision_Transformer.pdf) | 21 |
| 序列 | 专题必读 | [Offline Reinforcement Learning as One Big Sequence Modeling Problem](sources/papers/Trajectory_Transformer.pdf) | 17 |
| L22 | 专题必读 | [Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks](sources/papers/MAML.pdf) | 13 |
| L22 | 专题必读 | [Efficient Off-Policy Meta-Reinforcement Learning via Probabilistic Context Variables](sources/papers/PEARL.pdf) | 11 |
| 算法比较 | 选读算法框 | [Asynchronous Methods for Deep Reinforcement Learning](sources/papers/A3C.pdf) | 19 |
| 算法比较 | 选读算法框 | [Continuous Control with Deep Reinforcement Learning](sources/papers/DDPG.pdf) | 14 |
| 算法比较 | 选读算法框 | [Addressing Function Approximation Error in Actor-Critic Methods](sources/papers/TD3.pdf) | 15 |
| 算法比较 | 选读算法框 | [Prioritized Experience Replay](sources/papers/PER.pdf) | 21 |
| 算法比较 | 选读算法框 | [Rainbow: Combining Improvements in Deep Reinforcement Learning](sources/papers/Rainbow.pdf) | 14 |
| HW4/CEM | 题面参考 | [Deep Dynamics Models for Learning Dexterous Manipulation](sources/papers/Deep_Dynamics_Dexterous_Manipulation.pdf) | 12 |

## 参考代码与补充入口

独立实现并通过小例子后再看参考；参考库不要与正式作业混装依赖。完整保留各项目许可证。

| 资料 | 本地入口 | 用途 |
|---|---|---|
| Spinning Up，MIT | [PPO](sources/github/spinningup/spinup/algos/pytorch/ppo/ppo.py)、[SAC](sources/github/spinningup/spinup/algos/pytorch/sac/sac.py)、[TD3](sources/github/spinningup/spinup/algos/pytorch/td3/td3.py)、[LICENSE](sources/github/spinningup/LICENSE) | 更新目标、梯度与循环组织；归档提交 `038665d62d569055401d91856abb287263096178` |
| Decision Transformer，MIT | [模型](sources/github/decision-transformer/gym/decision_transformer/models/decision_transformer.py)、[训练器](sources/github/decision-transformer/gym/decision_transformer/training/seq_trainer.py)、[LICENSE](sources/github/decision-transformer/LICENSE.md) | RTG、causal mask 和序列训练；归档提交 `e2d82e68f330c00f763507b3b01d774740bee53f` |
| 绘图 handout | [viz.pdf](sources/viz.pdf)，3 页 | 历史 CS294-112 资料；通用实验可视化建议 |

两份参考代码的提交号从 ZIP 的 Git archive comment 读取；ZIP 本身保留下载时的目录名与哈希。下载链接原为 master，远端更新后可能不再返回相同 ZIP；恢复时按记录提交取源码并比对文件，不能将新 master 静默覆盖原归档。

[2023 官网](https://rail.eecs.berkeley.edu/deeprlcourse-fa23/)、[syllabus](https://rail.eecs.berkeley.edu/deeprlcourse-fa23/syllabus/)、[视频列表](https://www.youtube.com/playlist?list=PL_iWQOsE6TfVYGEGiAOMaOzzv41Jfm_Ps) 保留入口。原课程由作业、项目、测验构成，评分占比 50%/40%/10%。自学以五次作业、进阶小实验和独立项目验收。未取得完整 2023 项目原题和校内测验；[指南中的项目](LEARNING_GUIDE.md#project) 提供完整自学协议。课程视频不作为学习依赖。

## 必须知道的勘误

- **L3/L21：** L3 原件只有 7 页；内容流能解码，但解析器报告对象偏移警告。L21 网页标题为序列模型，PDF 实际为迁移/多任务；DT/TT 阅读和实验补足序列模型。
- **HW2：** 题面仍有旧类名和 GAE/n-step 索引笔误，以当前函数签名与指南的 δ 递推为准。CartPole 为 batch 1000/4000 × RTG 开关 × normalization 开关，共 8 组；LunarLander λ 五档。starter 的 terminal 还包含轨迹截断，改 bootstrap 必须一起改采样接口。
- **HW3：** `03_on_policy_ac.tex` 未被主 tex 引用且没有对应 runner，不执行这份遗留稿。`halfcheetah_reinforce_10.yaml` 应为 `halfcheetah_reinforce10.yaml`，`humanoid_sac.yaml` 应为 `humanoid.yaml`；SAC 附录 actor 公式误写为温度 loss，以正文、论文与指南为准。
- **HW4：** runner 顶层要求先迁入自己完成的 HW3 SAC，未迁入时连 `--help` 都会因官方占位文件报错；空 CEM 循环已补 `pass`。默认 SAC YAML 的 `mbpo_rollout_length: 0`，仅运行带 mbpo 名称的命令仍是 model-free；按题面分别设 0/1/10。
- **HW5：** 部分 PDF 命令有环境/实验名复制错误，以现有 easy/medium/hard 配置为准。无 medium AWAC 配置，需从 hard 复制后同步改环境、数据名、实验名；hard AWAC 的 exp_name 原误写为 dqn。微调目录实际叫 `finetuning/`，训练循环 TODO 要自己完成；热图输出目录需先创建。
- **环境：** 官方旧 notebook 中的 mujoco200、homework_fall2020 下载单元过期；按指南直接复用现有 `cs231n` 环境；补充 Gym 0.25.2、MuJoCo 2.2.2、Box2D、tensorboardX，不创建 venv/新 conda 环境。

## 核验与完整性的边界

本轮离线检查实际通过：**67 项登记资源 SHA-256/大小校验，3 份 ZIP CRC 校验，399 个解包源码文件逐一与 ZIP 比对，均为 0 问题**。五次作业的187个官方文件已与固定ZIP比对；当前仅做轻量兼容修改：HW4空CEM循环补`pass`修复语法，五份采样utils将OpenCV导入延后到视频分支；算法TODO未预填，其余官方文件未改；5 份用户题面原样保留。重复执行准备脚本，五目录均为 KEEP。

PDF 检查覆盖登记资源与官方内含题面，共 **64 份、2269 页**（不重复统计作业工作副本），逐页内容流解码无失败。L3 的 26 条对象偏移警告保留在记录中；这是文件可解析检查，不等同于人工逐页校对全部公式和图像。

维护脚本已通过 Python 语法检查；本地 Markdown 链接、锚点与 Python 示例命令参数/配置路径检查结果见下方记录。文档静态检查不包含远端链接持续可用性或正式训练执行。2026-12-09另外完成共享cs231n的依赖、环境交互和提供网络检查，详见[环境实测记录](study/experiments/environment_check.json)与[指南环境段](LEARNING_GUIDE.md#environment)。

复核命令均在仓库根执行：

```bash
python scripts/verify_resources.py
python scripts/check_docs.py
```

可解析全部 PDF 的检查需要已安装 pypdf 的解释器：`/home/owl/miniconda3/envs/rag_hw/bin/python scripts/audit_pdfs.py`。资源 SHA/大小见 [状态记录](sources/metadata/download_status.json)，页数与解析警告见 [PDF 记录](sources/metadata/pdf_inventory.json)，源码与工作副本比对见 [工作区检查](sources/metadata/workspace_checks.json)，链接/命令检查见 [文档检查](sources/metadata/document_checks.json)。`fetch_resources.py` 只在文件缺失时下载；人工导入题面缺失时会报人工补充，不会把网盘分享网页当作 PDF。

无第三方依赖的 [五状态链入门实验](study/experiments/bootcamp.json) 已实际运行，三个种子均得到最优动作序列，起点 Q 与解析值 0.857375 一致。正式作业 TODO、长时间 Gym/MuJoCo 训练、PPO、进阶和最终项目尚未执行；共享 `cs231n` 的依赖/环境 smoke check 已通过，资源完整与学习完成分别验收。
