# 学习进度与证据

勾选表示自己完成并能解释，附上报告/代码/日志路径。资源已整理不代表你已学过。下面只有自动运行过的入门示例记为通过，所有正式学习项目保持未勾选。

## 起步

- [ ] 整理官方课件、固定提交的五次作业和阅读资料，见 `RESOURCES.md`。
- [ ] 工作区执行五状态链 Q-learning，三个种子均得到最优策略；证据 `study/experiments/bootcamp.json`。这是准备工作，不替代自己理解与修改实验。
- [ ] 自己重跑 bootcamp，手算价值，修改探索率/预算并解释结果。
- [ ] 阅读资源索引，理解题面优先级、HW3 遗留稿和 L21 标题错配。
- [ ] 基础诊断达到 12/16；薄弱题已补练：
- [ ] Python 3.10 正式作业环境通过 doctor/pip check，保存 freeze：
- [ ] 完成 PyTorch shape、log_prob、autograd、target 同步练习：

## 主线作业

- [ ] HW1：完成分布偏移理论题，读懂数据流并独立完成 BC/DAgger TODO。
- [ ] HW1：两环境专家/BC/DAgger、多种子、一个消融、覆盖证据；报告：
- [ ] HW2：手算 return/GAE，离散/连续 PG、baseline 梯度检查。
- [ ] HW2：CartPole 八组、HalfCheetah baseline、LunarLander λ 五档、InvertedPendulum 五种子；报告：
- [ ] HW2：新题面第 8 节完整理论题；讨论方差与 importance sampling。
- [ ] HW3：多步 Q 理论五节，DQN、Double DQN、target/replay 最小检查。
- [ ] HW3：CartPole 不稳定性、四组超参数消融、LunarLander 三种子、Atari train/eval 对照；报告：
- [ ] HW3：SAC score-function/reparam 与多 critic 对照、Humanoid 题面实验；报告：
- [ ] PPO：独立实现、两环境、clip/epochs/KL 消融；报告：
- [ ] HW4：Simulation Lemma/集中界理论题、normalized dynamics、held-out 与多步预测检查。
- [ ] HW4：题面六项实验，包括多轮 MPC、horizon/候选/ensemble 消融、CEM 预算对照、rollout 0/1/10；报告：
- [ ] HW5：random/RND、三难度、访问覆盖，数据版本固定。
- [ ] HW5：同数据 DQN/CQL/AWAC/IQL、α/数据量消融、理论分析；报告：
- [ ] HW5：offline-to-online 循环与切换图、题面阈值如实报告；报告：

重型实验因资源原因推迟时，注明是哪一项、当前证据和补跑计划；不要将该作业标为完整通过。

## 课程覆盖补全

- [ ] L10–12：LQR/Riccati 小实验、局部线性化与模型梯度/误差分析。
- [ ] L13–14：count bonus/信息增益/posterior sampling 与 RND 的比较。
- [ ] L17：Bellman contraction、覆盖不足反例、估计误差实验。
- [ ] L18：ELBO 推导、重参数化、VAE/明确标记的离散替代实验。
- [ ] L19：小 MDP 的 soft/普通 Bellman、温度与 SAC 对应。
- [ ] L20：小网格 MaxEnt IRL、有限差分、奖励不可辨识；GAIL/AIRL 对照。
- [ ] 序列模型：RTG 条件 BC、causal Transformer、mask 和同数据基线。
- [ ] L21：多任务/迁移、保留任务 zero-shot 和适应曲线。
- [ ] L22：MAML/PEARL 推导、监督元学习桥接，区分未实现的 meta-RL。
- [ ] L23：部署挑战与自己实验的三项联系。
- [ ] A3C/DDPG/TD3/PER/Rainbow 比较表，选一项实现消融。

## 项目与复习

- [ ] 提案：问题、假设、划分、基线、预算、成功/失败标准。
- [ ] 里程碑：最小流程完成、可信基线、冻结主实验配置。
- [ ] 主实验：至少三种子、公平预算、原始曲线、消融与负结果。
- [ ] 复现：新目录重跑、依赖/配置/数据哈希齐全。
- [ ] 最终报告与 20 分钟答辩。
- [ ] 闭卷写出 BC/DAgger/PG/GAE/DQN/Double DQN/SAC/PPO/MPC/CEM/RND/CQL/AWAC/IQL。
- [ ] 新环境迁移一个算法；一周后复习仍能解释。

## 每周记录

| 周/日期 | 完成证据路径 | 暴露的问题 | 下一周三项重点 |
| ------- | ------------ | ---------- | -------------- |
| 待填    |              |            |                |
