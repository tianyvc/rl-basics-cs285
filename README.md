# CS285 实战学习仓库

以 **Berkeley CS285 Fall 2023** 为主线，面向已经学过《强化学习的数学原理》、希望跳过视频从实现和实验开始的学习者。

只需要三个入口：

1. **[学习指南](LEARNING_GUIDE.md)**：从环境开始，依次完成 HW1–HW5、PPO、进阶小实验、最终项目与闭卷验收。公式、命令、实验规范全部合并在这里。
2. **[资源索引](RESOURCES.md)**：23 份课件、5 份题面、教材、论文、参考实现，以及必要的版本勘误和核验结果。
3. **[进度表](study/PROGRESS.md)**：按报告、代码和实验日志勾选掌握证据。

今天打开指南的 [开始与环境](LEARNING_GUIDE.md#start)。先在仓库根运行：

```bash
cd /home/owl/cs285
python scripts/bootcamp.py
python scripts/verify_resources.py
```

入门实验不依赖 PyTorch。正式作业直接复用现有 `cs231n` conda 环境（Python 3.10），不新建任何环境。按 [环境说明](LEARNING_GUIDE.md#environment) 使用统一启动器；不要执行官方旧 requirements 的整套降级。

```text
README.md                         仓库入口
LEARNING_GUIDE.md                  完整学习指南
RESOURCES.md                       资源索引与勘误
assignments/hw1 ... hw5/           各次作业：handout.pdf 题面 + 可修改代码
sources/                          只读学习资料
  slides/                         23 份课件
  books/、papers/                 教材与论文
  github/                         上游原件、恢复 ZIP 和参考实现
  metadata/                       来源清单、哈希与核验记录
  course_overview.pdf             你最初提供的课程资源说明
  viz.pdf                         绘图 handout
study/                            进度、笔记、报告、模板与实验记录
scripts/                          统一作业启动、日志导出、环境检查与维护
```

作业源码固定提交 `f401a13ce9139d633c1d242c2557ae29506a7e05`。HW2、HW4 完整题面已补齐；HW3 PDF 沿用 2022 内容，具体任务以源码快照的主 tex 引用范围为准。原始资料和补充题面内容保留，作业 TODO 未预填。正式训练尚未运行；具体核验范围见资源索引。
