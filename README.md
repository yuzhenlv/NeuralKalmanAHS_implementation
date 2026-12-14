# NeuralKalmanAHS Python 实现框架

从此目录运行。正式数据默认使用 `data/aishell1_speaker_disjoint_v1`：按完整说话人隔离切分，RIR 按 RT60 保留混响尾部，处理器使用仅由训练集拟合的全局谱尺度。旧逐句分层版本保留作历史对照，不再作为正式训练默认值。[数据协议](docs/data_protocol.md) [路线图](docs/roadmap.md)

## 正式训练

```bash
conda activate roompre
python main.py --output experiments/formal-guarded
python main.py --output experiments/formal-guarded --resume
```

第一条 Python 命令创建新的训练目录；中断后执行第二条，从最近完成的 epoch 恢复。每轮遍历 3,063 条训练原句并重配场景，缺少的后续轮次清单会写入数据集目录。每轮使用固定的 1,000 条验证场景。默认使用全三分支、Adam、学习率 0.001、batch=4，最多 30 轮。设备默认优先 CUDA，也可指定 `--device cpu`。

默认 `--engine parallel` 使用真正的多句并行，检测状态驻留 GPU，触发后直接使用已计算的前缀，减少 CPU/GPU 同步。`--engine legacy` 可切回原逐句参考实现。同一梯度策略的新实验可保持原 batch 和其他训练设置，运行 `python main.py --device cuda --output experiments/formal-guarded --resume --engine parallel`；先结束原进程，避免同时写入同一目录。恢复仍从最近完成的整轮开始。后端切换允许浮点舍入差异，执行版本另存 `execution-*.json`。显存需求随并行句数和保留前缀长度变化，先保持 batch=4；[性能与数值验证说明](docs/training_contract.md#并行执行后端2026-12-04)。

2026-12-05 起默认启用工程全局梯度裁剪 `--max-grad-norm 10`，在 Adam 更新前执行；训练日志增加 `gradient_guard`。阈值尚未在完整训练中调优。旧的无裁剪实验不能直接 `--resume` 到新策略。如需复用旧模型，另开目录并只加载权重（Adam、早停及步数重新初始化）：

```bash
python main.py --device cuda --engine parallel --output experiments/formal-guarded \
  --init-weights experiments/aishell1-speaker-disjoint-v1/epoch-0000/checkpoint.pt \
  --lr 0.0001 --max-grad-norm 10
```

这条命令仍使用原定增益，不保证消除闭环失控。先运行有界固定场景实验：

```bash
python -m src.stability_review --device cuda --output experiments/my-stability-review --steps 8 --sentences 2
```

该工具仅使用训练/验证集，执行增益扫描、低增益固定批次更新，以及不重新训练的谱归一化/参考索引/反馈 RIR 敏感性检查；不能代替独立重训的消融。验证新增全体场景完成率、完成样点比例、首次触发秒数，以及前 0.5 秒公共区间 MAE 和可评分数量。公共区间内失控或非有限的场景标为不可评分，不记为零误差；整句成功子集 loss 保留原含义。

当前真实数据容易出现闭环失控，默认 `--training-policy prefix`。单句麦克风绝对幅值连续 100 点超过 1 时，仅在触发 hop 前的完整有效窗上反传，日志记录触发样点、保留样点及有效时频点比例。其余样本整句反传。可用 `--training-policy full` 运行原始整句基线。两种策略均使用清单原定增益和延迟。

前缀策略现在还检测持续能量增长：从句首起按固定 20 ms 窗计算 RMS，连续三次相邻窗增长至少 1 dB，且当前 RMS 超过 1 时触发；与原幅值规则取最早触发样点。可通过 `--growth-window-ms`、`--growth-db`、`--growth-steps`、`--growth-min-rms` 调整。这些是待真实数据校准的工程阈值，不是论文参数。恒定的大幅振荡不满足“增长”条件；数值非有限值仍作为异常停止训练并保存失败快照。

短前缀按模型依赖决定是否可训练：默认完整模型至少需要 4 个 hop（256 点），让三个分支都能影响有效损失；消融模型还按参考索引、初始化和播放延迟计算门槛。不足门槛时跳过该句更新，记录 `minimum_training_samples`、`skip_reason` 和 `used_samples`。检测原因记录在训练日志 `trigger` 和验证日志 `trigger_reason/trigger_metrics` 中。整轮没有可训练片段时明确报错，不保存成已完成的训练轮次。

`prefix` 的损失只覆盖保留片段。例如 5 秒录音在约 2 秒触发，后面约 3 秒不参与监督；保留片段内部仍是完整反向传播。因此需同时看损失、保留比例和整句验证失败率，不能把前缀损失下降解释为整句稳定性改善。`full` 保留原始整句训练目标。新增检测参数和最短长度策略写入配置/检查点并在恢复时校验；旧策略检查点不能直接按新策略 `--resume`，应使用新的实验目录。

验证额外滚动 2 秒零源输入，按全体固定场景的音频合格率优先、失控率次优、全场景有界音频代价第三排序选模。原增益阶段连续 8 轮选模指标无改善即早停；全失败的轮次保留失败记录并计入早停。每个 `epoch-XXXX/` 包含训练和验证逐句日志、指标与完整检查点，`summary.json` 记录最佳检查点的相对路径。若所有轮次的验证均失败，该字段为 `null`。中断的轮次从头重跑。训练与验证期间测试场景仅做资产完整性检查。

## 原增益收敛修订（2026-12-05）

原增益参考索引对照发现：当前帧参考的“无失控”可能来自严重压低语音，不能据此更换默认索引。正式入口保留缓存参考，新增可选的工程渐进增益训练和防静音选模。建议新实验从头初始化：

```bash
conda activate roompre
python main.py --device cuda --engine parallel \
  --output experiments/formal-curriculum-v1 --lr 0.0001 \
  --max-grad-norm 10 --gain-curriculum 0.1,0.2,0.4,0.7,1
```

训练增益按阶段乘以上述系数；只有完整一轮的触发率 ≤1%、保留样点比例 ≥99%、无跳过句时，下一轮才升档。每个阶段仍使用完整长度目标；验证始终使用清单原增益。低档位增加独立停滞检测：默认 `--stage-patience 4`、`--stage-max-epochs 8`、`--stage-min-delta 0.002`，以句完成率和样点保留率的均值衡量改进。升档重置监控；停滞或预算耗尽时保存完整 epoch 后结束并记录原因，不自动强行升档。仍受 `--epochs` 总轮数约束。`summary.json` 的 `last_epoch_at_original_gain` 明确标记是否已在原增益训练过；到达最后档位不等于收敛。

2026-12-10 的 v2 选模逐句要求：完整运行未失控、归一化波形 RMSE <1、输出电平差至少为 `--min-output-db=-12` dB。音频合格率的分母始终为全部验证场景，合格率优先、失控率次优、全体场景有界音频代价第三排序。失败、不可评分和不合格句的有界代价为 1，合格句为 NRMSE；成功子集均值仅用于诊断，不再作为整份检查点的硬门槛。这是防止明显压低输出的工程门槛，不是音质认证或论文参数；同时记录可评分场景数，避免忽略失败案例。若没有合格检查点，最佳权重为 null。策略、课程和档位写入检查点，与旧策略不兼容；恢复本实验时须保持相同参数并加 `--resume`。

该实现提供可验证的训练路径，尚无全数据原增益收敛证据。不应把低增益成功、前缀 loss 下降或当前参考索引的零失败率单独当作修复成功。

## 调试与固定小批量实验

```powershell
conda activate NeuralKalmanAHS
python -m pip install -r requirements-debug.txt
python -B -m unittest discover -s tests -v
python -B -m src.debug_loop --config configs/debug.json
```

最后一条命令输出 JSON，包括种子、首个非零回传样点、有效输出长度和回传峰值。可用 `--output experiments/run01.json` 保存到新文件。

第 4 步已实现四种 KF/网络组合和两种参考索引。`python -B -m src.debug_processor` 打印首三帧独立手算对照；加 `--output experiments/新的文件名.json` 保存配置快照和完整轨迹。处理器配置见 `configs/processor.json`，接入方式见[状态契约](docs/processor_contract.md)。

第 5 步用现有合成清单复跑（输出目录必须尚不存在）：

```powershell
python -B -m src.train --manifest data/synthetic_step05/manifest.json --output experiments/my-step05-run
python -B -m src.review_training --run experiments/my-step05-run --output experiments/my-step05-run/review.json
python -B -m src.train --manifest data/synthetic_step05/manifest.json --resume experiments/my-step05-run/final.pt --steps 81 --output experiments/my-step05-resume
```

重新生成合成样本可用 `python -B -m src.data.make_smoke --output data/my-synthetic-step05`，然后改用新清单路径。训练配置见 `configs/train_smoke.json`，数据格式、有效窗、音频电平和恢复说明见[训练契约](docs/training_contract.md)。`--steps` 指累计优化步数。

[第 5 步记录](experiments/2026-11-21-step-05-training-review.md)保存合成激励与稀疏 FIR 上 80 步损失下降 70.15%、物理反馈梯度与恢复证据，同时记录了音频误差未普遍优于直通闭环、输出衰减、掩码饱和和长句 P 增长。

先读[原始计划](NeuralKalmanAHS_Python复现计划.md)，再读[架构](docs/architecture.md)和[文件索引](INDEX.md)。

## 固定样本过渡诊断（2026-12-10）

旧日志可使用 `python -m src.reassess_run --run experiments/formal-curriculum-v1 --output 新的报告.json` 重新评分，原指标和检查点不修改。v2 后验排名与旧 best_epoch 分开解释；小数量差异不构成泛化显著性证据。

`src.transition_trial --arm coarse|fine --output 新目录` 从同一 epoch 15 模型、全新 Adam 开始，各运行 10 次更新。训练池和验证池分别按历史完成/失败选择 4+4 条不同房间场景；两个试验共用场景和 batch 顺序。coarse 为 5 次 0.2、5 次 0.4；fine 为 0.2/0.25/0.3/0.35/0.4 各两次。每批一个轮换位置保留 0.1 倍增益回放。分层诊断小组不是总体代表性样本；更新数相同，但高增益曝光次数不同，这是课程策略对照而非单因素梯度实验。测试集不参与，不改变正式默认 gain schedule。
