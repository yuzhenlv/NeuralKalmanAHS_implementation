# 文件索引

| 位置 | 内容 |
|---|---|
| [已知系数与 KF 对照](experiments/coefficient-probe-20261214/)、[入口](src/coefficient_probe.py)、[测试](tests/test_coefficient_probe.py) | 四句零延迟短脉冲；真实系数、前半段拟合/后半段评估、上一轮两种子训练前后 KF、真实系数初始化 KF。状态见该目录 progress.json。 |
| [短路径—长混响最终结果](experiments/path-learnability-20261214/report.md) | 六组各完成 40 步。零延迟短脉冲的残差比中位数 1.120/1.125，保留主峰延迟 1.621/1.636，长 RIR 1.745/1.766；最简单路径仍有两句未优于直通，下一步先查已知系数抵消与 KF 更新。 |
| [短路径—长混响实验](experiments/path-learnability-20261214/)、[入口](src/path_learnability.py)、[确定性测试](tests/test_path_learnability.py) | §6.1 第 5 项机制探针，四句训练、两个种子，零延迟脉冲/主峰延迟脉冲/原始长 RIR 三组，40 次固定输入更新。实际运行状态见该目录 progress.json。 |
| [双种子最终报告](experiments/ahs-review-20261213/report.md)、[筛选结果](experiments/ahs-review-20261213/screen.json)、[代码补丁](experiments/ahs-review-20261213/changes.diff) | P3 的 A/B/C 共 240 次有效更新，原增益合格数均为 3/32。B、C 均未通过扩样或千句确认门槛。 |
| [冻结权重逐场景得失](experiments/ahs-review-20261213/paired_outcomes.json)、[播放参考探针](experiments/ahs-review-20261213/reference_probe.json)、[回放音频](experiments/ahs-review-20261213/audio/) | P2 已运行 13 个条件 × 32 句。原始直通 0 条合格，原增益 epoch 9 / 15 各 3 条；只给直通加高通仍为 0 条，模型配同一高通分别为 6 / 5 条。 |
| [12 月 13 日实验报告](experiments/ahs-review-20261213/report.md)、[分组回放](experiments/ahs-review-20261213/paired.csv)、[阶段记录](experiments/ahs-review-20261213/progress.json) | 16 轮重排、全训练/验证资产核验、原增益/低增益/高通/关反馈配对、固定输入与闭环可学习性。 |
| [实验入口](src/ahs_experiment.py)、[尾声诊断](src/tail_diagnostics.py)、[计数修复证据](experiments/ahs-review-20261213/parity.json) | 观察尾段可触发，训练标签仅覆盖目标内完整帧。真实失败场景修复前后输出 SHA-256 相同。 |
| [预训练对照结果](experiments/2026-12-11-pretraining/comparison.json)、[曲线](experiments/2026-12-11-pretraining/comparison.png)、[固定输入音频检查](experiments/2026-12-11-pretraining/fixed-input-audio.json) | 同一随机初始化，4 训练/8 验证，直接闭环 40 次 vs 固定输入 20 次＋闭环 20 次；验证完整运行 0/8→3/8，但音频合格均 0，尚未解决收敛 |
| [固定输入模块](src/offline_pretraining.py)、[实验入口](src/pretraining_trial.py)、[测试](tests/test_offline_pretraining.py) | 针对 NeuralKalmanAHS 的工程预训练，不是 HybridAHS_v1；独立完美输出物理仿真与首三帧核验；[89 项回归](experiments/2026-12-11-pretraining/tests-cpu.txt)中 88 项通过，跳过的 1 项 [CUDA 补测通过](experiments/2026-12-11-pretraining/tests-cuda.txt) |
| [12 月 11 日轨迹诊断](experiments/2026-12-11-trajectory/comparison.json)、[逐帧图](experiments/2026-12-11-trajectory/trajectory.png)、[过程噪声对照](experiments/2026-12-11-trajectory-q001/report.json) | 同一 epoch 15 权重，3 个固定失败场景和 1 个成功对照，共 24 次回放；未发现卷积/缓存/更新公式不一致，反馈抵消不足；Q 缩小到 1% 未减少失败 |
| [轨迹工具](src/audit_trajectory.py)、[绘图](src/plot_trajectory.py)、[确定性测试](tests/test_audit_trajectory.py)、[85 项测试](experiments/2026-12-11-trajectory/tests.txt) | 保存 Y/R/E/X、真实反馈、W/P/K/协方差；独立卷积、零反馈、首三帧、长 RIR、触发 hop 对照；85 项含 CUDA 全通过，真实反馈仅用于诊断 |
| [稳定性修订试验结果](experiments/2026-12-05-stability-fix/report.json) | 两句固定批次、8 次低增益更新、四档增益扫描和三项推理敏感性检查；非完整训练/消融验收 |
| [梯度保护](src/optimization.py)、[稳定性试验](src/stability_review.py)、[保护测试](tests/test_optimization.py) | 全局范数裁剪、权重热启动与新 Adam、全场景覆盖及固定公共前缀评分；工程参数与论文设置分开记录 |
| [缓存参考训练对照](experiments/2026-12-05-reference-cache/report.json)、[当前参考训练对照](experiments/2026-12-05-reference-current/report.json)、[77 项测试](experiments/2026-12-05-convergence-tests.txt) | 原增益独立初始化训练各 12 次；当前参考零失败伴随近静音，已拒绝作为修复方案 |
| [增益课程](src/curriculum.py)、[课程测试](tests/test_curriculum.py)、[独立索引对照](src/reference_trial.py) | 训练专用增益升档、档位恢复、原增益验证及防静音选模；保留论文设置与工程策略的边界 |
| [12 月 10 日增益过渡结果](experiments/2026-12-10-next-step/comparison.json)、[阶段回放](experiments/2026-12-10-next-step/stage-replay.json)、[81 项测试](experiments/2026-12-10-next-step/tests.txt) | 同检查点、同样本、同更新预算；细过渡未改善固定小组完成/合格数，未启动完整重训 |
| [固定总体选模](src/selection.py)、[旧日志重评](src/reassess_run.py)、[增益过渡试验](src/transition_trial.py)、[v2 测试](tests/test_selection.py) | 逐句合格率、全场景有界代价、阶段停滞监控；[重评证据](experiments/2026-12-10-next-step/reranking.json) |
| README.md、AGENTS.md | 启动命令、开发约定 |
| [main.py](main.py)、[正式训练测试](tests/test_formal_training.py) | 正式整轮训练、幅值/持续 RMS 增长检测、按分支依赖限制最短前缀、冻结验证集选模与按 epoch 恢复；[策略说明](docs/training_contract.md#正式入口的失控检测与最短训练长度) |
| [CUDA 并行基准](experiments/2026-12-04-parallel-benchmark.json) | RTX 3090 短片段与真实完整首批四句的新旧后端耗时、显存、触发位置、损失与梯度对照 |
| [训练保护修订实测](experiments/2026-12-03-training-guards.json) | 55 项 CPU 测试、真实首批 4 句的梯度与检测原因；记录新旧截断范围导致的损失差异，非模型效果提升证据 |
| [src/fast_training.py](src/fast_training.py)、[并行对照测试](tests/test_fast_training.py)、[基准工具](src/benchmark_training.py) | 异构多句并行、设备内检测、无重放前缀、批量同步检查；性能与恢复边界见训练契约 |
| configs/debug.json、configs/neural.json、configs/processor.json、configs/train_smoke.json、requirements-debug.txt | 调试、网络、处理器与合成训练配置及依赖 |
| src/debug_loop.py | 装配场景、处理器并输出诊断结果 |
| src/models/processor.py、src/debug_processor.py | 四种组合、两种参考索引、显式状态和首三帧独立数值对照 |
| src/audio/stream.py、src/audio/torch_stream.py | NumPy 与批量可微的双帧重叠分析合成 |
| src/data/scene.py、src/simulation/loop.py、src/simulation/torch_loop.py | 合成目标及 NumPy/张量因果播放回传 |
| src/models/kalman.py、src/models/networks.py | NumPy/张量 KF，以及三个有状态神经网络分支 |
| tests/test_core.py、tests/test_torch_kalman.py、tests/test_torch_stream_loop.py、tests/test_networks.py | NumPy 基线、张量 KF、流式闭环和网络规格测试 |
| docs/architecture.md、docs/model_contracts.md | 模块边界与模型状态 |
| docs/processor_contract.md、tests/test_processor.py | 第 4 步状态/尺度契约、信号图和验收测试 |
| src/data/manifest.py、src/data/make_smoke.py、data/synthetic_step05/manifest.json | 数据契约、切分/哈希校验、显式电平与合成训练样例 |
| [src/data/synthesize.py](src/data/synthesize.py)、[说话人独立数据版本](data/aishell1_speaker_disjoint_v1/)、[旧逐句版本](data/aishell1_s0002_s0015_v2/) | 10/2/2 位说话人独立切分；有效句 3,063／657／655；RT60 + 200 ms 尾部的 RIR；训练集谱尺度 0.951607。仍有 1,349 条路径通带误差高于 0.1 dB，详见[协议与质检](docs/data_protocol.md)。 |
| [14 人运行记录](experiments/2026-12-03-s0002-s0015/report.md) | 房间与原句隔离核验、真实训练场景直通扫描和随机初始化的小批量实验 |
| [第 1 轮场景清单](data/aishell1_rir1201_v1/manifest-epoch-0001.json)、[真实语音运行记录](experiments/2026-12-03-real-run/report.md) | 两名训练说话人的逐轮重配、真实 IR 边界诊断、直通增益扫描和整句课程训练 |
| src/training.py、src/train.py、src/review_training.py、tests/test_training.py | 整句闭环训练、物理梯度核验、保存恢复、逐句复盘与测试 |
| docs/training_contract.md | 第 5 步数据格式、有效窗/尾部政策、日志、复跑与恢复约定 |
| docs/data_protocol.md、docs/metrics.md | 数据划分和配对评价 |
| docs/roadmap.md、docs/新工作交接与分步编码.md | 实际进度、交付物、退出条件与下一次工作入口 |
| experiments/2026-11-15-step-00-01.md | 第 0/1 步的环境、命令、误差和下一步记录 |
| experiments/2026-11-15-step-02-streaming-loop.md | 第 2 步流式闭环的时序、误差和下一步记录 |
| experiments/2026-11-15-step-03-networks.md | 第 3 步网络规格、分位数和下一步记录 |
| experiments/2026-11-20-step-04-processor.md、experiments/2026-11-20-step-04-trace.json | 第 4 步记录、配置快照、首三帧全部读写值与数值误差 |
| experiments/2026-11-21-step-05-training-review.md、experiments/2026-11-21-step-05-tests.txt | 最新交接：第 5 步工程/合成验收、42 项测试、质量问题及对策 |
| experiments/2026-11-20-step-05-verified/、experiments/2026-11-20-step-05-resume/ | 主验收 80 步及续训 81 步的配置/环境/清单/梯度/权重/音频；verified/review.json 保存逐句对照 |
| experiments/2026-11-20-step-05-smoke/ | 首次合成训练记录，主结论以 verified 重跑为准 |
| data/manifests、experiments、checkpoints | 数据清单、实验记录和权重的存放约定 |
`n试听入口：`make_howling.py` 使用 `data/RIR1201/train_00001.mat` 生成 `howling_train_00001.wav`，仅依赖 NumPy/SciPy 和已有闭环。

make_howling.py 当前声源：data/aishell1_s0002_s0015_v2/speech/BAC009S0002W0122.wav；采用 train_00001.mat 双路径。

make_howling.py 导出：末尾淡出后按整段最大绝对峰值缩放至 0.15，并打印原峰值和缩放系数。
