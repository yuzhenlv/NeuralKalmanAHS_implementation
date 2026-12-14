# 数据流和状态归属

干声与近端 RIR 卷积产生目标 s。仿真器在每个 hop 读取已经播放的历史输出，经外部延迟、反馈 RIR 及增益形成回传 d。麦克风块 y=s+d 进入分析窗。处理器从当前麦克风谱和自己的状态得到 E；合成器释放已确定的时域输出。该输出写入历史供未来的 hop 读取。

调试驱动使用 NumPy 单句双精度实现作为数值对照。窗长为两倍 hop，使用周期 Hann 的平方根，分析与合成窗积在重叠区之和为 1。启动左侧补一个 hop 的零；接口输出时间轴比输入晚一个 hop。驱动返回给定仿真时段内的输出；离线整句需另行排空尾帧。外部延迟以样点计，可取非整 hop，最小值为一个 hop。

张量路径由 `src/audio/torch_stream.py` 的 `TorchStream` 和 `src/simulation/torch_loop.py` 的 `simulate_torch` 实现。前者显式保存前一分析块和合成尾部；后者在每个 hop 仅保留 `delay + len(feedback_ir) - 1` 个播放历史样点，因此不会读取本 hop 的输出。`lengths` 屏蔽批内填充。函数会处理末尾零填充块，再处理一个零 hop 以完成最后一次重叠；返回张量中每句的有效输出前缀由 `output_lengths = lengths + hop` 标记，其余尾部不可用于损失或评价。

src/data 只产生外部场景；src/simulation 持有真实反馈响应；src/models 可读麦克风谱、处理器状态以及可获取的实际播放谱 X，不可读取真实反馈 RIR。物理播放使用合成后的 E。网络估计的参考 R 只在滤波器内部使用。张量闭环的 `step_with_context=True` 提供延迟/增益后的 X 和逐句 active，已与四种处理器组合接通。信号图、帧顺序与可复跑配置见 [processor_contract.md](processor_contract.md)。

第 5 步由 `src/data/manifest.py` 校验场景并按 G/D/采样率分组，`src/training.py` 从每句初始状态展开完整可微闭环，对处理器 E 与目标 S 的完整窗幅度差求均值；仅诊断数据脱离计算图。`src/train.py` 管理固定 batch、Adam、日志与保存恢复；`src/review_training.py` 独立运行对照闭环，另测最终合成音频误差。数据、电平、损失有效区及恢复边界见 [training_contract.md](training_contract.md)。
