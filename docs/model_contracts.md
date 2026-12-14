# 模型契约

已实现 `Processor.step(Y,state)→(E,next_state)`。批处理形状为 [B,F]，Y、R、W、E 为复数，P、Ψss、ΨΔΔ 为实数。每句初始化独立状态。新处理器的传统参考默认采用延迟、增益后的实际播放谱；旧调试前帧残差参考保留为显式回归选项。接口、两种参考索引、四种组合、有效帧语义和论文帧号待验点见 [processor_contract.md](processor_contract.md)。

| 模块 | 本帧输入 | 写入下一帧 |
|---|---|---|
| NNR | 拼接 abs(Y)、abs(E)，两层 LSTM，每层 300，再线性投影与 sigmoid | 掩码乘当前复数 Y 得 R；保留 Y 相位为工程选择 |
| NNΨ1 | abs(E)，65 单元 LSTMCell，线性投影与 sigmoid | 观测方差 Ψss |
| NNΨ2 | abs(W)，取更新前权重，独立 65 单元 LSTMCell、线性投影与 sigmoid | 过程方差 ΨΔΔ |

三个分支各自保存隐状态与细胞状态。初版使用缓存参考与方差完成 Kalman 更新后，再准备下一帧缓存。式 (12) 的当前麦克风参考另设索引对照。损失取有效时频点的 MAE(abs(E),abs(S))，在完整句末联合更新。比较传统 KF、仅学习参考、仅学习方差、完整模型时复用同一个逐帧更新函数。

## 已实现的网络接口（第 3 步）

`src/models/networks.py` 提供下列逐帧接口。`active[B]` 可选；为 `False` 的条目保持旧 LSTM 状态，调用方必须用自己的有效帧掩码排除其输出。

| 类 | 调用 | 返回状态 |
|---|---|---|
| `ReferenceNet` | `mask, next_state = net(Y, E, state, active=...)`；`net.masked_reference(Y, mask)` 得复数参考 | `(h,c)`，各 `[2,B,300]` |
| `ObservationCovNet` | `psi_ss, next_state = net(abs(E), state, active=...)` | `(h,c)`，各 `[B,65]` |
| `ProcessCovNet` | `psi_delta, next_state = net(abs(W_old), state, active=...)` | `(h,c)`，各 `[B,65]` |

两个协方差网络从同一个 `CovarianceNet` 定义派生，但必须分别创建实例；测试会检查其参数对象没有重叠。三个输出都直接经 sigmoid，因此范围为 `[0,1]`。其物理尺度尚未由真实数据标定，必须按交接文档的第 4、5 步冻结初始 P/Ψ 和特征/音频尺度。
