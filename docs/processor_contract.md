# 第 4 步处理器状态契约

实现：[`Processor`](../src/models/processor.py)。可执行默认配置：[`configs/processor.json`](../configs/processor.json)。逐项数值、缓存读写与替身 h/c 轨迹：[`2026-11-20-step-04-trace.json`](../experiments/2026-11-20-step-04-trace.json)。

## 调用及四种组合

```python
from src.models.processor import Processor, ProcessorConfig

processor = Processor(ProcessorConfig.from_json("configs/processor.json")).double()
state = processor.initial_state(batch_size=2)
E, next_state = processor.step(Y, state, playback_reference=X, active=active)
# 诊断时多返回一个张量字典，包含本帧实际读/写值及 h/c：
E, next_state, trace = processor.step_with_trace(Y, state, playback_reference=X, active=active)
```

Y、E、X 为复数 `[B,F]`。实数状态随模型的 dtype/device 创建，先 `.double()` 或 `.to(device)`，再初始化状态；默认 CPU float32/complex64。调用方保存返回的状态，模块内部不保存句子缓存，也不会原地修改传入状态或截断计算图。

| variant | KF 使用的参考 | 下一帧观测/过程方差 |
|---|---|---|
| `kf` | 实际播放谱 X；或显式指定旧调试参考 | 传统指数平滑 |
| `reference_only` | NNR 预测的参考 | 传统指数平滑 |
| `covariance_only` | 实际播放谱 X；或显式指定旧调试参考 | 两个独立网络 |
| `full` | NNR 预测的参考 | 两个独立网络 |

没有学习参考的组合必须提供 `playback_reference`，除非设置 `traditional_reference=previous_residual`。无处理对照直接使用 `lambda Y: Y`，不属于这四种 KF 组合。

## 默认配置的来源和边界

| 配置 | 当前值 | 分类 |
|---|---|---|
| NNR / 方差网宽度 | 2×300 / 65，sigmoid | 按根目录计划整理的论文结构 |
| A、α、λ | 0.9999、0.5、0.9 | 根目录计划的传统 KF 设置；各消融共用 |
| 参考索引 | `algorithm3_cache` | 按计划选择算法 3；式 (12) 作为待验对照 |
| W、R、上一帧 E、三网 h/c | 0 | 工程初始化；上一帧 E 即 E[-1] |
| P、Ψss、ΨΔΔ | 1、1、0.001 | 沿用 NumPy 调试初始化，工程默认 |
| 分母保护 | `max(P * abs(R)^2 + Ψss, 1e-12)` | 与 NumPy 对齐；不是给分母加 ε |
| 特征归一化 | 正式数据用训练集拟合的全局谱尺度 | 工程选择；同一尺度作用于 Y/R/E/X，非逐句 RMS 归一化 |
| Ψss/ΨΔΔ 网络输出倍率 | 1 / 1 | 工程默认；更改倍率必须登记尺度消融 |
| 网络初始化 | PyTorch 模块默认，seed=20261120 | 工程选择；构造器恢复调用方 RNG 状态 |
| 传统参考 | `aligned_playback` | 对采样级闭环的工程时间对齐；见下文 |

全局 `spectrum_scale` 由数据准备阶段从训练目标拟合并写入 `assets.json`；正式训练入口将该值注入配置。Y、播放参考 X、内部/网络参考 R 和残差 E 在处理器内部除以该尺度，初始 R 与 Ψss、分母下限分别除以尺度和尺度平方，ΨΔΔ/W 不变。外部返回的 E 恢复原谱单位，因此播放路径与真实增益不被归一化改变。`step_with_trace` 的谱量轨迹处于内部归一化单位；帧计数、网络状态以及输出 E 仍遵守各自原契约。单元尺度 1.0 用于合成冒烟/调试；正式入口拒绝非全局模式，并以训练资产中的值替换配置占位值。每句不做 RMS 归一化。

## 两种参考索引及缓存含义

以零基帧号 m 表示当前有效调用，进入时有 W_m、P_m、Ψss_m、ΨΔΔ_m、E_{m-1} 及三个网络的 `(h,c)_m`。

`algorithm3_cache`：

1. 使用缓存 R_m 与旧方差求 E_m、K_m、W_{m+1}、P_{m+1}。
2. NNR(Y_m,E_m) 的掩码乘 Y_m，写 R_{m+1}。
3. NNΨ1(abs(E_m))、NNΨ2(abs(W_m)) 写 Ψss_{m+1}、ΨΔΔ_{m+1}。NNΨ2 始终读取旧 W_m。
4. 各网的 h/c 只推进一次，写入下一个状态；保存 E_m。

`equation12_current`：先调用 NNR(Y_m,E_{m-1}) 得 R_m，再执行同一 KF 与方差更新。`state.reference` 在返回时保存本次 R_m 供诊断，下次重算，不将它当作 R_{m+1} 使用。两模式的协方差均滞后一帧，初始条件和其他参数相同。

传统方差支路使用 `λ Ψss_m + (1−λ) abs(E_m)^2` 和 `λ ΨΔΔ_m + (1−λ)(1−A²) abs(W_m)^2`，也读取旧 W_m。未启用的网络状态为 `None`。`reference_index` 只影响学习参考的两个组合。

`active` 为 bool `[B]`：假值条目输出 0，全部谱缓存、h/c 和帧计数保持不变。`frame[B]` 是每条录音已消费的有效调用数，暂停后可恢复；它不是全局采样时钟。每条新录音重新初始化，禁止继承前句状态。

## 实际播放参考与内部参考的位置

```mermaid
flowchart LR
    U[干声 u] --> HS[近端 RIR h_s]
    HS --> S[目标 s]
    S --> SUM[麦克风 y = s + d]
    SUM --> ANA[因果 STFT 得 Y]
    ANA --> KF[处理器：E = Y - R W]
    KF --> SYN[WOLA 合成 e_out]
    SYN --> DG[外部延迟 D 与增益 G]
    DG --> X[实际播放 x]
    X --> FB[反馈 RIR h_fb]
    FB --> SUM
    X --> AX[同一时间轴 STFT 得 X]
    AX --> REF[传统参考选择器]
    REF --> KF
    ANA --> NNR[NNR 内部参考]
    KF --> NNR
    NNR --> KF
```

NNR 图中的环经由上述帧缓存或 E_{m-1} 实现，不能形成同一帧的代数环。只有合成 E 的时域输出被实际播放，NNR 参考不直接送往扬声器。

本项目采样轴上 `x[t] = G * e_out[t-D]`，`d = h_fb * x`。`e_out` 已含 WOLA 的一个 hop 延迟，D 只表示外部延迟。`aligned_playback` 使用与 Y 相同分析窗覆盖的 x 的谱 X：不再次乘 G，不再次插入 D 或额外一个 hop，也不向处理器暴露真实 h_fb。测试在 D=8 和 D=11、hop=8 下由历史输出独立重建 x，逐帧核对 X，包括首三帧。

论文第 II-B 节记作 R_m=X_{m−1}，算法 1 又将延迟、增益后的播放用于下一次麦克风构造。上述采样级对齐是本工程对该描述的具体解释，不能仅凭符号再加一帧延迟；与作者实现的帧编号是否完全等价仍待确认。[作者论文](https://haozhang6720.github.io/doc/papers/AHS_journal_2024.pdf)

旧调试 `previous_residual` 使用 E_{m−1}，没有显式计入实际 G/D，保留用于与 NumPy `Kalman.step` 的逐帧回归。正式消融必须登记参考来源，不能混合这两种传统参考。

## 与张量闭环连接

```python
from src.simulation.torch_loop import simulate_torch

def run_sentence(target, feedback_ir, delay, gain, hop, lengths):
    state = processor.initial_state(target.shape[0])

    def process_frame(Y, **context):
        nonlocal state
        E, state = processor.step(Y, state, **context)
        return E

    return simulate_torch(target, feedback_ir, delay, gain, hop, process_frame,
                          lengths=lengths, step_with_context=True)
```

`step_with_context=True` 让闭环在计算当前输出前，读取播放历史、分析实际播放谱，并传入 `playback_reference` 与逐句 `active`。原单参数回调保持可用。返回的 `playback` 用于核对 G/D。新参考分析器只持前一块 x，不改动麦克风合成缓存。

非空长度 L 需处理 `ceil(L/hop)+1` 帧，包括最后一帧 WOLA 重叠；短句之后停止推进处理器状态。L=0 时不推进。`output_lengths=L+hop` 是输出时间轴上的前缀长度；与目标对应的时域区间是 `[hop, hop+L)`。最后一次 WOLA 重叠中仍包含这段有效输出，不能因为输入补零就整帧丢弃。第 5 步训练只在完整目标窗 `m>=1` 且 `(m+1)hop<=L` 计算谱损失，不纳入启动/不完整窗、WOLA 排空帧及更长的声学反馈尾音；这不改变合成音频应完成最后一次重叠的要求。详见 [训练与恢复契约](training_contract.md)。
