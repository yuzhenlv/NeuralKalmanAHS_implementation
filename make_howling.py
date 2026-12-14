import wave
import json
import numpy as np
from scipy.io import loadmat
from scipy.io import wavfile
from scipy.signal import resample_poly, fftconvolve, butter, sosfilt
from math import gcd
from src.audio.stream import Stream


class PlaybackHighpass:
    def __init__(self, sample_rate, cutoff_hz=100, order=2):
        self.sos = butter(order, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
        self.state = np.zeros((len(self.sos), 2))

    def __call__(self, block):
        output, self.state = sosfilt(self.sos, block, zi=self.state)
        return output


def estimate_onset(feedback, target, sample_rate):
    """Heuristic, not a paper metric: four growing, narrowband, dominant frames."""
    window = int(0.1 * sample_rate)
    stride = window // 2
    rows = []
    run = []
    for start in range(0, len(feedback) - window + 1, stride):
        block = feedback[start:start + window]
        power = abs(np.fft.rfft(block * np.hanning(window))) ** 2
        peak = int(np.argmax(power))
        concentration = power[max(0, peak-1):peak+2].sum() / max(power.sum(), 1e-300)
        rms = float(np.sqrt(np.mean(block ** 2)))
        source_rms = float(np.sqrt(np.mean(target[start:start + window] ** 2)))
        row = dict(time_s=start/sample_rate, frequency_hz=peak*sample_rate/window, rms=rms)
        eligible = concentration >= 0.4 and rms > max(source_rms, 1e-8)
        continuous = run and abs(row['frequency_hz']-run[-1]['frequency_hz']) <= 20 and rms >= run[-1]['rms'] * 10**(0.5/20)
        if eligible:
            run = run + [row] if continuous else [row]
        else:
            run = []
        rows.append(row)
        if len(run) >= 4:
            return dict(detected=True, onset_s=run[0]['time_s'], confirmed_s=(start+window)/sample_rate,
                        frequency_hz=float(np.median([r['frequency_hz'] for r in run])))
    return dict(detected=False, onset_s=None, frequency_hz=None)


def simulate(target, feedback_ir, delay, gain, hop, step, *, playback_filter=None):
    """Simulate complete hops. Delay excludes analysis/synthesis latency."""
    if hop <= 0 or delay < hop or len(target) % hop or not len(feedback_ir):
        raise ValueError("Require full hops, nonempty RIR and delay >= hop.")
    stream = Stream(hop)
    output = np.zeros(len(target))
    feedback = np.zeros_like(output)
    # A zero prefix accounts for the delay and the FIR history at startup.
    prefix = delay + len(feedback_ir) - 1
    playback = np.zeros(prefix + len(target))
    for start in range(0, len(target), hop):
        block = slice(start, start + hop)
        history = playback[start:start + hop + len(feedback_ir) - 1]
        feedback[block] = gain * np.convolve(history, feedback_ir, mode="valid")
        spectrum = stream.analyse(target[block] + feedback[block])
        output[block] = stream.synthesise(step(spectrum))
        playback[prefix + start:prefix + start + hop] = (
            output[block] if playback_filter is None else playback_filter(output[block])
        )
    return output, feedback


fs, hop = 16000, 64
mat = loadmat(
    "data/RIR1201/train_00002.mat",
    simplify_cells=True,
)
assert mat["fs"] == 48000

# 沿用项目的截尾及 48 kHz → 16 kHz 转换
rt60 = float(mat["targetRT60"])

def convert_rir(field):
    raw = np.asarray(mat[field], dtype=np.float64)
    assert raw.ndim == 1 and np.isfinite(raw).all() and np.max(np.abs(raw)) > 0
    onset = int(np.argmax(np.abs(raw) >= 0.01 * np.max(np.abs(raw))))
    keep = min(raw.size, int(np.ceil(onset + (rt60 + 0.2) * 48000)))
    return (3 * resample_poly(raw[:keep], 1, 3, window=("kaiser", 5.0))).astype(np.float32)

rir = convert_rir("rir_speaker_to_mic")

# 工程试听设置：按路径频响峰值选择增益，促进反馈增长。
# 保留 RIR 本身幅度；该增益不视为论文固定参数。
peak_response = np.max(np.abs(np.fft.rfft(rir, 131072)))
gain = 1.5 / peak_response

# 指定语音作为干声，经说话人到麦克风路径形成目标 s。
source_path = "data/aishell1_s0002_s0015_v2/speech/BAC009S0002W0123.wav"
#source_path = "data/aishell1_s0002_s0015_v2/speech/BAC009S0002W0177.wav"

source_rate, source = wavfile.read(source_path)
if source.dtype == np.uint8:
    source = (source.astype(np.float64) - 128) / 128
elif np.issubdtype(source.dtype, np.signedinteger):
    source = source.astype(np.float64) / (2 ** (source.dtype.itemsize * 8 - 1))
else:
    source = source.astype(np.float64)
if source.ndim == 2:
    source = source.mean(axis=1)
if source_rate != fs:
    divisor = gcd(source_rate, fs)
    source = resample_poly(source, fs // divisor, source_rate // divisor)
assert np.isfinite(source).all() and np.max(np.abs(source)) > 0
target = fftconvolve(source, convert_rir("rir_human_to_mic"))
# 保留卷积尾部，并补齐完整 hop。
target = np.pad(target, (0, (-len(target)) % hop))

# 工程设备模型：二阶 Butterworth，100 Hz；跨 hop 保留状态。
device = PlaybackHighpass(fs, cutoff_hz=100, order=2)
output, feedback = simulate(
    target,
    rir,
    delay=3200,  # 0.2 秒，另有现有 STFT 的分析合成延迟
    gain=gain,
    hop=hop,
    step=lambda spectrum: spectrum,
    playback_filter=device,
)
onset = estimate_onset(feedback, target, fs)
print('onset estimate (100 ms window, 10 Hz bins):', json.dumps(onset))
with open('howling_train_00001.json', 'w', encoding='utf-8') as report:
    json.dump(dict(highpass_hz=100, highpass_order=2, gain=float(gain), onset=onset,
                   criterion='4 frames: >=0.5 dB growth per 50 ms, frequency drift <=20 Hz, '
                   '3-bin power fraction >=0.4, feedback RMS > target RMS and 1e-8'), report, indent=2)
audio = target + feedback
assert np.isfinite(audio).all(), "闭环出现非有限值"

# 先淡出，再按整段最大绝对峰值统一归一化。
# 不逐帧归一化：保留反馈增长包络；不改变闭环内部信号。
raw_peak = float(np.max(np.abs(audio)))
audio[-800:] *= np.linspace(1, 0, 800)
whole_peak = float(np.max(np.abs(audio)))
export_scale = 0.15 / max(whole_peak, 1e-12)
audio *= export_scale
print(f"raw_peak = {raw_peak:.6g}, export_scale = {export_scale:.6g}")

with wave.open("howling_train_00001.wav", "wb") as f:
    f.setnchannels(1)
    f.setsampwidth(2)
    f.setframerate(fs)
    f.writeframes((audio * 32767).astype("<i2").tobytes())

print(f"gain = {gain:.4f}")
print(f"source = {source_path}, duration = {len(audio) / fs:.3f} s")
print("已保存 howling_train_00001.wav")
