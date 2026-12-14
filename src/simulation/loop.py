import numpy as np

from src.audio.stream import Stream


def simulate(target, feedback_ir, delay, gain, hop, step):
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
        playback[prefix + start:prefix + start + hop] = output[block]
    return output, feedback
