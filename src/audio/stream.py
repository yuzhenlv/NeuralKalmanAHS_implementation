import numpy as np


class Stream:
    def __init__(self, hop):
        self.hop = hop
        self.window = np.sqrt(np.hanning(2 * hop + 1)[:-1])
        self.previous = np.zeros(hop)
        self.tail = np.zeros(hop)

    def analyse(self, block):
        frame = np.concatenate((self.previous, block))
        self.previous = block.copy()
        return np.fft.rfft(self.window * frame)

    def synthesise(self, spectrum):
        frame = np.fft.irfft(spectrum, n=2 * self.hop) * self.window
        output = self.tail + frame[:self.hop]
        self.tail = frame[self.hop:]
        return output
