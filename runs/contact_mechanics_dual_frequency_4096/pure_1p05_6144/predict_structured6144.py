"""FFT-based Toeplitz matrix-vector product and adjoint for acoustic convolution."""
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft


class StructuredProduct:
    def __init__(self, mat):
        self.n = mat.shape[1]
        self.tail = mat[8000:].copy()
        self.fft_size = next_fast_len(15999)
        self.kernel = rfft(mat[:8000, 0], n=self.fft_size)
        raw = mat[:8000, 0]
        for j in range(1, self.n):
            offset = 8 * j
            assert np.array_equal(mat[:offset, j], np.zeros(offset))
            assert np.array_equal(mat[offset:8000, j], raw[:-offset])
        self.T = Adjoint(self)

    def __matmul__(self, v):
        up = np.zeros(8000)
        up[::8] = v
        sound = irfft(rfft(up, n=self.fft_size) * self.kernel, n=self.fft_size)[:8000]
        return np.r_[sound, self.tail @ v]


class Adjoint:
    def __init__(self, parent):
        self.parent = parent

    def __matmul__(self, y):
        p = self.parent
        corr = irfft(rfft(y[:8000], n=p.fft_size) * p.kernel.conj(), n=p.fft_size)
        return corr[:8000:8] + p.tail.T @ y[8000:]
