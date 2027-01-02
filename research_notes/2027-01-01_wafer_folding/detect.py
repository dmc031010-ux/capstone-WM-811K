"""Known tools for an unknown period, on the same standardised residual r = (fail - local rate) / sd."""
import numpy as np


def acf(res, var):
    """largest normalised autocorrelation over lags up to 8 dies (lags of one die or less excluded)"""
    n, h, w = res.shape
    v = var > 0
    r = np.where(v, res / np.sqrt(np.maximum(var, 1e-6)), 0).astype(np.float32)
    s = (h + 8, w + 8)
    f, g = np.fft.rfft2(r, s), np.fft.rfft2(v.astype(np.float32), s)
    c, m = np.fft.irfft2(f * f.conj(), s), np.fft.irfft2(g * g.conj(), s)
    z = (c / np.sqrt(np.maximum(m, 1)))[:, :9][:, :, np.r_[0:9, -8:0]]
    z[:, :2, [0, 1, -1]] = -9
    return z.reshape(n, -1).max(1)


def fft(res, var):
    """largest power among waves with a period of at most 9 dies along at least one axis"""
    v = var > 0
    r = np.where(v, res / np.sqrt(np.maximum(var, 1e-6)), 0).astype(np.float32)
    p = np.abs(np.fft.rfft2(r, (128, 128))) ** 2 / v.sum((1, 2))[:, None, None]
    fy, fx = np.abs(np.fft.fftfreq(128))[:, None], np.fft.rfftfreq(128)[None]
    return p[:, np.maximum(fy, fx) >= 1 / 9].max(1)
