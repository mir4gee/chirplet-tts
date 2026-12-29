"""Sound from 66 numbers per frame. Nothing in this file is learned.

A frame is 256 samples at 24 kHz. Its 66 numbers are:
  0      pitch          f0 = 200 Hz * exp(0.5 * x)
  1      voicing        sigmoid(x) is how strongly the vocal cords sound
  2-41   harmonic bands log amplitude at 40 mel-spaced points, 0 to 12 kHz
  42-65  noise bands    log amplitude at 24 mel-spaced points, 0 to 12 kHz
Voiced sound is a sum of harmonics; breath and hiss are filtered noise."""
import numpy as np

RATE, HOP, HARMONICS = 24000, 256, 80
F0_REF, F0_SCALE = 200.0, 0.5
TOP = RATE / 2


def mel(f): return 2595 * np.log10(1 + np.asarray(f, float) / 700)
def centres(n): return 700 * (10 ** (np.linspace(0, mel(TOP), n) / 2595) - 1)


def band_weights(freqs, n):
    """[len(freqs), n] weights that read n mel-spaced bands at any frequency, by straight lines on the mel scale."""
    pos = np.clip(mel(freqs) / mel(TOP) * (n - 1), 0, n - 1)
    lo = np.minimum(pos.astype(int), n - 2)
    w = np.zeros((len(pos), n)); row = np.arange(len(pos))
    w[row, lo] = 1 - (pos - lo); w[row, lo + 1] = pos - lo
    return w


GRID = 512                                               # points between 0 and 12 kHz for the phase calculation
HARM_GRID = band_weights(np.arange(GRID + 1) * TOP / GRID, 40)
NOISE_GRID = band_weights(np.arange(HOP + 1) * TOP / HOP, 24)


def natural_phase(log_amp):
    """Phase a mouth-like resonator would add for this loudness curve (minimum phase, by the cepstrum)."""
    c = np.fft.irfft(log_amp, axis=1)
    fold = np.zeros(2 * GRID); fold[0] = fold[GRID] = 1; fold[1:GRID] = 2
    return np.fft.rfft(c * fold, axis=1).imag


def harmonics(h):
    frames = len(h); f0 = F0_REF * np.exp(F0_SCALE * h[:, 0]); order = np.arange(1, HARMONICS + 1)
    env = np.minimum(h[:, 2:42], 4) @ HARM_GRID.T
    phase = natural_phase(env)
    at = np.minimum(f0[:, None] * order / TOP * GRID, GRID); lo = np.minimum(at.astype(int), GRID - 1); mix = at - lo
    read = lambda z: np.take_along_axis(z, lo, 1) * (1 - mix) + np.take_along_axis(z, lo + 1, 1) * mix
    fade = np.clip((TOP - f0[:, None] * order) / 600, 0, 1)                      # nothing above the top frequency
    amp = np.exp(read(env)) * fade / (1 + np.exp(-h[:, 1:2]))
    turn = np.exp(1j * (read(phase) + np.pi * order * (order - 1) / HARMONICS))  # spread the peaks a little: less buzz
    wave = amp * turn
    # between frame centres, everything moves in straight lines
    n = np.arange(frames * HOP); t = np.clip((n + .5) / HOP - .5, 0, frames - 1)
    i = np.minimum(t.astype(int), max(frames - 2, 0)); j = np.minimum(i + 1, frames - 1); u = t - i
    cycle = np.cumsum(f0[i] * (1 - u) + f0[j] * u) / RATE
    out = np.empty(len(n))
    for a in range(0, len(n), 8192):
        s = slice(a, a + 8192); v = u[s, None]
        w = wave[i[s]] * (1 - v) + wave[j[s]] * v
        base = np.exp(2j * np.pi * cycle[s])[:, None]
        out[s] = (w * np.cumprod(np.repeat(base, HARMONICS, 1), 1)).real.sum(1)
    return out


def noise(h, seed):
    frames = len(h); size = 2 * HOP; rng = np.random.default_rng(seed)
    gain = np.exp(np.minimum(h[:, 42:], 4) @ NOISE_GRID.T) / HOP ** .5
    window = np.sin(np.pi * (np.arange(size) + .5) / size)                       # squares of overlapping windows add to one
    pieces = np.fft.irfft(np.fft.rfft(rng.normal(size=(frames, size)), axis=1) * gain, axis=1) * window
    out = np.zeros((frames + 1) * HOP)
    for k in range(2):
        out[k * HOP:(k + frames) * HOP] += pieces[:, k * HOP:(k + 1) * HOP].ravel()
    return out[HOP // 2:HOP // 2 + frames * HOP]


def render(h, seed=7):
    h = np.asarray(h, float)
    return harmonics(h) + noise(h, seed)
