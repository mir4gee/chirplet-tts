"""The learned part: phoneme ids -> how long each sound lasts -> 66 synth numbers per frame. Plain NumPy.

ids -> 8 numbers per symbol -> 24 -> two token blocks -> durations
    -> spread over frames -> two frame blocks -> 26 numbers -> 66 by a fixed cosine table
A block is a 5-wide convolution per channel, a normalisation and a small two-layer network, added to its input.

Two things a network this small cannot work out are given to it by rule:
  features  where a sound is in its phrase, and how the sentence ends (8 numbers; the 8x24 weights are learned)
  glide     near a boundary a frame leans towards the neighbouring sound (24 learned strengths)"""
import numpy as np
from scipy.special import erf

VOWELS = {14, 18, 21, 27, 33, 39, 50, 51, 54, 59, 60, 61, 62, 74, 100, 102, 128, 161, 162, 163, 164, 165}
BREAKS, ENDS = (4, 8, 10, 11, 12, 13), (4, 10, 13)       # ! , . : ; ?   and   ! . ?


def features(ids):
    ids = np.asarray(ids); n = len(ids); F = np.zeros((n, 8))
    syllable = np.cumsum([i in VOWELS for i in ids]).astype(float)
    F[:, 0] = np.arange(n) / max(n - 1, 1) - .5
    marks = [i for i in range(n) if ids[i] in BREAKS] or [n - 1]
    ends = [i for i in marks if ids[i] in ENDS]; a = 0
    for m in marks:
        b = m + 1 if m != marks[-1] else n
        k = np.arange(a, b); s = syllable[k]; end = next((ids[e] for e in ends if e >= m), 10)
        left = np.exp(-(s[-1] - s) / 2)                  # 1 at the last syllable of the phrase, fading backwards
        F[k, 1] = (k - a) / max(b - a - 1, 1) - .5
        F[k, 2] = np.exp(-(s - s[0]) / 2)
        F[k, 3] = left
        F[k, 4] = left * (ids[m] == 13)
        F[k, 5] = end == 4
        F[k, 6] = left * (ids[m] in (4, 10))
        F[k, 7] = np.log1p(s[-1] - s[0]) / 3
        a = b
    return F


def block(v, key, x):
    w = v[key + 'conv.weight'][:, 0]; pad = w.shape[1] // 2
    p = np.pad(x, ((pad, pad), (0, 0)))
    y = sum(p[k:k + len(x)] * w[:, k] for k in range(w.shape[1])) + v[key + 'conv.bias']
    y = (y - y.mean(1, keepdims=True)) / np.sqrt(y.var(1, keepdims=True) + 1e-5)
    y = y @ v[key + 'first.weight'].T + v[key + 'first.bias']
    y = y * .5 * (1 + erf(y / 2 ** .5))
    return x + y @ v[key + 'second.weight'].T + v[key + 'second.bias']


def tokens(v, ids):
    """States per symbol, and the predicted log(1 + frames) of each."""
    x = v['embedding.weight'][v['index'][ids]] @ v['proj.weight'].T + v['proj.bias'] + features(ids) @ v['feat.weight'].T
    for i in range(2): x = block(v, f'tokens.{i}.', x)
    return x, x @ v['duration.weight'][0] + v['duration.bias'][0]


def durations(v, ids, pace=1.):
    x, d = tokens(v, ids)
    return x, np.maximum(np.round(np.expm1(d) * pace), 1).astype(int)


def controls(v, x, d):
    i = np.repeat(np.arange(len(d)), d)
    a = (np.arange(len(i)) - (np.cumsum(d) - d)[i] + .5) / d[i]          # 0..1 through the sound
    here = x[i]; right = np.maximum(0, a - .5)[:, None]; left = np.maximum(0, .5 - a)[:, None]
    h = here + v['soft'] * (right * (x[np.minimum(i + 1, len(d) - 1)] - here) + left * (x[np.maximum(i - 1, 0)] - here))
    h = h + np.stack([a, np.log(d[i]) / 3], 1) @ v['position.weight'].T + v['position.bias']
    for k in range(2): h = block(v, f'frames.{k}.', h)
    return h @ v['head.weight'].T + v['head.bias']


def load(path):
    with np.load(path) as f: v = dict(f)
    v['index'] = np.zeros(256, int); v['index'][v['inventory']] = np.arange(len(v['inventory']))
    return v
