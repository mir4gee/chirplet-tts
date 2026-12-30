"""Text -> audio, one sentence at a time, plus a rule-made cough."""
import re
import numpy as np
from scipy import signal
from . import net, text as reader
from .synth import RATE, centres, render

LOW_CUT = signal.butter(2, 75, 'highpass', fs=RATE, output='sos')
ENVELOPE = signal.butter(2, 25, fs=RATE, output='sos')


def finish(x, level=.12):
    x = signal.sosfilt(LOW_CUT, x)
    x = np.tanh(x * .13 / max(x.std(), 1e-6))
    return x * level / max(x.std(), 1e-6)


def brighten(h, db):
    """Move loudness to where consonants are (2 to 5 kHz), which noise hides first. The overall level stays the same."""
    lift = lambda n: np.interp(np.log2(np.maximum(centres(n), 40)), np.log2([40, 150, 300, 2000, 5000, 12000]), np.array([-.5, -.33, 0, 1, 1, .3]) * db) * np.log(10) / 20
    return np.concatenate([h[:, :2], h[:, 2:42] + lift(40), h[:, 42:] + lift(24)], 1)


def even(x, power=.4):
    """Quiet sounds up, loud ones down, at the same overall level."""
    loud = np.sqrt(np.maximum(signal.sosfiltfilt(ENVELOPE, x * x), 1e-9)); top = np.percentile(loud, 95)
    return x * (np.maximum(loud, top * .05) / top) ** -power


def speak(voice, ids, pace=1., bright=0., noisy=False):
    """noisy: for a noisy place; brighter and more even."""
    ids = np.asarray(ids)
    missing = set(ids.tolist()) - set(voice['inventory'].tolist())
    if missing: raise ValueError(f'This voice does not know symbols {sorted(missing)}')
    x, d = net.durations(voice, ids, pace)
    x = render(brighten(net.controls(voice, x, d), 12 if noisy else bright))
    return finish(even(x) if noisy else x)


def sentences(text, most=18):
    """Sentences; a long one is cut at a comma where possible."""
    for line in re.split(r'(?<=[.!?])["\'”’]*\s+', text.strip()):
        words = line.split()
        while len(words) > most:
            cut = max([i + 1 for i, w in enumerate(words[:most]) if i >= 4 and w[-1] in ',;:'], default=most)
            yield ' '.join(words[:cut]); words = words[cut:]
        if words: yield ' '.join(words)


def push_of_air(voice, rng, frames, harsh):
    """One cough: the voice's own open vowel, sudden start, fast fade, carried mostly by air and briefly by rough voicing."""
    vowel = 102
    q = np.array([1, vowel, 10, 2]); x, _ = net.durations(voice, q)
    h = net.controls(voice, x, np.array([4, frames, 4, 4]))[4:4 + frames].copy()
    t = np.arange(frames); fall = (-.15 * np.maximum(0, t - 1))[:, None]
    rough = np.convolve(rng.normal(size=frames + 4), [.05, .24, .42, .24, .05], 'valid')
    air = np.stack([np.interp(centres(24), centres(40), b) for b in np.clip(h[:, 2:42], -12, 4)])
    h[:, 42:] = np.clip(air + harsh + fall + .35 * rng.normal(size=(frames, 24)), -12, 3)
    h[:, 1] = np.where((t >= 3) & (t < frames * .7), 2, -9)
    h[:, 2:42] += np.log(.35) + fall + .4 * rough[:, None]
    h[:, 0] = np.log(190 * (1 - .25 * t / frames) / 200) / .5 + .14 * rough
    return h


def cough(voice, seed=1):
    rng = np.random.default_rng(seed); hush = lambda n: np.tile(np.r_[0, -9, np.full(64, -12.)], (n, 1))
    x = render(np.concatenate([hush(3), push_of_air(voice, rng, 22, 1.1), hush(11), push_of_air(voice, rng, 26, .8), hush(5)]))
    x = signal.sosfilt(LOW_CUT, x)
    loud = np.sort(np.sqrt(np.convolve(x * x, np.ones(480) / 480, 'same')))[-len(x) // 5:].mean()
    return np.tanh(x * .16 / max(loud, 1e-6) / .6) * .6


def say(voice, text, pace=1., bright=0., noisy=False):
    out = [np.zeros(1200)]; seed = 0
    for part in re.split(r'(<[a-z]+(?::\d+)?>|\n\s*\n)', text):
        tag = re.fullmatch(r'<([a-z]+)(?::(\d+))?>', part)
        if tag and tag[1] == 'p' and tag[2]: out.append(np.zeros(min(int(tag[2]), 10000) * RATE // 1000))
        elif tag and tag[1] == 'cough': seed += 1; out += [cough(voice, seed), np.zeros(2400)]
        elif tag: raise ValueError(f'Unknown tag {part}. Use <cough> or <p:500>')
        elif not part.strip(): out.append(np.zeros(14400 if '\n' in part else 0))
        else:
            for s in sentences(reader.plain(part)):
                if re.search(r'\w', s): out += [speak(voice, reader.ids(s), pace, bright, noisy), np.zeros(3600 if s[-1] in '.!?"' else 1400)]
    if len(out) == 1: raise ValueError('No text to speak')
    return np.concatenate(out)
