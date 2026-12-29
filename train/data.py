"""Sentences -> training data, taught by Kokoro-82M (Apache-2.0).
  python train/data.py ids SENTENCES.txt work/         one sentence per line; writes ids.json, tokens.json
  python train/data.py teach work/ [START COUNT]       Kokoro speaks them with exact timing; writes audio-START.pt
  python train/data.py measure work/ WORKERS           pitch, voicing, loudness bands per frame; writes data.pt
data.pt is a list of (ids, frames per id, [frames, 66] synth numbers)."""
import glob, json, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chirplet.synth import F0_REF, F0_SCALE, HOP, RATE, centres
from chirplet.text import SYMBOLS, ids

NAMES = {**{v: k for k, v in SYMBOLS.items()}, 1: '^', 2: '$', 3: ' ', 4: '!', 8: ',', 10: '.', 11: ':', 12: ';', 13: '?'}
KOKORO = {'eɪ': 'A', 'aɪ': 'I', 'oʊ': 'O', 'aʊ': 'W', 'ɔɪ': 'Y', 'ɚ': 'əɹ', 'ɜ': 'ɜɹ'}


def safe(text):
    try: return ids(text)
    except ValueError: return None


def write_ids(source, folder):
    import whisper.tokenizer
    lines = list(dict.fromkeys(l.strip() for l in open(source) if 8 < len(l.strip()) < 190))
    with Pool(4) as p: q = p.map(safe, lines, chunksize=50)
    keep = [(t, i) for t, i in zip(lines, q) if i]
    tok = whisper.tokenizer.get_tokenizer(False)
    Path(folder).mkdir(exist_ok=True)
    json.dump([i for _, i in keep], open(f'{folder}/ids.json', 'w'))
    json.dump([[50257, 50362, *tok.encode(' ' + t.replace('"', '')), 50256] for t, _ in keep], open(f'{folder}/tokens.json', 'w'))
    print(len(keep), 'sentences')


def groups(ids):
    """Our symbols -> Kokoro's: [(our positions, its symbols)]."""
    s = [NAMES[i] for i in ids]; out = []; i = 1
    while i < len(s) - 1:
        n = 1; k = KOKORO.get(s[i], s[i]); after = s[i + 1] if i + 1 < len(s) - 1 else ''
        if s[i] + after == 'tʃ': n, k = 2, 'ʧ'
        elif s[i] + after == 'dʒ': n, k = 2, 'ʤ'
        while i + n < len(s) - 1 and s[i + n] in 'ːʲ̩': n += 1
        out.append((list(range(i, i + n)), k)); i += n
    return out


def teach(folder, start=0, count=10 ** 9):
    import torch
    from huggingface_hub import hf_hub_download
    from kokoro import KModel
    device = 'cuda' if torch.cuda.is_available() else 'cpu'; start, count = int(start), int(count)
    model = KModel(repo_id='hexgrad/Kokoro-82M').to(device).eval()
    voice = torch.load(hf_hub_download('hexgrad/Kokoro-82M', 'voices/af_heart.pt'), weights_only=True); out = []
    for q in json.load(open(f'{folder}/ids.json'))[start:start + count]:
        text = ''.join(k for _, k in groups(q))
        with torch.no_grad(): r = model(text, voice[min(len(text) - 1, len(voice) - 1)], 1., return_output=True)
        out.append((q, (r.audio.clamp(-1, 1) * 32767).short().cpu(), r.pred_dur.tolist()))
    torch.save(out, f'{folder}/audio-{start:06d}.pt'); print(len(out), 'spoken')


def bands(power, n):
    c = centres(n); f = np.arange(513) * RATE / 1024
    w = np.maximum(0, 1 - abs(f[None] - c[:, None]) / np.maximum(np.gradient(c)[:, None], 30))
    return power @ (w / w.sum(1, keepdims=True)).T


def measure_one(item):
    import pyworld as pw, torch
    ids, x, steps = item
    x = x.numpy() / 32767.; x = x * .1 / max(x.std(), 1e-4) + 1e-7 * np.random.default_rng(0).normal(size=len(x))
    # Kokoro's timing is in steps of 600 samples; ours in frames of 256
    edge = np.r_[0, np.cumsum(steps) * 600 / HOP]; end = np.zeros(len(ids)); end[0] = edge[1]; at = 1
    for own, k in groups(ids):
        a = edge[at]; at += len(k); b = edge[at]
        for j, o in enumerate(own): end[o] = a + (b - a) * (j + 1) / len(own)
    end[-1] = edge[-1]; d = []; t = 0
    for e in end: d.append(max(1, round(e) - t)); t += d[-1]
    T = sum(d); step = 1000 * HOP / RATE
    f0, when = pw.harvest(x, RATE, f0_floor=90, f0_ceil=450, frame_period=step); f0 = pw.stonemask(x, f0, when, RATE)
    tone = pw.cheaptrick(x, f0, when, RATE, fft_size=1024); air = pw.d4c(x, f0, when, RATE, fft_size=1024)
    fit = lambda z: np.concatenate([z, np.repeat(z[-1:], max(0, T - len(z)), 0)])[:T]
    f0, tone, air = fit(f0), fit(tone), np.clip(fit(air), 1e-4, 1); on = f0 > 0
    if on.sum() < 5: return None
    f = np.interp(np.arange(T), np.flatnonzero(on), f0[on]); h = np.zeros((T, 66), 'f4')
    h[:, 0] = np.log(f / F0_REF) / F0_SCALE; h[:, 1] = np.where(on, 4, -4)
    h[:, 2:42] = .5 * np.log(bands(4 * tone * (1 - air), 40) * f[:, None] / RATE + 1e-12)
    h[:, 42:] = .5 * np.log(bands(tone * np.where(on[:, None], air, 1), 24) * HOP / 1.33 + 1e-12)
    h[:, 2:] = np.clip(h[:, 2:], -12, 4)
    return torch.tensor(ids), torch.tensor(d), torch.tensor(h)


def measure(folder, workers=4):
    import torch
    items = [q for f in sorted(glob.glob(f'{folder}/audio-*.pt')) for q in torch.load(f, weights_only=True)]
    with Pool(int(workers)) as p: made = p.map(measure_one, items, chunksize=8)
    keep = [i for i, q in enumerate(made) if q is not None and len(q[2]) < 1400]
    tokens = json.load(open(f'{folder}/tokens.json'))
    torch.save([made[i] for i in keep], f'{folder}/data.pt'); json.dump([tokens[i] for i in keep], open(f'{folder}/tokens-kept.json', 'w'))
    print(len(keep), 'sentences', round(sum(len(made[i][2]) for i in keep) * HOP / RATE / 3600, 1), 'hours')


if __name__ == '__main__': {'ids': write_ids, 'teach': teach, 'measure': measure}[sys.argv[1]](*sys.argv[2:])
