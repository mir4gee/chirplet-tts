"""How many words does Whisper base.en get wrong?   python train/score.py voices/NAME.npz [SENTENCES.json] [PACE]
Default sentences: 50 phonetically balanced Harvard sentences. base.en is never used in training."""
import json, sys
from pathlib import Path
import numpy as np, torch, whisper
from scipy import signal
from whisper.normalizers import EnglishTextNormalizer
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from chirplet import load, speak
from chirplet.text import ids


def distance(ref, got):
    row = list(range(len(got) + 1))
    for i, r in enumerate(ref):
        new = [i + 1]
        for j, g in enumerate(got): new.append(min(row[j] + (r != g), new[-1] + 1, row[j + 1] + 1))
        row = new
    return row[-1]


voice = load(sys.argv[1]); refs = json.load(open(sys.argv[2] if len(sys.argv) > 2 else ROOT / 'train/harvard.json')); pace = float(sys.argv[3]) if len(sys.argv) > 3 else 1.
judge = whisper.load_model('base.en', device='cpu'); clean = EnglishTextNormalizer(); wrong = total = 0
opts = whisper.DecodingOptions(fp16=False, without_timestamps=True, language='en', sample_len=85)
for k in range(0, len(refs), 10):
    sound = [signal.resample_poly(speak(voice, ids(r), pace), 2, 3).astype('f4') for r in refs[k:k + 10]]
    mel = torch.stack([whisper.log_mel_spectrogram(whisper.pad_or_trim(torch.tensor(x))) for x in sound])
    for r, g in zip(refs[k:k + 10], judge.decode(mel, opts)): r = clean(r).split(); wrong += distance(r, clean(g.text).split()); total += len(r)
print(f'{sys.argv[1]}: {wrong} of {total} words wrong ({wrong / total:.1%})')
