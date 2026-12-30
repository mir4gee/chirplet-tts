"""python -m chirplet "Some text. <cough> More text. <p:500>" -o speech.wav"""
import argparse
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from .net import load
from .speak import say, RATE

p = argparse.ArgumentParser(prog='chirplet', description='A complete English voice in under 5,000 learned numbers.')
p.add_argument('text', help='text, or the name of a text file; <cough> coughs, <p:500> waits 500 ms')
p.add_argument('-o', default='speech.wav')
p.add_argument('--voice', default=str(Path(__file__).resolve().parent.parent / 'voices/chirplet.npz'))
p.add_argument('--pace', type=float, default=1.12, help='higher is slower')
p.add_argument('--bright', type=float, default=0, help='0 to 12 dB: a brighter, crisper sound')
p.add_argument('--noisy', action='store_true', help='for a noisy place: bright and even')
a = p.parse_args()
if not .5 <= a.pace <= 2: p.error('choose a pace between 0.5 and 2')
if not 0 <= a.bright <= 12: p.error('choose a brightness between 0 and 12')
text = Path(a.text).read_text() if len(a.text) < 250 and Path(a.text).is_file() else a.text
audio = say(load(a.voice), text, a.pace, a.bright, a.noisy)
wavfile.write(a.o, RATE, (np.clip(audio, -1, 1) * 32767).astype('<i2'))
print(f'{a.o}  ({len(audio) / RATE:.1f} s)')
