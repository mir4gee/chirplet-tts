# Chirplet TTS

A chirplet is a tiny burst of sound that glides in pitch. This one talks: an English text-to-speech voice with **fewer than 5,000 learned numbers**, small enough to fit in one QR code. It runs on a CPU with NumPy, offline.

> **Status: in progress.** The code works end to end. The voice in this repository (`voices/early.npz`, 4,993 numbers) was trained from random numbers for only 87 minutes on a CPU. It has the rhythm and melody of speech, but **you cannot understand the words yet**: Whisper `base.en` gets 343 of 391 wrong. Longer training, with the listening loss below, comes next.

## Try it

You need Python 3.10 or newer and [eSpeak NG](https://github.com/espeak-ng/espeak-ng) on your PATH.

```bash
pip install -r requirements.txt
python -m chirplet "Hello there. <cough> Are you coming home today?" -o speech.wav
```

`<cough>` coughs and `<p:500>` waits 500 ms. `--pace 1.1` speaks more slowly.

## How it works

```
text ── eSpeak NG ──> sounds ── network, 4,993 numbers ──> 66 controls per frame ── synth, 0 numbers ──> audio
```

At this size every number has to earn its place, so anything that a rule can do is done by a rule.

**The synth learns nothing** ([`chirplet/synth.py`](chirplet/synth.py)). Every 10.7 ms the network gives it a pitch, a voicing strength, 40 loudness bands for the voice and 24 for breath and hiss. It adds up to 80 harmonics, with phases worked out from the loudness curve, and filtered noise.

**The network is two small stacks** ([`chirplet/net.py`](chirplet/net.py)). One reads the sentence and decides how long each sound lasts. The other turns that into controls, frame by frame.

| Part | Learned numbers |
|---|---:|
| 57 symbols, 8 numbers each, widened to 24 | 672 |
| Sentence-position input | 192 |
| Two token blocks, 10 units wide | 1,316 |
| Durations | 25 |
| Glide and position within a sound | 96 |
| Two frame blocks, 17 units wide | 2,002 |
| Output: 24 smooth shapes, pitch and voicing | 690 |
| **Total** | **4,993** |

Three choices make room for speech in that budget:

1. **Smooth shapes instead of bands.** The output layer predicts 18 + 6 cosine shapes, not 40 + 24 separate bands. That frees almost 1,000 numbers.
2. **Tell it where it is.** A network this small sees only a few sounds at a time, so it cannot know that a question is ending. Eight rule-made inputs say how far into the phrase each sound is, how close the end is, and whether it ends in `.`, `!` or `?`.
3. **Glide by rule.** Near a boundary, each frame leans towards the neighbouring sound. Only the 24 strengths are learned.

## How it is trained

The teacher is [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M). It speaks each sentence and also reports the exact timing of every sound. The WORLD vocoder measures pitch, voicing and loudness, which gives the 66 controls to copy ([`train/data.py`](train/data.py)).

Copying alone gives mush, because averaging many ways to say a sound is always the safest guess. So [`train/fit.py`](train/fit.py) adds:

- **A listener.** The controls become an approximate Whisper spectrogram that gradients can pass through ([`train/ear.py`](train/ear.py)). Whisper `tiny.en` and `small.en` then push the voice towards what they hear in the teacher, and towards spelling the true words.
- **A critic**, a training-only network that spots smeared speech.
- **Separate terms** for melody, voicing and the loudness of every band.

`base.en` is the judge, and is never trained on.

```bash
pip install -r requirements.txt -r requirements-train.txt
python train/data.py ids sentences.txt work        # one sentence per line, for example from Common Voice
python train/data.py teach work
python train/data.py measure work 4
python train/fit.py v1 --tokens work/tokens-kept.json
python train/fit.py v2 --start v1 --tokens work/tokens-kept.json --hear 2.5 --words 5 --control .7 --batch 10 --maxlen 800 --lr .003
python train/fit.py v3 --start v2 --tokens work/tokens-kept.json --hear 2.5 --words 5 --control .7 --batch 10 --maxlen 800 --lr .001 --quant .24
python train/score.py voices/v3.npz
```

Each stage has been run in miniature. The full recipe from random numbers has not been finished yet, so its final quality is unknown.

## One QR code

`--quant` settles the weights on a coarse grid during training. [`train/qr.py`](train/qr.py) then range-codes them at about 4.3 bits each, so a 4,993-number voice takes at most the 2,864 bytes that one version 40-L code can hold. In a test, a voice was packed, read back from the picture and spoke identically. That used a software reader; no phone has tried it yet.

```bash
python train/qr.py pack work/v3.q.pt voice.png
python train/qr.py unpack voice.png voices/from-qr.npz
```

## What we have measured

Eight designs were trained from random numbers on the same 12,000 sentences, for the same 9,000 steps. Pitch match is the correlation with the teacher's melody on 96 held-out sentences.

| Design | Pitch match |
|---|---:|
| Plain network | 0.46 |
| + glide | 0.46 |
| + sentence position | 0.56 |
| + both, 24 smooth shapes (this one) | 0.56 |

- **Sentence position is what improves the melody.** Glide alone does not.
- **A low training error can mean blur.** All eight got 83 to 98% of words wrong, even the ones with the lowest error. So voices are chosen by words understood.
- **The size is enough for clear speech.** Earlier voices of 4,961 numbers got 3.3% of the same Harvard words wrong. They are not in this repository and are not a result of this recipe, because they were fine-tuned from an existing open-source voice. Reaching that level from random numbers is the goal.

About half of the training sentences came from [Mozilla Common Voice](https://commonvoice.mozilla.org) (CC0), and the rest from an open-source text collection.

## Thanks to

[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (teacher), [Whisper](https://github.com/openai/whisper) (listeners and judge), [eSpeak NG](https://github.com/espeak-ng/espeak-ng) (text to sounds), [Piper](https://github.com/rhasspy/piper) (phoneme numbering), [WORLD](https://github.com/mmorise/World) (measuring speech), [Segno](https://github.com/heuer/segno) (QR codes).
