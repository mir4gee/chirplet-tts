# Chirplet TTS

[![A voice made of 4,993 numbers, beside the QR code that holds it](banner.png)](https://huggingface.co/spaces/mir4ge/chirplet-tts)

**[Try it in your browser](https://huggingface.co/spaces/mir4ge/chirplet-tts)**: type a sentence and hear it, or load the voice from its QR code.

A chirplet is a tiny burst of sound that glides in pitch. This one talks: an English text-to-speech voice with **fewer than 5,000 learned numbers**, small enough to fit in one QR code. It runs on a CPU with NumPy, offline.

> **It talks, clearly.** The voice here (`voices/chirplet.npz`, 4,993 numbers) was trained from random numbers. In a final test on 100 sentences never used for any choice, Whisper `base.en` misheard **30 of 1,056 words (2.8%)**. It still sounds a little robotic.

**[The approach, and everything we tried](APPROACH.md)**: what worked, what failed, and the numbers.

## Try it

You need Python 3.10 or newer. Nothing else has to be installed or downloaded.

```bash
pip install -r requirements.txt
python -m chirplet "Hello there. <cough> Are you coming home today?" -o speech.wav
```

`<cough>` coughs and `<p:500>` waits 500 ms. `--pace 1` speaks faster; the default, 1.12, is easier to understand. `--noisy` is for noisy places, and `--bright 6` makes the sound crisper.

## How it works

```
text ── word rules, 45 kB ──> sounds ── network, 4,993 numbers ──> 66 controls per frame ── synth, 0 numbers ──> audio
```

At this size every number has to earn its place, so anything that a rule can do is done by a rule.

**Words are read by our own rules** ([`chirplet/text.py`](chirplet/text.py), [`chirplet/words.py`](chirplet/words.py)). Numbers, dates, prices and short forms are written out first. Then each letter has a small tree of yes/no questions about its neighbours, read from the end of the word, and 4,546 everyday words that break the rules are listed. All of it was made from the [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) by [`train/spelling.py`](train/spelling.py) and fits in 45 kB. It agrees with the dictionary on 99.7% of the 20,000 commonest words and 78% of the next 47,680, so rare names can come out wrong. These rules are not counted in the 4,993.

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
python train/fit.py v1 --tokens work/tokens-kept.json --batch 12 --maxlen 600 --lr .005 --steps 9000
python train/fit.py v2 --start v1 --tokens work/tokens-kept.json --hear 2.5 --words 5 --listeners tiny.en --control .7 --critic .3 --batch 8 --maxlen 600 --lr .006 --steps 11000
python train/fit.py v3 --start v2 --tokens work/tokens-kept.json --hear 2.5 --words 5 --listeners tiny.en --control .7 --critic .3 --pitch 6 --batch 8 --maxlen 600 --lr .003 --steps 4500
python train/score.py voices/v3.npz train/harvard.json 1.12
python train/fit.py v4 --start v3 --tokens work/tokens-kept.json --hear 2.5 --words 5 --control .7 --critic .3 --pitch 6 --batch 10 --maxlen 800 --lr .001 --steps 4500 --quant .26   # for the QR code
```

The voice here took these three stages, about nine hours in all on free 4-core CPUs. It was trained with an earlier version of this trainer; this cleaned-up one has been run only in miniature.

## One QR code

A fourth stage, `--quant .26`, settles the weights on a coarse grid during training. [`train/qr.py`](train/qr.py) then range-codes them at about 4.3 bits each, so that a 4,993-number voice fits the 2,864 bytes that one version 40-L code can hold. In a test, a voice was packed, read back from the picture and spoke identically. That used a software reader; no phone has tried it yet.

```bash
python train/qr.py pack work/v4.q.pt voice.png
python train/qr.py unpack voice.png voices/from-qr.npz
```

This picture is a whole voice, 4,157 characters:

<img src="voices/chirplet-qr.png" width="360" alt="QR code holding a complete 4,993-number voice">

`voices/chirplet-qr.npz` was read back from it. Rounding costs a little clarity: 39 of 1,056 words wrong in the final test, against 30 for the full voice. Hear it with `--voice voices/chirplet-qr.npz`.

## What we have measured

Eight designs were trained from random numbers on the same 12,000 sentences, for the same 9,000 steps. Pitch match is the correlation with the teacher's melody on 96 held-out sentences.

| Design | Pitch match |
|---|---:|
| Plain network | 0.46 |
| + glide | 0.46 |
| + sentence position | 0.56 |
| + both, 24 smooth shapes (this one) | 0.56 |

- **Sentence position is what improves the melody.** Glide alone does not.
- **A low training error can mean blur.** All eight got 82 to 108% of words wrong, even the ones with the lowest error. So voices are chosen by words understood.

Then the listener was added. Words wrong on the 50 Harvard sentences:

| Voice | Whisper `base.en`, of 391 | wav2vec 2.0, of 389 |
|---|---:|---:|
| After stage 1, sound only | 353 (90.3%) | 326 (83.8%) |
| **This voice**, 4,993 numbers | **10 (2.6%)** | **12 (3.1%)** |
| The same, from the QR code | 16 (4.1%) | 19 (4.9%) |
| eSpeak NG, rules only | 94 (24.0%) | 97 (24.9%) |
| Kokoro, the teacher, 82 million | 11 (2.8%) | 4 (1.0%) |

- **The listener is what makes it clear.** The same network went from 90% of words wrong to under 3%.
- **Whisper flatters it a little.** Training used Whisper `tiny.en`, a relative of the judge. wav2vec 2.0 shares nothing with Whisper, and it still hears a gap to the teacher.
- **A stronger push on melody works.** `--pitch 6` raised the pitch match from 0.47 to 0.52 and kept the words.
- **Speed matters.** At `--pace 1` Whisper mishears 17 words, not 10. The pace was chosen on these same sentences, so 10 is slightly flattering. The final test was run once, after everything was fixed.

These scores and the final test were made with eSpeak NG reading the words, before we had our own reader. On 200 newer sentences both readers score the same, 3.0% with either recogniser.

About half of the training sentences came from [Mozilla Common Voice](https://commonvoice.mozilla.org) (CC0), and the rest from an open-source text collection.

## Thanks to

[sanoTTS](https://github.com/Ampixa/sanoTTS) (the network layout, and an earlier voice in a QR code), [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (teacher), [Whisper](https://github.com/openai/whisper) (listeners and judge), [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) (how words sound), [eSpeak NG](https://github.com/espeak-ng/espeak-ng) (read the training text), [Piper](https://github.com/rhasspy/piper) (phoneme numbering), [WORLD](https://github.com/mmorise/World) (measuring speech), [Segno](https://github.com/heuer/segno) (QR codes).

## Licence

[Apache 2.0](LICENSE) for the code, the voices and the training recipe. The word data in `chirplet/words.bin` is made from the CMU Pronouncing Dictionary and keeps [its licence](chirplet/CMUDICT-LICENSE).
