# The approach, and everything we tried

One question drove this project: how few learned numbers can a voice have and still be understood? This page lists what we tried, what it did, and what we dropped.

Unless a table says otherwise, scores are the share of words a speech recogniser gets wrong, lower is better. The first number is Whisper `base.en`, the second is wav2vec 2.0. Neither was trained on. Tests with 50 or 100 sentences are small, so differences of a point or two mean little.

## 1. Let rules do what rules can do

The network only decides how to speak. Everything else is worked out by a rule and costs no learned numbers:

| Job | Rule |
|---|---|
| Reading words | letter rules made from a pronouncing dictionary, 45 kB |
| Making sound | 80 harmonics plus filtered noise |
| Phases of the harmonics | worked out from the loudness curve |
| Knowing where a sound is in the sentence, and how it ends | 8 rule-made inputs |
| Gliding between sounds | a rule with 24 learned strengths |
| Coughing | a rule |

The sound maker costs almost nothing in clarity: the teacher's own measurements played through it score within 0.3 points of the teacher itself.

## 2. Copying the teacher: this failed

We trained eight small designs to copy the teacher's sound as closely as possible. Their copying error looked good, and 82 to 108% of their words were wrong. (It can pass 100% when the recogniser invents words.)

The cause is averaging. When a network is too small to tell two situations apart, the answer with the lowest error is the average of both, and the average of many speech sounds is mush. We measured it: 65 to 75% of the variation between neighbouring frequency bands was gone.

Extra tricks at this stage did not rescue it: frozen random units, sparse weights, learned sparse weights, or fewer smooth shapes.

## 3. Rewarding being understood: this worked

We turn the network's controls into an approximate spectrogram that gradients can pass through, and let a small frozen recogniser listen during training. Two rewards come from it: sound the same to the listener as the teacher does, and let the listener spell the true words.

Same start and same 11,085 steps each time, on 50 Harvard sentences at normal pace:

| Training | Words wrong |
|---|---:|
| Copying only | 79.8 / 81.7% |
| Copying + sounding the same to the listener | 9.0 / 7.7% |
| Copying + spelling the true words | 4.9 / 4.4% |
| All three, seed 1 | 4.3 / 3.1% |
| All three, seed 2 | 3.3 / 2.6% |
| All three, seed 3 | 3.8 / 2.3% |

So it is the listening, not the extra training time, and it is not one lucky run. The voices that listen have a *higher* copying error than the ones nobody can understand. For a voice this small, copying error is a misleading guide.

## 4. Getting the melody back

Listening alone makes speech clear but flat. A last stage with six times more weight on pitch raised the match with the teacher's melody from 0.47 to 0.52 with no measurable loss of words. That is the voice in this repository.

## 5. Fitting it in a QR code

Rounding the weights after training breaks the voice below about 3 kB. Rounding a few more weights at a time *during* training keeps it clear at 2.77 kB: 4.1 / 4.9% on the Harvard sentences, against 2.6 / 3.1% unrounded.

## 6. Reading words without eSpeak NG

The first version needed eSpeak NG to turn words into sounds. Our own reader replaces it:

1. Line up the letters and sounds of every word in the CMU Pronouncing Dictionary.
2. Grow one small tree of yes/no questions for each letter, reading from the end of the word.
3. List 4,546 everyday words that still come out wrong.

On 200 new sentences the voice scores 3.0 / 3.0% with either reader.

## 7. Noise

Clear in a quiet room is not clear in a loud one, and this is the voice's weakest point. With loud white noise (5 dB) on those 200 sentences:

| Voice | Quiet | Loud noise |
|---|---:|---:|
| Normal | 3.0 / 3.0% | 14.5 / 41.3% |
| With `--noisy` | 3.4 / 3.4% | 5.4 / 8.2% |

`--noisy` is a rule: it moves loudness to where consonants are and evens out loud and soft parts.

Training with noise also helps. On 100 development sentences it took a 4,993-number voice from 16.5 / 31.3% to 8.0 / 9.4% in loud noise, and from 4.0 / 3.5% to 5.1 / 3.4% in quiet. That version is not in this repository yet.

## 8. Things we dropped after listening

These looked fine or better in measurements and sounded worse:

- cleaning hiss from the finished sound
- forcing quicker starts and ends
- adding a natural waver to the pitch
- smoothing the pitch
- rule-made laughs, sighs, breaths and hums (only the cough was good enough)

The lesson: improve the voice by training it, not by polishing its output.

## 9. Next: a slightly bigger voice

We are training larger versions with the same method. They do not fit in a QR code, and they are not in this repository yet. Early scores on the 200 sentences:

| Learned numbers | Quiet | Loud noise |
|---:|---:|---:|
| 4,993 (this voice) | 3.0 / 3.0% | 14.5 / 41.3% |
| 24,595 | 1.4 / 2.1% | 4.0 / 9.5% |
| 78,971 | 1.5 / 2.1% | 3.0 / 8.6% |

Part of the gain in noise comes from training with noise, which this voice did not have.

## What is still missing

- It still sounds a little robotic, and less smooth than bigger voices.
- One teacher, one speaker, one language.
- A listening test with people has started but is not finished, so every score here comes from recognisers.
