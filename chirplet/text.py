"""English text -> phoneme ids. eSpeak NG turns words into sounds; we keep the punctuation, because pauses and
questions depend on it. The numbering is Piper's public phoneme table, cut down to the symbols English needs."""
import re, subprocess
SYMBOLS = {' ': 3, 'b': 15, 'd': 17, 'f': 19, 'h': 20, 'i': 21, 'j': 22, 'k': 23, 'l': 24, 'm': 25, 'n': 26, 'p': 28, 's': 31,
           't': 32, 'u': 33, 'v': 34, 'w': 35, 'z': 38, 'æ': 39, 'ð': 41, 'ŋ': 44, 'ɐ': 50, 'ɑ': 51, 'ɔ': 54,
           'ə': 59, 'ɚ': 60, 'ɛ': 61, 'ɜ': 62, 'ɡ': 66, 'ɪ': 74, 'ɹ': 88, 'ɾ': 92, 'ʃ': 96, 'ʊ': 100, 'ʌ': 102,
           'ʒ': 108, 'ʔ': 109, 'ʲ': 119, 'ˈ': 120, 'ˌ': 121, 'ː': 122, 'θ': 126, 'ᵻ': 128, '̩': 144, 'aɪ': 161,
           'aʊ': 162, 'ɔɪ': 163, 'eɪ': 164, 'oʊ': 165}
START, END, SPACE = 1, 2, 3
MARKS = {',': 8, ';': 12, ':': 11, '!': 4, '?': 13, '.': 10}
SAME = {'ɒ': 'ɑ', 'ɝ': 'ɜ', 'ɫ': 'l', 'ɨ': 'ᵻ', 'g': 'ɡ', 'ɽ': 'ɾ', 'ɬ': 'l', 'ɘ': 'ə', 'ɻ': 'ɹ', 'e': 'ɛ', 'o': 'ɔ', 'r': 'ɹ'}


def sounds(text):
    ipa = subprocess.run(['espeak-ng', '-q', '-v', 'en-us', '--ipa', '--stdin'], input=text, text=True, capture_output=True, check=True).stdout
    ipa = ' '.join(ipa.split())
    out = []
    for s in re.findall('aɪ|aʊ|ɔɪ|eɪ|oʊ|.', ipa):          # two-part vowels stay whole parts: a+ɪ, not æ+ɪ
        out += [s] if len(s) > 1 else [SAME.get(s, 'æ' if s == 'a' else s)]
    return [SYMBOLS[s] for s in out if s in SYMBOLS]


def ids(text):
    text = re.sub(r'["“”()\[\]]', '', text.strip()).replace('…', '.')
    parts = [q for q in re.split(r'((?<=[,;:!?])\s+|\s*(?:—|--)\s*|\s+-\s+)', text) if q.strip(" -—'")]
    out = [START]
    for k, part in enumerate(parts):
        part = part.strip().rstrip("'’ ")
        mark = MARKS.get(part[-1:], 8 if k < len(parts) - 1 else 10)
        s = sounds(part)
        if s: out += [*s, mark, SPACE]
    if len(out) == 1: raise ValueError('No English speech sounds in the text')
    if out[-2] in (8, 11, 12): out[-2] = 10                 # a line that stops mid-sentence still needs an ending
    return [*out[:-1], END]
