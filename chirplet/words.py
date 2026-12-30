"""One English word -> its sounds. Small spelling rules and a list of exceptions, both made from the CMU Pronouncing
Dictionary by train/spelling.py and kept in words.bin.

A word is read from its last letter to its first, because English endings decide the stress. For each letter a tree of
yes/no questions ("is the letter two places on an e?", "is the next sound ʃ?") picks 0, 1 or 2 sounds.
An exception is a word plus the few letters where the tree is wrong."""
import lzma
from functools import lru_cache
from pathlib import Path

LETTERS = "abcdefghijklmnopqrstuvwxyz'"
VOWEL = set('æɑɔəɚɛɜɪʊʌᵻɐiueo')
NEAR = (-4, -3, -2, -1, 1, 2, 3, 4)                      # question kinds 1 to 8: a letter this far away


def unpack(blob):
    raw = lzma.decompress(blob); n = int.from_bytes(raw[:1], 'little'); parts = []; a = 1 + 4 * n
    for k in range(n): b = a + int.from_bytes(raw[1 + 4 * k:5 + 4 * k], 'little'); parts.append(raw[a:b]); a = b
    names, kinds, values, leaves, spell, where, sound = parts
    names = names.decode().split('\n'); kinds, values, leaves = map(iter, (kinds, values, leaves))

    def tree():                                          # stored parent first, then its "no" side, then its "yes" side
        k = next(kinds)
        return (k, next(values), tree(), tree()) if k else (0, next(leaves))
    trees = {l: tree() for l in LETTERS}
    odd = {}; w = ''; fix = iter(zip(where, sound)); i = 0
    while i < len(spell):
        keep = spell[i]; i += 1; a = i
        while i < len(spell) and spell[i] >= 32: i += 1
        w = w[:keep] + ''.join(LETTERS[c - 32] for c in spell[a:i]); odd[w] = f = {}; more = True
        while more:
            p, s = next(fix); more = p < 32
            if p != 63: f[p & 31] = s                    # 63: the word is as the rules say, without the endings rule
    return names, trees, odd


def by_rule(word, names, trees, fix=()):
    """Numbers of the sound pieces, one per letter. fix: {letters from the end: piece}."""
    n = len(word); s = [LETTERS.index(c) for c in word]; out = [1] * (n + 2); main = syllables = 0
    for i in range(n - 1, -1, -1):
        if n - 1 - i in fix: c = fix[n - 1 - i]
        else:
            t = trees[word[i]]
            while t[0]:
                k, v = t[0], t[1]
                if k < 9: j = i + NEAR[k - 1]; yes = (s[j] if 0 <= j < n else 27) == v
                elif k < 11: yes = out[i + k - 8] == v
                elif v < 4: yes = syllables > v - 1 if v else main
                elif v < 12: j = i + NEAR[v - 4]; yes = 0 <= j < n and word[j] in 'aeiouy'
                else: yes = not VOWEL.isdisjoint(names[out[i + v - 11]])
                t = t[3] if yes else t[2]
            c = t[1]
        out[i] = c; main |= 'ˈ' in names[c]; syllables += not VOWEL.isdisjoint(names[c])
    return out[:n]


class Words:
    def __init__(self, names, trees, odd): self.names, self.trees, self.odd = names, trees, odd

    def plain(self, w): return ''.join(self.names[c] for c in by_rule(w, self.names, self.trees, self.odd.get(w, ())))

    def stem(self, w):
        """An exception's own endings: companies' -> company + z. None if there is nothing to build on."""
        base = w[:-2] if w.endswith("'s") else w[:-1] if w.endswith("s'") else w[:-1] if w[-1:] == 's' and w[:-1] in self.odd else ''
        if len(base) > 1 and (w[-2:] in ("'s", "s'") or base in self.odd):
            r = self(base)
            if w.endswith("s'"): return r
            return r + ('ᵻz' if r[-1] in 'szʃʒ' else 's' if r[-1] in 'ptkfθ' else 'z')
        if w.endswith('ies') and w[:-3] + 'y' in self.odd: return self(w[:-3] + 'y') + 'z'
        for end, sound in (('ing', 'ɪŋ'), ('ed', 'd')):
            for b in (w[:-len(end)], w[:-len(end)] + 'e'):
                if w.endswith(end) and b in self.odd:
                    r = self(b); return r + (sound if end == 'ing' else 'ᵻd' if r[-1] in 'td' else 't' if r[-1] in 'pkfθsʃ' else 'd')

    @lru_cache(20000)
    def __call__(self, w): return self.plain(w) if w in self.odd else self.stem(w) or self.plain(w)


def load(): return Words(*unpack((Path(__file__).parent / 'words.bin').read_bytes()))
