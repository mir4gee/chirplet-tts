"""Make chirplet/words.bin: small spelling rules and a list of exceptions, from the CMU Pronouncing Dictionary.
  python train/spelling.py cmudict.dict count_1w.txt chirplet/words.bin [QUESTION_WORTH] [BYTES]
cmudict.dict: github.com/cmusphinx/cmudict (BSD licence).  count_1w.txt: norvig.com/ngrams, how often words are used.
eSpeak NG is used once, if it is installed: where the dictionary has several readings of a word, the one nearest to
eSpeak's is taken, because that is how the voice's training text was read. Nothing of eSpeak's is stored.

1 line up   letters with sounds (expectation-maximisation, 0 to 2 sounds a letter)
2 habits    write the sounds the way the voice learned them (flapped t, weak vowels)
3 rules     one decision tree per letter, read from the end of the word
4 odd ones  everyday words the rules get wrong"""
import collections, difflib, lzma, math, re, shutil, subprocess, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chirplet'))
import words as player
from words import LETTERS as L, Words, by_rule, unpack

BASE = dict(B='b',CH='tʃ',D='d',DH='ð',F='f',G='ɡ',HH='h',JH='dʒ',K='k',L='l',M='m',N='n',NG='ŋ',P='p',R='ɹ',S='s',SH='ʃ',T='t',TH='θ',V='v',W='w',Y='j',Z='z',ZH='ʒ')
VOW = dict(AA='ɑː',AE='æ',AH='ʌ',AO='ɔː',AW='aʊ',AY='aɪ',EH='ɛ',ER='ɜː',EY='eɪ',IH='ɪ',IY='iː',OW='oʊ',OY='ɔɪ',UH='ʊ',UW='uː')
WEAK = dict(VOW, AH='ə', ER='ɚ', IY='i')


def load(f):
    D = {}
    for l in open(f, encoding='utf8'):
        w, *p = l.split('#')[0].split(); w = re.sub(r'\(\d\)$', '', w)
        if re.fullmatch(r"[a-z']+", w): D.setdefault(w, []).append(p)
    return D


def freq(f): return {w: int(c) for w, c in (l.split() for l in open(f))}


# ---- 1 line up
def path(a):
    w, p, P = a; n, m = len(w), len(p); INF = 1e9; best = [[INF] * (m + 1) for _ in range(n + 1)]; back = [[0] * (m + 1) for _ in range(n + 1)]; best[0][0] = 0
    for i in range(n):
        Q = P.get(w[i], {}) if P else None
        for j in range(max(0, m - 2 * (n - i)), min(m, 2 * i) + 1):
            b = best[i][j]
            if b >= INF: continue
            for k in range(0, min(2, m - j) + 1):
                c = tuple(re.sub(r'\d', '', x) for x in p[j:j + k])
                s = b + (Q.get(c, 14.) if P else guess(w[i], c))
                if s < best[i + 1][j + k]: best[i + 1][j + k] = s; back[i + 1][j + k] = k
    if best[n][m] >= INF: return None
    out = []; j = m
    for i in range(n, 0, -1): k = back[i][j]; out.append(p[j - k:j]); j -= k
    return out[::-1], best[n][m]


LIKE = dict(a='AA AE AH AO EY EH ER', b='B', c='K S CH SH', d='D JH T', e='EH IY IH AH ER EY', f='F', g='G JH ZH', h='HH', i='IH AY IY AH ER Y', j='JH Y HH', k='K', l='L', m='M', n='N NG', o='AA AO OW AH UW UH AW ER OY W', p='P F', q='K', r='R ER', s='S Z SH ZH', t='T TH DH CH SH', u='AH UW UH Y ER W', v='V F', w='W V', x='K Z', y='Y IY AY IH', z='Z S T')
def guess(l, c):
    if l == "'": return 4 * len(c)
    if not c: return 2.5 if l not in 'e' else 1.5
    ok = LIKE[l].split(); return sum(0 if x in ok else 5 for x in c) + (3 if len(c) == 2 else 0)


def lined_up(D):
    W = [(w, p) for w, v in D.items() for p in v]; P = None
    with Pool(8) as pool:
        for r in range(4):
            U = W if r == 3 else W[::3]; res = pool.map(path, [(w, p, P) for w, p in U], chunksize=500); C = collections.defaultdict(collections.Counter)
            for (w, p), a in zip(U, res):
                if a:
                    for l, c in zip(w, a[0]): C[l][tuple(re.sub(r'\d', '', x) for x in c)] += 1
            P = {l: {c: -math.log(k / sum(q.values())) for c, k in q.items()} for l, q in C.items()}
    return [(w, a[0]) for (w, p), a in zip(W, res) if a and a[1] < 60]


# ---- 2 habits
V = lambda p: p[-1] in '012'
def habits(w, chunks):
    P = [(i, p) for i, c in enumerate(chunks) for p in c]; n = len(P); out = [''] * len(w)
    prim = [k for k, (_, p) in enumerate(P) if p[-1] == '1']
    vowels = [k for k, (_, p) in enumerate(P) if V(p)]
    for k, (i, p) in enumerate(P):
        nx = P[k + 1][1] if k + 1 < n else ''; pv = P[k - 1][1] if k else ''; l = w[i]; rest = w[i + 1:]
        if not V(p):
            s = BASE[p]
            if p == 'T' and pv and (V(pv) or pv == 'R') and nx and V(nx) and nx[-1] != '1' and not (nx[-1] == '2' and nx[:2] != 'OW') and not (pv == 'R' and nx == 'AH0' and k + 2 < n and P[k + 2][1] == 'N'): s = 'ɾ'
            if p == 'T' and nx == 'AH0' and k + 2 == n - 1 and P[k + 2][1] == 'N' and pv and V(pv) and pv[-1] != '0': s = 'ʔ'
            if p == 'N' and nx in ('K', 'G'): s = 'ŋ'
        else:
            st, v = p[-1], p[:-1]; after = any(q < k for q in prim)
            if st == '2' and after and v in ('IH', 'AH', 'IY', 'UH'): st = '0'
            mark = 'ˈ' if st == '1' else 'ˌ' if st == '2' and not after else ''
            s = (WEAK if st == '0' else VOW)[v]
            if st == '0':
                if v == 'AH':
                    if k == 0: s = 'ʌ' if l == 'u' else 'ɐ' if l == 'a' else 'ə'
                    elif pv == 'T' and nx == 'N' and k + 2 == n and k > 1 and V(P[k - 2][1]) and P[k - 2][1][-1] != '0': s = 'n̩'
                    elif l in 'iy': s = 'ᵻ' if rest.startswith(('ty', 'ti', 'bl')) else 'ɪ'
                    elif l == 'e' and (rest in ('s', 'd') or k == vowels[0]): s = 'ᵻ'
                    elif l == 'u' and nx == 'L' and rest[:1] == 'l': s = 'ʊ'
                    elif l == 'u' and rest and k != vowels[0] and nx in ('S', 'M') and rest in ('s', 'm'): s = 'ə'
                elif v == 'IH':
                    if l == 'e' and (rest in ('s', 'd') or k == vowels[0]) and nx not in ('K', 'G', 'N', 'M'): s = 'ᵻ'
                    elif l == 'e' and k == 0: s = 'ɛ' if rest[:1] == 'x' else 'ɪ'
                    elif l == 'a': s = 'ɪ'
                elif v == 'IY':
                    if l == 'e' and k == vowels[0] and nx and not V(nx): s = 'ᵻ'
                    elif nx and V(nx) and nx[:2] in ('OW', 'EY'): s = 'ɪ'
                elif v == 'UW' and nx: s = 'uː' if not V(nx) else 'uː'
                elif v == 'ER' and nx and V(nx): s = 'ɚɹ'
            else:
                if v == 'ER' and nx and V(nx): s = 'ɜːɹ'
                if v == 'AO' and nx in ('F', 'S', 'TH', 'NG', 'G'): s = 'ɔ'
                if v == 'IY' and nx == 'R': s = 'ɪ'
            s = mark + s
        out[i] += s
    r = ''.join(out)
    if 'n̩n' in r: out = [c for c in out]; j = max(i for i, c in enumerate(out) if 'n̩' in c); out[j + 1:] = ['' if c == 'n' else c for c in out[j + 1:]]
    return out


def nearest(A):
    """{word: which of its readings to use}"""
    W = [w for w, v in A.items() if len({''.join(c) for c in v}) > 1 and len(w) > 1]; r = []
    if not shutil.which('espeak-ng'): return {}
    for k in range(0, len(W), 2000):
        q = W[k:k + 2000]; o = [x.strip() for x in subprocess.run(['espeak-ng', '-q', '-v', 'en-us', '--ipa', '--stdin'], input='\n'.join(w + '.' for w in q), text=True, capture_output=True).stdout.split('\n') if x.strip()]
        assert len(o) == len(q); r += o
    return {w: max(range(len(A[w])), key=lambda i: (difflib.SequenceMatcher(None, ''.join(A[w][i]), e, False).ratio(), -i)) for w, e in zip(W, r)}


# ---- 3 rules
LI = {c: i for i, c in enumerate(L)}; R = 4
def vowel(c): return any(x in player.VOWEL for x in c)


def rows(w, ch, CI):
    n = len(w); s = [LI[c] for c in w]; prim = 0; nv = 0
    for i in range(n - 1, -1, -1):
        a = CI.get(ch[i + 1], 0) if i + 1 < n else 1; b = CI.get(ch[i + 2], 0) if i + 2 < n else 1
        yield i, [s[i + d] if 0 <= i + d < n else 27 for d in range(-R, R + 1) if d], a, b, prim, min(nv, 3)
        prim |= 'ˈ' in ch[i]; nv += vowel(ch[i])


def columns(CN): return R * 2 * 28 + 2 * CN + 1 + 3 + 10
VL = np.array([c in 'aeiouy' for c in L] + [False])


def fit(a):
    SV = np.array(a[6])
    from sklearn.tree import DecisionTreeClassifier
    l, X, y, w, thr, CN, _ = a; n = len(y); M = np.zeros((n, columns(CN)), 'f4'); r = np.arange(n)
    for j in range(8): M[r, j * 28 + X[:, j]] = 1
    M[r, 224 + X[:, 8]] = 1; M[r, 224 + CN + X[:, 9]] = 1; k = 224 + 2 * CN; M[:, k] = X[:, 10]
    for q in range(3): M[:, k + 1 + q] = X[:, 11] > q
    M[:, k + 4:k + 12] = VL[X[:, :8]]; M[:, k + 12] = SV[X[:, 8]]; M[:, k + 13] = SV[X[:, 9]]
    t = DecisionTreeClassifier(criterion='entropy', min_impurity_decrease=thr / w.sum(), random_state=0).fit(M, y, sample_weight=w); T = t.tree_
    c = t.classes_[T.value[:, 0].argmax(1)]; return l, T.feature.copy(), T.children_left.copy(), T.children_right.copy(), c


def grow(F, first, names, CI, worth):
    G = collections.defaultdict(list)
    for w, ch in first.items():
        if any(c not in CI for c in ch): continue
        wt = 1 + max(0, math.log10(F.get(w, 1)) - 5)
        for i, lt, a, b, p, nv in rows(w, ch, CI): G[w[i]].append((*lt, a, b, p, nv, CI[ch[i]], wt))
    J = []
    for l, g in G.items(): g = np.array(g); J.append((l, g[:, :12].astype(int), g[:, 12].astype(int), g[:, 13], worth, len(names), [vowel(n) for n in names]))
    J.sort(key=lambda j: -len(j[2]))
    with Pool(8) as p: return {r[0]: r[1:] for r in p.imap_unordered(fit, J, chunksize=1)}


def merge(T):
    """drop questions whose two answers are the same leaf"""
    for l, (f, le, ri, c) in T.items():
        for q in range(len(f) - 1, -1, -1):
            if f[q] >= 0 and f[le[q]] < 0 and f[ri[q]] < 0 and c[le[q]] == c[ri[q]]: f[q] = -2; c[q] = c[le[q]]
    return T


def streams(T, CN):
    k = 224 + 2 * CN; kind = []; val = []; leaf = []
    for l in sorted(T, key=L.index):
        f, le, ri, c = T[l]
        def go(q):                      # preorder: yes-branch after no-branch
            st = [q]
            while st:
                q = st.pop()
                if f[q] < 0: kind.append(0); leaf.append(c[q]); continue
                j = f[q]; a, b = (1 + j // 28, j % 28) if j < 224 else (9, j - 224) if j < 224 + CN else (10, j - 224 - CN) if j < k else (11, j - k)
                kind.append(a); val.append(b); st += [ri[q], le[q]]
        go(0)
    return [bytes(bytearray(int(v) for v in x)) for x in (kind, val, leaf)]


def nest(T, l, CN):
    f, le, ri, c = T[l]; k = 224 + 2 * CN; sys.setrecursionlimit(9999)
    def go(q):
        j = f[q]
        if j < 0: return (0, int(c[q]))
        a, b = (1 + j // 28, j % 28) if j < 224 else (9, j - 224) if j < 224 + CN else (10, j - 224 - CN) if j < k else (11, j - k)
        return (int(a), int(b), go(le[q]), go(ri[q]))
    return go(0)


# ---- 4 odd ones
def fixes(w, want, W, CI):
    fix = {}; n = len(w)
    while True:
        o = by_rule(w, W.names, W.trees, fix); bad = [i for i in range(n) if W.names[o[i]] != want[i]]
        if not bad: return fix
        if want[bad[-1]] not in CI or n - 1 - bad[-1] in fix or n - 1 - bad[-1] > 30: return None
        fix[n - 1 - bad[-1]] = CI[want[bad[-1]]]


FI = [dict(id=lzma.FILTER_LZMA1, preset=9 | lzma.PRESET_EXTREME, lc=lc, lp=0, pb=0) for lc in (0, 3)]
def blob(names, S, odd):
    a = bytearray(); b = bytearray(); c = bytearray(); p = ''
    for w in sorted(odd):
        k = 0
        while k < min(len(p), len(w), 31) and p[k] == w[k]: k += 1
        a += bytes([k]) + bytes(L.index(x) + 32 for x in w[k:]); p = w; X = odd[w]
        for n, (i, s) in enumerate(X.items()): b.append(i + 32 * (n == len(X) - 1)); c.append(s)
        if not X: b.append(63); c.append(0)              # the rules are right, only the endings rule is not
    P = ['\n'.join(names).encode(), *S, bytes(a), bytes(b), bytes(c)]
    raw = bytes([len(P)]) + b''.join(len(x).to_bytes(4, 'little') for x in P) + b''.join(P)
    return min((lzma.compress(raw, format=lzma.FORMAT_ALONE, filters=[f]) for f in FI), key=len)


STEMS = set('i you he she it we they that there who what where how this these those'.split())
MUST = re.compile('(twent|thirt|fort|fift|sixt|sevent|eight|ninet)(y|ies|ieth)|.*teenth|(thir|four|fif|six|seven|eigh|nine)teen|(hundred|thousand|million|billion|trillion)(th|s)?|zero|nine|ninth|twelfth|fifth|eighth')


def build(dictionary, counts, out, worth='9', size='46000'):
    """worth: how much a question must explain to be kept. size: stop adding exceptions here."""
    size = int(size); F = freq(counts); found = lined_up(load(dictionary)); A = collections.defaultdict(list)
    for w, c in found: A[w].append(habits(w, c))
    best = nearest(A); first = {w: v[best.get(w, 0)] for w, v in A.items()}; every = {w: {''.join(c) for c in v} for w, v in A.items()}
    C = collections.Counter(c for v in A.values() for c in v[0]); names = ['?', '#'] + [c for c, k in C.most_common() if k >= 25]; CI = {c: i for i, c in enumerate(names)}
    must = [w for w in first if re.search(r"(n't|'ll|'re|'ve|'d|'m)$", w) and (w.split("'")[0] in STEMS or w.endswith("n't")) or MUST.fullmatch(w)] + "o'clock ma'am it's he's she's that's there's what's who's where's here's how's let's".split()
    trees = merge(grow(F, first, names, CI, float(worth))); CN = len(names)
    F = {w: 3e7 for w in must if w in first} | F; common = [w for w in F if w in first and len(w) > 1 and re.search('[aeiouy]', w)]      # tv and dvd are spelled out by text.py
    for w in common:                                     # pieces the everyday words need, even if rare
        for c in first[w] if F[w] > 2e7 and len(w) > 2 else ():
            if c not in CI: CI[c] = len(names); names.append(c)
    S = streams(trees, CN); W = Words(names, {l: nest(trees, l, CN) for l in trees}, {})

    def visit(words, limit):
        new = 0
        for r, w in words:
            said = W(w)
            if said == ''.join(first[w]) or (r > 3000 and said in every[w]): continue
            x = fixes(w, first[w], W, CI)
            if x is None or W.odd.get(w) == x: continue
            W.odd[w] = x; new += 1; Words.__call__.cache_clear()
            if new % 250 == 0 and len(blob(names, S, W.odd)) > limit: return r, new
        return len(common), new
    n, new = visit(enumerate(common), size * .97)
    while new: _, new = visit(list(enumerate(common[:n])), 1e9)              # a later exception can upset an earlier word, so look again
    b = blob(names, S, W.odd); Path(out).write_bytes(b); V = Words(*unpack(b)); Words.__call__.cache_clear()
    right = np.array([V(w) in every[w] for w in common]); print(f'{out}: {len(b)} bytes, {len(V.odd)} exceptions; right: {right[:20000].mean():.1%} of the 20,000 commonest words, {right[20000:].mean():.1%} of the next {len(right) - 20000:,}')


if __name__ == '__main__': build(*sys.argv[1:])
