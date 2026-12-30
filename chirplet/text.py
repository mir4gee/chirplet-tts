"""English text -> phoneme ids. Numbers, dates, money and short forms are written out as words, words become sounds
(words.py), short words lose their stress as they do in speech, and punctuation is kept, because pauses and questions
depend on it. The numbering is Piper's public phoneme table, cut down to the symbols English needs."""
import re, unicodedata
from . import words
SYMBOLS = {' ': 3, 'b': 15, 'd': 17, 'f': 19, 'h': 20, 'i': 21, 'j': 22, 'k': 23, 'l': 24, 'm': 25, 'n': 26, 'p': 28, 's': 31,
           't': 32, 'u': 33, 'v': 34, 'w': 35, 'z': 38, 'æ': 39, 'ð': 41, 'ŋ': 44, 'ɐ': 50, 'ɑ': 51, 'ɔ': 54,
           'ə': 59, 'ɚ': 60, 'ɛ': 61, 'ɜ': 62, 'ɡ': 66, 'ɪ': 74, 'ɹ': 88, 'ɾ': 92, 'ʃ': 96, 'ʊ': 100, 'ʌ': 102,
           'ʒ': 108, 'ʔ': 109, 'ʲ': 119, 'ˈ': 120, 'ˌ': 121, 'ː': 122, 'θ': 126, 'ᵻ': 128, '̩': 144, 'aɪ': 161,
           'aʊ': 162, 'ɔɪ': 163, 'eɪ': 164, 'oʊ': 165}
START, END, SPACE = 1, 2, 3
MARKS = {',': 8, ';': 12, ':': 11, '!': 4, '?': 13, '.': 10}
READ = words.load()

# ---- text -> plain words
SMALL = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = '  twenty thirty forty fifty sixty seventy eighty ninety'.split(' ')
ORDER = dict(one='first', two='second', three='third', five='fifth', eight='eighth', nine='ninth', twelve='twelfth')
SHORT = {'mr': 'mister', 'mrs': 'missus', 'ms': 'miz', 'dr': 'doctor', 'prof': 'professor', 'st': 'saint', 'jr': 'junior', 'sr': 'senior', 'vs': 'versus',
         'etc': 'et cetera', 'e.g': 'for example', 'i.e': 'that is', 'no': 'number', 'dept': 'department', 'approx': 'approximately', 'gen': 'general',
         'capt': 'captain', 'lt': 'lieutenant', 'col': 'colonel', 'sgt': 'sergeant', 'rev': 'reverend', 'hon': 'honorable', 'ave': 'avenue', 'blvd': 'boulevard'}
MONTHS = {m[:3]: m for m in 'january february march april june july august september october november december'.split()} | {'sept': 'september'}
UNITS = dict(km='kilometer', m='meter', cm='centimeter', mm='millimeter', kg='kilogram', g='gram', mg='milligram', lb='pound', lbs='pound', oz='ounce', ft='foot', mph='mile per hour',
             l='liter', ml='milliliter', s='second', ms='millisecond', min='minute', hr='hour', hrs='hour', kb='kilobyte', mb='megabyte', gb='gigabyte', tb='terabyte', hz='hertz',
             khz='kilohertz', mhz='megahertz', ghz='gigahertz', w='watt', kw='kilowatt', v='volt')
MONEY = {'$': ('dollar', 'cent'), '£': ('pound', 'penny'), '€': ('euro', 'cent'), '₹': ('rupee', 'paisa')}
SIGNS = {'&': 'and', '%': 'percent', '+': 'plus', '=': 'equals', '@': 'at', '#': 'number', '°': 'degrees', '×': 'times', '÷': 'divided by', '~': 'about', '*': '', '_': ' ', '^': '', '|': ',', '\\': ' ', '<': 'less than', '>': 'greater than', '/': ' '}
SAID = set('NASA NATO AIDS UNESCO UNICEF OPEC RAM ROM GIF JPEG LASER COVID PIN SIM'.split())       # capitals said as a word


def cardinal(n):
    if n < 20: return SMALL[n]
    if n < 100: return TENS[n // 10] + (' ' + SMALL[n % 10] if n % 10 else '')
    for size, name in ((10 ** 12, 'trillion'), (10 ** 9, 'billion'), (10 ** 6, 'million'), (1000, 'thousand'), (100, 'hundred')):
        if n >= size: return cardinal(n // size) + ' ' + name + (' ' + cardinal(n % size) if n % size else '')


def ordinal(n):
    *head, last = cardinal(n).split(' ')
    return ' '.join([*head, ORDER.get(last) or (last[:-1] + 'ieth' if last[-1] == 'y' else last + 'th')])


def year(n):
    if n % 1000 < 10 or n < 1000: return cardinal(n)
    return cardinal(n // 100) + ' ' + ('hundred' if n % 100 == 0 else ('oh ' if n % 100 < 10 else '') + cardinal(n % 100))


def many(word):
    if word.startswith('mile '): return 'miles per hour'
    return {'foot': 'feet', 'hertz': 'hertz', 'penny': 'pence', 'paisa': 'paise', 'century': 'centuries'}.get(word) or (word if word.endswith('hertz') else word + 's')


def digits(s): return ' '.join('oh' if c == '0' and len(s) > 1 else SMALL[int(c)] for c in s)


def number(s):
    """'1,250.75' or '007' -> words"""
    whole, _, part = s.replace(',', '').partition('.')
    n = digits(whole) if len(whole) > 15 or (len(whole) > 1 and whole[0] == '0') else cardinal(int(whole or 0))
    return n + (' point ' + ' '.join(SMALL[int(c)] for c in part) if part else '')


N = r'\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+'


def money(m):
    unit, sub = MONEY[m[1]]; whole, _, part = m[2].replace(',', '').partition('.')
    if m[3]: return f'{number(m[2])} {m[3].lower()} {many(unit)}'
    n = int(whole or 0); c = int(part) if len(part) == 2 else 0
    if part and len(part) != 2: return f'{number(m[2])} {many(unit)}'
    a = f'{cardinal(n)} {unit if n == 1 else many(unit)}' if n or not c else ''; b = f'{cardinal(c)} {sub if c == 1 else many(sub)}' if c else ''
    return ' and '.join(x for x in (a, b) if x)


def clock(m):
    h, mn = int(m[1]), int(m[2])
    if h > 24 or mn > 59: return f'{cardinal(h)} {cardinal(mn)}'
    return cardinal(h) + (' ' + ('oh ' if mn < 10 else '') + cardinal(mn) if mn else '' if m[3] else ' hundred' if h > 12 else " o'clock")


def spell(w): return ' '.join(f'{c}·' for c in w.lower())          # b· is the letter b


def written(m):
    """One word that may be a short form or initials"""
    w = m[0]; low = w.lower(); caps = w.isupper() and len(w) > 1
    if len(w) > 2 and w[-1] == 's' and w[:-1].isupper(): return spell(w[:-1].rstrip("'")) + 's'
    if (caps and len(w) <= 5 and w not in SAID and (len(w) <= 3 or not re.search('[AEIOUY]', w[1:]) or low in ('ieee', 'html'))) or \
       (len(w) > 1 and not re.search("[aeiouy']", low) and not re.fullmatch('[hmsnbr]*(m|sh|r)+|psst|nth|pfft|tsk|zzz+', low)): return spell(w)
    return re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', w) if not re.match('Mc|Mac|O.[A-Z]', w) else w


def plain(text):
    """Written English -> words, letters and punctuation only. Running it twice changes nothing."""
    t = unicodedata.normalize('NFKC', text).replace('’', "'").replace('‘', "'").replace('…', '.').replace('−', '-')
    t = ''.join(c for c in unicodedata.normalize('NFKD', t) if not unicodedata.combining(c)).translate(str.maketrans({'ß': 'ss', 'æ': 'ae', 'Æ': 'Ae', 'ø': 'o', 'Ø': 'O', 'ł': 'l', 'đ': 'd', 'œ': 'oe'}))
    sub = lambda p, f, flags=0: re.sub(p, f, t, flags=flags)
    shout = not re.search('[a-z]', t) and len(t.split()) > 2
    if shout: t = t.lower()                                      # a line all in capitals is not a line of initials
    t = sub(r'https?://(www\.)?|www\.', '')
    t = sub(r'(?<=\d) ?([ap])\.? ?m\b(\.(?=\s+[A-Z]|\s*$))?\.?', lambda m: f' {m[1].lower()}· m·' + ('.' if m[2] else ''), re.I)
    t = sub(r'\b(?!e\.g|i\.e)((?:[A-Za-z]\.){2,})(?=(\s+[A-Z][a-z]+ [a-z]|\s*$)?)', lambda m: spell(m[1].replace('.', '')) + ('.' if m[2] is not None and not m[2].strip() else ''))
    t = sub(r'(?<=[a-z][.!?])(?=[A-Z][a-z])', ' ')
    t = sub(r'\+?(?:\b\d{1,3}[- ])?(?:\(\d{3}\) ?|\b\d{3}[- ])?\b\d{3}-\d{4}\b', lambda m: ', '.join(digits(g) for g in re.findall(r'\d+', m[0])))
    t = sub(r'\b0\d{2,4}(?: \d{3,4}){1,2}\b', lambda m: ', '.join(digits(g) for g in m[0].split()))
    t = sub(r'\b([49])11\b(?!,)', lambda m: digits(m[0]))
    t = sub(r'\bSt\. (?=[A-Z])', 'Saint '); t = sub(r'(?<=[a-z]) St\.', ' Street')
    t = sub(r'\b(No)\. ?(?=\d)', 'number ')
    t = sub(r'\b(' + '|'.join(k.replace('.', r'\.') for k in SHORT if k not in ('no', 'st', 'gen', 'hon', 'col', 'rev', 'ave')) + r')\.(?=\s|,|$)', lambda m: SHORT[m[1].lower()], re.I)
    t = sub(r'\b(Gen|Hon|Col|Rev)\. (?=[A-Z])', lambda m: SHORT[m[1].lower()] + ' '); t = sub(r'\b(Mr|Mrs|Ms|Dr|vs|etc)\b(?!\.)', lambda m: SHORT[m[1].lower()])
    t = sub(r'\b(' + '|'.join(sorted(MONTHS, key=len, reverse=True)) + r')\.?(?= \d)', lambda m: MONTHS[m[1].lower()].title(), re.I)
    t = sub(r'([$£€₹]) ?(' + N + r')(?: (thousand|million|billion|trillion)\b)?', money, re.I)
    t = sub(r'\b(\d{1,2}):(\d{2})\b(?= ?([ap]· m·))?', clock)
    t = sub(r'(?<=\d) ?[-–] ?(?=\d)(?![\d-]*-\d)', ' to ')
    t = sub(r'\b(\d{1,3}(?:,\d{3})+|\d+)(st|nd|rd|th)\b', lambda m: ordinal(int(m[1].replace(',', ''))), re.I)
    t = sub(r"\b(1[1-9]|20)(\d)0'?s\b", lambda m: (lambda y: y[:-1] + 'ies' if y[-1] == 'y' else y + 's')(year(int(m[1] + m[2] + '0'))))
    t = sub(r'\b(January|February|March|April|May|June|July|August|September|October|November|December) (\d{1,2})\b(?!:)', lambda m: f'{m[1]} {ordinal(int(m[2]))}')
    t = sub(r'\b1/2\b', 'one half'); t = sub(r'\b1/4\b', 'one quarter'); t = sub(r'\b3/4\b', 'three quarters'); t = sub(r'(?<=\d)/(?=\d)', ' over ')
    t = sub(r'(?<![\w.])-(?=\d)', 'minus ')
    t = sub(r'(?<![\w.])(' + N + r') ?(' + '|'.join(sorted(UNITS, key=len, reverse=True)) + r')\b(?!\')', lambda m: number(m[1]) + ' ' + (UNITS[m[2].lower()] if m[1] == '1' else many(UNITS[m[2].lower()])), re.I)
    t = sub(r'(?<![\d.,])(1[1-9]\d\d|20\d\d)(?![\d,]\d|\.\d|\d)', lambda m: year(int(m[1])))
    t = sub(r'(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])', ' ')
    t = sub(N, lambda m: number(m[0]))
    t = sub(r'(?<=\w)[.](?=[A-Za-z]{2})', ' dot ')
    for a, b in SIGNS.items(): t = t.replace(a, f' {b} ')
    t = sub(r'["“”„«»()\[\]{}`]', ''); t = sub(r"(?<![A-Za-z])'|'(?![A-Za-z])", lambda m: "'" if m.start() and t[m.start() - 1] == 's' and m.end() < len(t) and t[m.end()] == ' ' else '')
    t = sub(r"[A-Za-z][A-Za-z']*(?![A-Za-z'·])", written) if not shout else t
    return re.sub(r'\s+([,.;:!?])', r'\1', re.sub(r'[ \t]+', ' ', t)).strip()


# ---- words -> sounds
NAMES = dict(zip('abcdefghijklmnopqrstuvwxyz', 'ˈeɪ bˈiː sˈiː dˈiː ˈiː ˈɛf dʒˈiː ˈeɪtʃ ˈaɪ dʒˈeɪ kˈeɪ ˈɛl ˈɛm ˈɛn ˈoʊ pˈiː kjˈuː ˈɑːɹ ˈɛs tˈiː jˈuː vˈiː dˈʌbəljˌuː ˈɛks wˈaɪ zˈiː'.split()))
# How the voice's training text said the short words that carry a sentence.
WEAK = dict(x.split('=') for x in '''the=ðə to=tə and=ænd you=juː a=ɐ i=aɪ of=ʌv he=hiː it=ɪt is=ɪz in=ɪn was=wʌz that=ðæt what=wˌʌt his=hɪz she=ʃiː with=wɪð her=hɜː this=ðɪs
me=mˌiː my=maɪ for=fɔːɹ as=æz but=bˌʌt have=hæv are=ɑːɹ at=æt not=nˌɑːt him=hˌɪm had=hæd be=biː they=ðeɪ we=wiː how=hˌaʊ on=ˌɔn your=jʊɹ will=wɪl by=baɪ so=sˌoʊ were=wɜː would=wʊd
if=ɪf or=ɔːɹ from=fɹʌm can=kæn when=wɛn an=ɐn up=ˌʌp could=kʊd why=wˌaɪ there=ðɛɹ who=hˌuː them=ðˌɛm about=ɐbˌaʊt has=hɐz go=ɡˌoʊ their=ðɛɹ into=ˌɪntʊ which=wˌɪtʃ any=ˌɛni where=wˌɛɹ
should=ʃˌʊd some=sˌʌm down=dˌaʊn these=ðiːz get=ɡɛt our=ˌaʊɚ us=ˌʌs before=bᵻfˌɔːɹ make=mˌeɪk over=ˌoʊvɚ it's=ɪts got=ɡɑːt made=mˌeɪd without=wɪðˌaʊt been=bˌɪn than=ðɐn went=wɛnt its=ɪts
shall=ʃˌæl upon=əpˌɑːn that's=ðæts going=ɡˌoʊɪŋ through=θɹuː i'm=aɪm being=bˌiːɪŋ put=pˌʊt those=ðoʊz might=mˌaɪt while=wˌaɪl what's=wˌʌts he's=hiːz she's=ʃiːz we're=wɪɹ you're=jʊɹ
they're=ðɛɹ i'll=aɪl i've=aɪv you'll=juːl we'll=wiːl i'd=aɪd isn't=ˌɪzənt because=bɪkˈʌz want=wˈɔnt wanted=wˈɔntᵻd didn't=dˈɪdnt cannot=kænˈɑːt de=də'''.split())
FULL = {'a': 'ˈeɪ', 'the': 'ðə', 'to': 'tˈuː', 'of': 'ˈʌv', 'and': 'ˈænd', 'has': 'hˈæz', 'an': 'ˈæn', 'than': 'ðˈæn', 'your': 'jˈʊɹ', 'were': 'wˈɜː', 'into': 'ˈɪntʊ'}      # the same at the end of a phrase
BEFORE_VOWEL = {'the': 'ðɪ', 'to': 'tʊ', 'it': 'ɪɾ', 'at': 'æɾ', 'her': 'hɜːɹ', 'were': 'wɜːɹ'}
NOUN = dict(read=('ɹˈɛd', 'ɹˈiːd'), live=('lˈaɪv', 'lˈɪv'), use=('jˈuːs', 'jˈuːz'), close=('klˈoʊs', 'klˈoʊz'), lead=('lˈiːd', 'lˈiːd'), record=('ɹˈɛkɚd', 'ɹᵻkˈɔːɹd'), present=('pɹˈɛzənt', 'pɹᵻzˈɛnt'),
            object=('ˈɑːbdʒɛkt', 'əbdʒˈɛkt'), project=('pɹˈɑːdʒɛkt', 'pɹədʒˈɛkt'), increase=('ˈɪŋkɹiːs', 'ɪŋkɹˈiːs'), permit=('pˈɜːmɪt', 'pɚmˈɪt'), minute=('mˈɪnɪt', 'mˈɪnɪt'))
VERBAL = set("to will would can could may might must shall should don't didn't doesn't won't can't cannot i you we they please let's".split())
PAST = set('have has had was were been be is are already never just he she it'.split())


def word(w, last, before):
    if '·' in w: n = NAMES[w[0]]; return n + ('' if w[-1] == '·' else 's' if n[-1] == 'f' else 'ᵻz' if n[-1] in 'sʃ' else 'z')
    if len(w) == 1 and w not in 'ai': return NAMES[w]
    if w in NOUN and not (w == 'close' and before in ('so', 'very', 'too')):
        noun, verb = NOUN[w]
        if w == 'read': return noun if before in PAST else verb
        return verb if before in VERBAL or (w in ('live', 'use', 'close') and before not in ('the', 'a', 'of', 'no', 'in', 'and', 'this', 'its')) else noun
    if w in WEAK:
        if not last or w in ('it', 'you', 'him', 'me', 'them', 'her', 'he', 'she', 'us'): return WEAK[w]
        s = WEAK[w].replace('ˌ', 'ˈ'); return FULL.get(w) or (s if 'ˈ' in s else re.sub('([aæɑɔəɛɜɪʊʌiueo])', r'ˈ\1', s, count=1))
    return READ(w)


def sounds(text):
    """Words without punctuation -> ids"""
    w = re.findall(r"[a-z]·s?|[a-z][a-z']*", text.lower()); w = [x.rstrip("'") if not x.endswith("s'") else x for x in w]
    s = [word(x, k == len(w) - 1, w[k - 1] if k else '') for k, x in enumerate(w)]
    for k in range(len(s) - 1):
        if s[k + 1].lstrip('ˈˌ')[:1] in words.VOWEL:
            if w[k] in BEFORE_VOWEL: s[k] = BEFORE_VOWEL[w[k]]
            elif s[k][-1:] == 'ɚ' or s[k][-2:] == 'ɜː': s[k] += 'ɹ'
    return [SYMBOLS[p] for p in re.findall('aɪ|aʊ|ɔɪ|eɪ|oʊ|.', ' '.join(s)) if p in SYMBOLS]


def ids(text):
    parts = [q for q in re.split(r'((?<=[,;:!?])\s+|\s*(?:—|--)\s*|\s+-\s+)', plain(text)) if q.strip(" -—'")]
    out = [START]
    for k, part in enumerate(parts):
        part = part.strip().rstrip("'’ ")
        mark = MARKS.get(part[-1:], 8 if k < len(parts) - 1 else 10)
        s = sounds(part)
        if s: out += [*s, mark, SPACE]
    if len(out) == 1: raise ValueError('No English speech sounds in the text')
    if out[-2] in (8, 11, 12): out[-2] = 10                 # a line that stops mid-sentence still needs an ending
    return [*out[:-1], END]
