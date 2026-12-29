"""A whole voice in one QR code, and back.
  python train/qr.py pack work/NAME.q.pt NAME.png        needs a voice trained with --quant
  python train/qr.py unpack NAME.png voices/NEW.npz      from the picture alone
Payload: sizes, which symbols the voice knows, a grid step and spread per tensor, then the weights, range coded:
common values cost few bits and rare ones more, about 4.3 bits each. A version 40-L code holds 4,296 characters."""
import io, math, struct, sys
from pathlib import Path
import cv2, numpy as np
D, BITS, HEAD = 24, 16, 38
ALPHA = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:'
BLOCKS = ('tokens.0.', 'tokens.1.', 'frames.0.', 'frames.1.')


def layout(widths, shapes, symbols):
    out = [('embedding.weight', (symbols, 8)), ('proj.weight', (D, 8)), ('proj.bias', (D,)), ('feat.weight', (D, 8)), ('duration.weight', (1, D)), ('duration.bias', (1,)),
           ('position.weight', (D, 2)), ('position.bias', (D,)), ('soft', (D,)), ('head.weight', (shapes, D)), ('head.bias', (66,))]
    for b, n in zip(BLOCKS, widths):
        out += [(b + 'conv.weight', (D, 1, 5)), (b + 'conv.bias', (D,)), (b + 'first.weight', (n, D)), (b + 'first.bias', (n,)), (b + 'second.weight', (D, n)), (b + 'second.bias', (D,))]
    return out


def table(code):       # how often each whole number is expected, for a given spread
    spread = 2 ** ((code - 16) / 8); R = min(int(spread * 7) + 2, 2000); x = np.arange(-R, R + 1)
    p = np.exp(-.5 * (x / spread) ** 2) / 2.5066 + .35 * np.exp(-np.abs(x) / (spread * .75))
    f = np.maximum(1, np.floor(p / p.sum() * ((1 << BITS) - 2 * R - 1))).astype(int); f[R] += (1 << BITS) - f.sum()
    return R, f, np.r_[0, np.cumsum(f)]


def to_text(data):
    s = ''
    for i in range(0, len(data), 2):
        n = int.from_bytes(data[i:i + 2], 'big')
        for _ in range(len(data[i:i + 2]) + 1): s += ALPHA[n % 45]; n //= 45
    return s


def to_bytes(s): return b''.join(sum(ALPHA.index(c) * 45 ** j for j, c in enumerate(s[i:i + 3])).to_bytes(len(s[i:i + 3]) - 1, 'big') for i in range(0, len(s), 3))


def cosine(n, k):
    x = np.arange(n) + .5
    return np.stack([np.cos(np.pi * j * x / n) * (1 if j else .5 ** .5) for j in range(k)], 1) * (2 / n) ** .5


def pack(source, png):
    import segno, torch
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); from chirplet.text import MARKS, SYMBOLS
    z = torch.load(source, weights_only=True); q = {n: v.numpy() for n, v in z['q'].items()}
    known = np.zeros(256, np.uint8); known[sorted({1, 2, 3, *MARKS.values(), *SYMBOLS.values()})] = 1
    widths = [len(q[b + 'first.bias']) for b in BLOCKS]; names = layout(widths, 2 + z['harm'] + z['noise'], int(known.sum()))
    assert {n: s for n, s in names} == {n: v.shape for n, v in q.items()}, 'this voice has a different shape'
    side, symbols = b'', []
    for n, _ in names:
        v = q[n]; code = int(np.clip(round(8 * math.log2(max(v.astype(float).std() if v.size > 1 else abs(v).max(), .3))) + 16, 0, 255))
        while abs(v).max() > table(code)[0]: code += 1
        t = table(code); side += struct.pack('<eB', z['steps'][n], code); symbols += [(int(x), t) for x in v.ravel()]
    x = 1
    for v, (R, f, c) in reversed(symbols): n = int(f[v + R]); x = ((x // n) << BITS) + x % n + int(c[v + R])
    data = bytes([*widths, z['harm'], z['noise']]) + np.packbits(known).tobytes() + side + x.to_bytes((x.bit_length() + 7) // 8, 'big'); text = to_text(data)
    print(len(symbols), 'weights,', len(data), 'bytes,', len(text), 'of 4296 characters')
    if len(text) > 4296: sys.exit('Too big for one QR code: train with a larger --quant')
    for mask in range(8):  # eight equal ways to draw a code; readers fail on some, so keep one that reads back at three sizes
        f = io.BytesIO(); segno.make(text, version=40, error='l', mode='alphanumeric', boost_error=False, mask=mask).save(f, kind='png', scale=8, border=4)
        im = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), 0)
        if all(cv2.QRCodeDetector().detectAndDecode(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST))[0] == text for k in (.75, 1, 1.5)):
            Path(png).write_bytes(f.getvalue()); return print('reads back exactly:', png)
    sys.exit('No drawing of this code reads back')


def unpack(png, out):
    text = cv2.QRCodeDetector().detectAndDecode(cv2.imread(png, 0))[0]
    if not text: sys.exit('QR code could not be read')
    data = to_bytes(text); widths = list(data[:4]); harm, noise = data[4:6]; known = np.flatnonzero(np.unpackbits(np.frombuffer(data[6:HEAD], np.uint8)))
    names = layout(widths, 2 + harm + noise, len(known)); at = HEAD + 3 * len(names); x = int.from_bytes(data[at:], 'big'); v = {}
    for i, (n, shape) in enumerate(names):
        step, code = struct.unpack('<eB', data[HEAD + 3 * i:HEAD + 3 + 3 * i]); R, f, c = table(code); o = []
        for _ in range(int(np.prod(shape))): low = x & ((1 << BITS) - 1); j = int(np.searchsorted(c, low, 'right')) - 1; x = int(f[j]) * (x >> BITS) + low - int(c[j]); o.append(j - R)
        v[n] = np.array(o, float).reshape(shape) * step
    assert x == 1, 'damaged code'
    B = np.zeros((66, 2 + harm + noise)); B[:2, :2] = np.eye(2); B[2:42, 2:2 + harm] = cosine(40, harm); B[42:, 2 + harm:] = cosine(24, noise)
    v['head.weight'] = B @ v['head.weight']; np.savez(out, **v, inventory=known); print('voice written to', out)


if __name__ == '__main__': {'pack': pack, 'unpack': unpack}[sys.argv[1]](*sys.argv[2:])
