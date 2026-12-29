"""Train a voice under 5,000 learned numbers, from random numbers.
  python train/fit.py NAME --data work/data.pt --tokens work/tokens-kept.json --steps 60000
  python train/fit.py NAME2 --start NAME --hear 2.5 --words 5 --control .7 ...      learn from the listeners
  python train/fit.py NAME3 --start NAME2 --quant .24 --hear 2.5 --words 5 ...      settle on a grid, for the QR code
Writes voices/NAME.npz (playable) and work/NAME.pt (to continue from)."""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / 'train')]
from chirplet import net
from chirplet.text import MARKS, SYMBOLS

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('name'); p.add_argument('--data', default='work/data.pt'); p.add_argument('--tokens'); p.add_argument('--start')
p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--steps', type=int, default=60000)
p.add_argument('--batch', type=int, default=24); p.add_argument('--maxlen', type=int, default=900); p.add_argument('--lr', type=float, default=.004)
p.add_argument('--limit', type=int, default=4994, help='most learned numbers allowed'); p.add_argument('--seed', type=int, default=7)
p.add_argument('--harm', type=int, default=18, help='smooth shapes for the 40 harmonic bands'); p.add_argument('--noise', type=int, default=6, help='and for the 24 noise bands')
p.add_argument('--control', type=float, default=1, help='weight of matching the teacher\'s synth numbers')
p.add_argument('--pitch', type=float, default=1); p.add_argument('--critic', type=float, default=.4, help='a training-only network that spots smeared speech')
p.add_argument('--level', type=float, default=1, help='keep each band as loud as the teacher\'s'); p.add_argument('--voicing', type=float, default=.6)
p.add_argument('--hear', type=float, default=0, help='weight of a speech recogniser\'s view'); p.add_argument('--words', type=float, default=0, help='weight of the recogniser spelling the true words')
p.add_argument('--listeners', nargs='+', default=['tiny.en', 'small.en']); p.add_argument('--quant', type=float, default=0, help='round weights to this many standard deviations, a few more at a time')
a = p.parse_args()
G = a.device; torch.set_default_device(G); torch.manual_seed(a.seed); np.random.seed(a.seed)
if a.words and not (a.hear and a.tokens): p.error('--words needs --hear and --tokens')
data = torch.load(a.data, weights_only=True, mmap=True)
inventory = np.array(sorted({1, 2, 3, *MARKS.values(), *SYMBOLS.values()})); index = torch.zeros(256, dtype=torch.long); index[torch.tensor(inventory)] = torch.arange(len(inventory))
blocks = ['tokens.0.', 'tokens.1.', 'frames.0.', 'frames.1.']


def cosine(n, k):      # k smooth shapes over n bands: fixed, not learned
    x = torch.arange(n) + .5
    return torch.stack([torch.cos(math.pi * j * x / n) * (1 if j else .5 ** .5) for j in range(k)], 1) * (2 / n) ** .5


basis = torch.block_diag(torch.eye(2), cosine(40, a.harm), cosine(24, a.noise)); shapes = basis.shape[1]


def fresh(token_width, frame_width):
    r = lambda *q: torch.randn(*q) / q[-1] ** .5
    some = torch.cat([q[2] for q in data[:300]]); on = some[:, 1] > 0           # start from the average frame
    mean = torch.cat([some[on, :1].mean(0), some[:, 1:2].mean(0), some[on, 2:42].mean(0), some[:, 42:].mean(0)]).float().to(G)
    s = {'embedding.weight': torch.randn(len(inventory), 8) * .5, 'proj.weight': r(24, 8), 'proj.bias': torch.zeros(24), 'feat.weight': torch.zeros(24, 8),
         'duration.weight': r(1, 24) * .3, 'duration.bias': torch.full((1,), 2.), 'position.weight': r(24, 2), 'position.bias': torch.zeros(24),
         'soft': torch.full((24,), .5), 'head.weight': r(shapes, 24) * .3, 'head.bias': mean}
    for b, w in zip(blocks, (token_width, token_width, frame_width, frame_width)):
        s.update({b + 'conv.weight': F.pad(torch.ones(24, 1, 1), (2, 2)) + torch.randn(24, 1, 5) * .1, b + 'conv.bias': torch.zeros(24), b + 'first.weight': r(w, 24),
                  b + 'first.bias': torch.randn(w) * .3, b + 'second.weight': r(24, w) * .3, b + 'second.bias': torch.zeros(24)})
    return s


size = lambda s: sum(v.numel() for v in s.values())
if a.start: s = {k: v.to(G).float() for k, v in torch.load(f'work/{a.start}.pt', weights_only=True, map_location=G).items()}
else:
    wide = 24
    while size(s := fresh(10, wide)) > a.limit: wide -= 1
assert size(s) <= a.limit; print(a.name, 'learned numbers:', size(s), flush=True)
s = {n: v.clone().requires_grad_() for n, v in s.items()}

steps = {n: float(np.float16(v.detach().std().clamp_min(.01).item() * a.quant * (.25 if n.endswith('bias') or n == 'soft' else 1))) if v.numel() > 1 else 2 ** -6 for n, v in s.items()} if a.quant else {}
turn = {n: torch.rand(v.shape) for n, v in s.items()}; frozen = 0.


def rounded(final=False):
    if not a.quant: return s
    snap = {n: v + ((v / steps[n]).round() * steps[n] - v).detach() for n, v in s.items()}
    return snap if final else {n: torch.where(turn[n] < frozen, snap[n], v) for n, v in s.items()}


def block(u, b, x, mask):
    y = F.conv1d((x * mask).transpose(1, 2), u[b + 'conv.weight'], u[b + 'conv.bias'], padding=2, groups=24).transpose(1, 2)
    return x + F.linear(F.gelu(F.linear(F.layer_norm(y, (24,)), u[b + 'first.weight'], u[b + 'first.bias'])), u[b + 'second.weight'], u[b + 'second.bias'])


def forward(u, ids, extra, d, tm, fm, idx):          # the same sums as chirplet/net.py, for a whole batch
    x = F.linear(u['embedding.weight'][index[ids]], u['proj.weight'], u['proj.bias']) + F.linear(extra, u['feat.weight'])
    for b in blocks[:2]: x = block(u, b, x, tm)
    long = F.linear(x, u['duration.weight'], u['duration.bias'])[..., 0]
    n = d.gather(1, idx).clamp_min(1).float(); off = torch.arange(fm.shape[1])[None] - (d.cumsum(1) - d).gather(1, idx)
    q = ((off + .5) / n)[..., None]; at = lambda i: x.gather(1, i[..., None].expand(-1, -1, 24)); here = at(idx); last = (tm[..., 0].sum(1).long() - 1)[:, None]
    h = here + u['soft'] * ((q - .5).clamp_min(0) * (at(torch.minimum(idx + 1, last)) - here) + (.5 - q).clamp_min(0) * (at((idx - 1).clamp_min(0)) - here))
    h = h + F.linear(torch.cat([q, (n.log() / 3)[..., None]], -1), u['position.weight'], u['position.bias'])
    for b in blocks[2:]: h = block(u, b, h, fm)
    return long, F.linear(h, basis @ u['head.weight'], u['head.bias'])


hard = torch.tensor([15, 17, 19, 23, 28, 31, 32, 38, 66, 96, 126])      # consonants that carry the words: b d f k p s t z g sh th
extras = {}


def batch(items):
    B, N, T = len(items), max(len(q[0]) for q in items), max(len(q[2]) for q in items); C = dict(device='cpu')
    ids = torch.zeros(B, N, dtype=torch.long, **C); d = ids.clone(); idx = torch.zeros(B, T, dtype=torch.long, **C)
    h = torch.zeros(B, T, 66, **C); tm = torch.zeros(B, N, 1, **C); fm = torch.zeros(B, T, 1, **C); extra = torch.zeros(B, N, 8, **C)
    for j, (q, w, c) in enumerate(items):
        n, t = len(q), len(c); key = q.numpy().tobytes()
        if key not in extras: extras[key] = torch.tensor(net.features(q.numpy()), dtype=torch.float32, **C)
        ids[j, :n] = q; d[j, :n] = w; h[j, :t] = torch.cat([c[:, :2], c[:, 2:].clamp(-12, 4)], 1); tm[j, :n] = 1; fm[j, :t] = 1; extra[j, :n] = extras[key]
        idx[j, :t] = torch.arange(n, **C).repeat_interleave(w.long())
    return [z.to(G) for z in (ids, extra, d, tm, fm, idx, h)]


class Critic(torch.nn.Module):
    def __init__(self):
        super().__init__(); n = torch.nn.utils.parametrizations.spectral_norm; C = torch.nn.Conv1d
        self.net = torch.nn.ModuleList([n(C(66, 128, 5, padding=2)), n(C(128, 128, 5, padding=4, dilation=2)), n(C(128, 128, 5, padding=8, dilation=4)), n(C(128, 1, 3, padding=1))])

    def forward(self, x):
        f = []
        for c in self.net[:3]: x = F.leaky_relu(c(x), .2); f.append(x)
        return self.net[3](x), f


def seen(h, ref):      # what the critic sees: only what can be heard, scaled to about one
    v = (ref[..., 1:2] > 0).float()
    return torch.cat([h[..., :1] * v * 1.5, h[..., 1:2].clamp(-4, 4) / 3, (h[..., 2:42].clamp(-12, 4) + 7) / 3 * v, (h[..., 42:].clamp(-12, 4) + 5) / 3], -1).transpose(1, 2)


def match(long, y, ids, d, tm, fm, idx, h):
    """Distance from the teacher's synth numbers. Harmonic bands only count where the voice sounds."""
    frames, m = fm.sum(), fm[..., 0]
    heard = torch.cat([(.1 + .9 * h[..., 1:2].sigmoid()).expand(-1, -1, 40), torch.ones_like(h[..., 42:])], 2); e = (y - h)[..., 2:] * fm * heard
    w = (.35 + torch.sigmoid(h[..., 2:] + 5)) * (1 + .3 * torch.isin(ids.gather(1, idx), hard)[..., None])
    return (3 * ((long - d.float().log1p()).square() * tm[..., 0]).sum() / tm.sum() + ((y[..., 0] - h[..., 0]).square() * h[..., 1].sigmoid() * m).sum() / frames
            + .15 * (F.smooth_l1_loss(y[..., 1], h[..., 1], reduction='none') * m).sum() / frames + (w * e.abs()).sum() / frames / 64
            + .35 * e.diff(dim=1).abs().sum() / frames / 64 + .5 * e.diff(dim=2).abs().sum() / frames / 63)


def melody(y, h, fm):  # pitch, how far it moves, and how it moves from frame to frame
    on = ((h[..., 1] > 0) & (fm[..., 0] > 0)).float(); c = on.sum(1).clamp_min(2); P, Q = y[..., 0], h[..., 0]
    spread = lambda z: ((z - (z * on).sum(1, keepdim=True) / c[:, None]).square() * on).sum(1).div(c).add(1e-5).sqrt()
    both = on[:, 1:] * on[:, :-1]
    return ((P - Q).abs() * on).sum() / on.sum() + 2 * (spread(P) - spread(Q)).abs().mean() + 4 * ((P.diff(dim=1) - Q.diff(dim=1)).abs() * both).sum() / both.sum().clamp_min(1)


def loudness(y, h, fm):
    v = (h[..., 1:2] > 0).float() * fm; gap = (y - h).clamp(-6, 6)
    side = lambda k, w: ((gap[..., k] * w).sum((0, 1)) / w.sum().clamp_min(1)).abs().mean()
    return side(slice(2, 42), v) + side(slice(42, 66), v) + side(slice(42, 66), fm - v)


def smeared(y, h, fm):
    w, n = fm.transpose(1, 2), fm.sum(); true, fake = seen(h, h) * w, seen(y, h) * w
    r, f = critic(true)[0], critic(fake.detach())[0]
    copt.zero_grad(); (((r - 1).square() * w).sum() / n + (f.square() * w).sum() / n).backward(); copt.step()
    critic.requires_grad_(False); s1, f1 = critic(fake)
    with torch.no_grad(): f0 = critic(true)[1]
    critic.requires_grad_(True)
    return ((s1 - 1).square() * w).sum() / n + 2 * sum(((p - q).abs() * w).sum() / n / 128 for p, q in zip(f1, f0))


def listen(y, h, fm, toks, step):
    quiet = torch.full((66,), -12.); quiet[0] = 0; quiet[1] = -9; B = len(y)
    with torch.no_grad(): A = ear.logmel(torch.where(fm > 0, h, quiet))
    M = ear.logmel(torch.where(fm > 0, y, quiet)); keep = (torch.arange((A.shape[2] + 1) // 2)[None] < (fm.sum(1) * 256 / 240 / 2).long()).float()
    # hiss, level changes and small gaps stop the voice from exploiting quirks of one listener
    hiss = torch.randn_like(A) * .06 * torch.rand(B, 1, 1); shift = .2 * (torch.rand(B, 1, 1) - .5); cut = (torch.rand(B, 1, A.shape[2]) > .03).float()
    spoil = lambda m: (m + hiss + shift) * cut - (1 - cut); who = listeners[step % len(listeners)]
    with torch.no_grad(): fa = who(spoil(A))
    fb = who(spoil(M)); far = sum(((1 - F.cosine_similarity(p, q, -1)) * keep).sum() / keep.sum() for p, q in zip(fa, fb)) / len(fa)
    loss = a.hear * (.5 * (A - M).abs().mean() + far)
    if a.words:
        L = max(map(len, toks)); tk = torch.full((B, L), 50256); mk = torch.zeros(B, L - 1)
        for j, q in enumerate(toks): tk[j, :len(q)] = torch.tensor(q); mk[j, 1:len(q) - 1] = 1
        loss = loss + a.words * ear.words(who, fb[-1], tk, mk)
    return loss


def save():
    u = {n: v.detach() for n, v in rounded(True).items()}; Path('work').mkdir(exist_ok=True); torch.save({n: v.detach().cpu() for n, v in s.items()}, f'work/{a.name}.pt')
    if a.quant: torch.save(dict(steps=steps, harm=a.harm, noise=a.noise, q={n: (v.detach() / steps[n]).round().int().cpu() for n, v in s.items()}), f'work/{a.name}.q.pt')
    v = {n: t.cpu().numpy() for n, t in u.items()}; v['head.weight'] = (basis @ u['head.weight']).cpu().numpy()
    np.savez_compressed(ROOT / f'voices/{a.name}.npz', **v, inventory=inventory)


if a.hear: import ear; listeners = [ear.Ear(n) for n in a.listeners]
tokens = json.load(open(a.tokens)) if a.words else None
if a.critic: critic = Critic().to(G); copt = torch.optim.AdamW(critic.parameters(), lr=4e-4, betas=(.5, .9))
opt = torch.optim.AdamW(s.values(), lr=a.lr, weight_decay=.001)
held = min(96, len(data) // 5); valid = [data[-1 - j] for j in range(held)]; pool = [i for i in range(len(data) - held) if len(data[i][2]) <= a.maxlen]; short = [i for i in pool if len(data[i][2]) <= 230]


def check():
    with torch.no_grad():
        out = []
        for j in range(0, held, 16): ids, extra, d, tm, fm, idx, h = batch(valid[j:j + 16]); out.append(float(match(*forward(rounded(), ids, extra, d, tm, fm, idx), ids, d, tm, fm, idx, h)))
    return np.mean(out)


for step in range(a.steps):
    t = step / a.steps; opt.param_groups[0]['lr'] = a.lr * min(1, t / .03 + .02) * (.01 + .99 * .5 * (1 + math.cos(math.pi * t))); frozen = min(1, 1.25 * t) ** .75
    pick = [(src := short if short and np.random.random() < .2 else pool)[np.random.randint(len(src))] for _ in range(a.batch)]
    ids, extra, d, tm, fm, idx, h = batch([data[i] for i in pick]); long, y = forward(rounded(), ids, extra, d, tm, fm, idx)
    loss = match(long, y, ids, d, tm, fm, idx, h)
    if a.pitch: loss = loss + a.pitch * melody(y, h, fm)
    if a.voicing: loss = loss + a.voicing * (F.binary_cross_entropy_with_logits(y[..., 1], (h[..., 1] > 0).float(), reduction='none') * fm[..., 0]).sum() / fm.sum()
    if a.level: loss = loss + a.level * loudness(y, h, fm)
    if a.critic: loss = loss + a.critic * smeared(y, h, fm)
    if a.hear: loss = a.control * loss + listen(y, h, fm, a.words and [tokens[i] for i in pick], step)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(s.values(), 2.); opt.step()
    if step % max(1, a.steps // 6) == 0: print(f'{t:.0%} step {step} distance from teacher {check():.3f}', flush=True); save()
save(); print('done, distance from teacher', round(float(check()), 3))
# the player must compute exactly what was trained
q, w, c = valid[0]; v = net.load(ROOT / f'voices/{a.name}.npz'); x, _ = net.tokens(v, q.numpy()); mine = net.controls(v, x, w.numpy().astype(int))
ids, extra, d, tm, fm, idx, h = batch([valid[0]])
with torch.no_grad(): gap = float(np.abs(forward(rounded(True), ids, extra, d, tm, fm, idx)[1][0].cpu().numpy() - mine).max())
assert gap < .02, f'player and trainer disagree by {gap}'; print('player matches trainer')
