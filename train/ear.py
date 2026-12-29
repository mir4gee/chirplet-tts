"""A listener the voice can learn from: synth numbers -> approximate Whisper log-mel -> a recogniser's own features.
Every step can be differentiated, so "that was hard to understand" becomes a direction to change the weights in.
Only tiny.en and small.en are used here. base.en is the judge and is never trained on."""
import math
from pathlib import Path
import numpy as np, torch, whisper
from torch.nn import functional as F
from chirplet.synth import F0_REF, F0_SCALE, HARMONICS, HOP, RATE, band_weights

NIM = torch.tensor(band_weights(np.arange(HOP + 1) * RATE / 2 / HOP, 24).T, dtype=torch.float32)
orders = torch.arange(1, HARMONICS + 1).float()
MS = 39 / math.log1p(RATE / 2 / 700)
filt = torch.tensor(np.load(Path(whisper.__file__).parent / 'assets/mel_filters.npz')['mel_80'])
NP = torch.arange(201) * 40 / (RATE / 512); NL = NP.long(); NA = NP - NL       # Whisper: 16 kHz, 400-point FFT


def lobe(df):      # what one pure tone looks like through a Hann window, df in bins of 40 Hz
    w = torch.sinc(df) + .5 * (torch.sinc(df - 1) + torch.sinc(df + 1))
    return w * w * (df.abs() < 2)


def logmel(h):     # [B,T,66] -> [B,80,T'] at Whisper's 10 ms step, level-normalised per clip
    kf = F0_REF * torch.exp(F0_SCALE * h[..., :1]) * orders
    pos = (torch.log1p(kf / 700) * MS).clamp(0, 39); lo = pos.long().clamp(max=38); bands = h[..., 2:42]
    v = bands.gather(-1, lo); la = v + (bands.gather(-1, lo + 1) - v) * (pos - lo)
    amp2 = (2 * la.clamp(max=4.)).exp() * torch.sigmoid(h[..., 1:2]) ** 2 * (kf < 7960)
    env2 = (2 * (h[..., 42:] @ NIM).clamp(max=4.)).exp()
    noise = .39 * (env2[..., NL] * (1 - NA) + env2[..., (NL + 1).clamp(max=256)] * NA)
    c = kf / 40; near = c.detach().floor().long()[..., None] + torch.arange(-1, 3)     # only 4 bins hear each harmonic
    power = amp2[..., None] * lobe(c[..., None] - near) * (near < 201)
    harm = 1e4 * torch.zeros_like(noise).scatter_add(-1, near.clamp(0, 200).flatten(-2), power.flatten(-2))
    m = (harm + noise) @ filt.T
    m = m / m.mean((1, 2), keepdim=True).clamp_min(1e-9)
    m = F.interpolate(m.transpose(1, 2), scale_factor=256 / 240, mode='linear', align_corners=False) * .109
    m = m.clamp_min(1e-10).log10()
    return (torch.maximum(m, m.amax((1, 2), keepdim=True).detach() - 8) + 4) / 4


class Ear:
    """Whisper written out with plain functions, so any clip length works and gradients pass through."""
    def __init__(self, name):
        m = whisper.load_model(name, device='cpu'); s = m.state_dict(); G = filt.device
        self.heads, self.layers = m.dims.n_audio_head, m.dims.n_audio_layer
        self.w = {k[8:]: v.float().to(G) for k, v in s.items() if k.startswith('encoder.')}
        self.d = {k[8:]: v.float().to(G) for k, v in s.items() if k.startswith('decoder.')}
        self.w.setdefault('positional_embedding', m.encoder.positional_embedding.float().to(G))

    def __call__(self, m):
        w = self.w; lin = lambda k, x: F.linear(x, w[k + '.weight'], w.get(k + '.bias'))
        norm = lambda k, x: F.layer_norm(x, x.shape[-1:], w[k + '.weight'], w[k + '.bias'])
        x = F.gelu(F.conv1d(m, w['conv1.weight'], w['conv1.bias'], padding=1))
        x = F.gelu(F.conv1d(x, w['conv2.weight'], w['conv2.bias'], padding=1, stride=2)).transpose(1, 2)
        x = x + w['positional_embedding'][:x.shape[1]]; out = []; B, N, C = x.shape
        split = lambda v: v.view(B, N, self.heads, -1).transpose(1, 2)
        for i in range(self.layers):
            b = f'blocks.{i}.'; y = norm(b + 'attn_ln', x)
            y = F.scaled_dot_product_attention(*(split(lin(b + 'attn.' + k, y)) for k in ('query', 'key', 'value')))
            x = x + lin(b + 'attn.out', y.transpose(1, 2).reshape(B, N, C))
            x = x + lin(b + 'mlp.2', F.gelu(lin(b + 'mlp.0', norm(b + 'mlp_ln', x)))); out.append(x)
        return [*out[:-1], norm('ln_post', x)]


def words(ear, states, tokens, mask):
    """How badly the recogniser spells the true words after hearing `states`."""
    w = ear.d; lin = lambda k, x: F.linear(x, w[k + '.weight'], w.get(k + '.bias'))
    norm = lambda k, x: F.layer_norm(x, x.shape[-1:], w[k + '.weight'], w[k + '.bias'])
    t = tokens[:, :-1]; B, N = t.shape; split = lambda v: v.view(B, v.shape[1], ear.heads, -1).transpose(1, 2)
    x = w['token_embedding.weight'][t] + w['positional_embedding'][:N]
    for i in range(ear.layers):
        for part, src, causal in (('attn', None, True), ('cross_attn', states, False)):
            b = f'blocks.{i}.{part}'; y = norm(b + '_ln', x); s = y if src is None else src
            y = F.scaled_dot_product_attention(split(lin(b + '.query', y)), split(lin(b + '.key', s)), split(lin(b + '.value', s)), is_causal=causal)
            x = x + lin(b + '.out', y.transpose(1, 2).reshape(B, N, -1))
        b = f'blocks.{i}.'; x = x + lin(b + 'mlp.2', F.gelu(lin(b + 'mlp.0', norm(b + 'mlp_ln', x))))
    logits = norm('ln', x) @ w['token_embedding.weight'].T
    loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten(), reduction='none').view(B, N)
    return (loss * mask).sum() / mask.sum()
