"""K 個体ぶんの重みを積み重ねて一度に計算するネット（集団学習用）。1 個体なら K=1。"""
import math

import torch
import torch.nn.functional as F

from pbt_feat import F_AGENT, F_BUL, NB, HEADS, NLOGIT

H = 256
HB = 32
SHAPES = {
    'b1w': (F_BUL, HB), 'b1b': (1, HB), 'b2w': (HB, HB), 'b2b': (1, HB),
    'w1': (F_AGENT + HB, H), 'c1': (1, H), 'w2': (H, H), 'c2': (1, H),
    'pw': (H, NLOGIT), 'pb': (1, NLOGIT), 'v1': (F_AGENT + HB, H), 'vc1': (1, H), 'v2': (H, H), 'vc2': (1, H),
    'vw': (H, 1), 'vb': (1, 1),
}


def init_params(K, device, gen=None):
    p = {}
    for k, sh in SHAPES.items():
        if sh[0] == 1:
            p[k] = torch.zeros(K, *sh, device=device)
        else:
            gain = 0.01 if k == 'pw' else (1.0 if k == 'vw' else math.sqrt(2))
            w = torch.empty(K, *sh, device=device)
            for i in range(K):
                torch.nn.init.orthogonal_(w[i], gain=gain, generator=gen)
            p[k] = w
    return p


def lin(x, w, b):
    return torch.baddbmm(b, x, w)


def forward(p, x, value=True):
    """x: (K,B,3,F_TOTAL) → logits (K,B,3,NLOGIT), v (K,B,3)"""
    K, B = x.shape[0], x.shape[1]
    flat = x[..., :F_AGENT].reshape(K, B * 3, F_AGENT)
    bu = x[..., F_AGENT:].reshape(K, B * 3 * NB, F_BUL)
    ex = bu[..., 5:6].reshape(K, B * 3, NB, 1) > 0.5
    h = F.silu(lin(bu, p['b1w'], p['b1b']))
    h = lin(h, p['b2w'], p['b2b']).reshape(K, B * 3, NB, HB)
    h = torch.where(ex, h, torch.full_like(h, -1e4)).amax(2)
    h = torch.where(ex.any(2), h, torch.zeros_like(h))
    z = torch.cat([flat, h], -1)
    a = F.silu(lin(z, p['w1'], p['c1']))
    a = F.silu(lin(a, p['w2'], p['c2']))
    logits = lin(a, p['pw'], p['pb']).reshape(K, B, 3, NLOGIT)
    if not value:
        return logits, None
    u = F.silu(lin(z, p['v1'], p['vc1']))
    u = F.silu(lin(u, p['v2'], p['vc2']))
    v = lin(u, p['vw'], p['vb']).reshape(K, B, 3)
    return logits, v


def split(logits):
    return torch.split(logits, HEADS, dim=-1)


def sample(logits, greedy=False):
    out = []
    for lg in split(logits):
        if greedy:
            out.append(lg.argmax(-1))
        else:
            g = -torch.log(-torch.log(torch.rand_like(lg).clamp(1e-9, 1 - 1e-9)))
            out.append((lg + g).argmax(-1))
    return torch.stack(out, -1)


def logp_ent(logits, a, hmask):
    """a (...,7) long, hmask (3,7) → logp (...), ent (...)。最後から 2 番目の次元が 3 人"""
    lp, en = 0, 0
    for j, lg in enumerate(split(logits)):
        ls = F.log_softmax(lg.float(), -1)
        m = hmask[:, j]
        lp = lp + ls.gather(-1, a[..., j:j + 1]).squeeze(-1) * m
        en = en - (ls.exp() * ls).sum(-1) * m
    return lp, en
