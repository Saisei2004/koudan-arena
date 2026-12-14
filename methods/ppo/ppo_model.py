"""方策（見えるものだけ）と評価役（学習時だけ全部見える）。物ごとの注意機構＋GRU、3 人で重みを共有。"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import ppo_feat as FT

D = 128
H = 256
HEADS = [FT.N_MOVE, FT.N_AIM, 2, 2, 2, 2]     # move, aim, fire, ability, shield, reload
ROLE_G = 2


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=5.0):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('var', torch.ones(dim))
        self.register_buffer('count', torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x, m=None):
        x = x.reshape(-1, x.shape[-1]).float()
        if m is not None:
            x = x[m.reshape(-1)]
        if x.shape[0] < 2:
            return
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


ENTS = [('mate', FT.F_MATE, None), ('enemy', FT.F_ENEMY, None), ('bul', FT.F_BUL, 'bul_m'),
        ('crate', FT.F_CRATE, 'crate_m'), ('bar', FT.F_BAR, 'bar_m')]


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_self = RunningNorm(FT.F_SELF)
        self.norms = nn.ModuleDict({k: RunningNorm(d) for k, d, _ in ENTS})
        self.e_self = nn.Linear(FT.F_SELF, D)
        self.e = nn.ModuleDict({k: nn.Linear(FT.F_SELF + d, D) for k, d, _ in ENTS})
        self.e2 = nn.Linear(D, D)
        self.attn = nn.MultiheadAttention(D, 4, batch_first=True)
        self.ln1 = nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.ReLU(), nn.Linear(2 * D, D))
        self.ln2 = nn.LayerNorm(D)
        self.post = nn.Sequential(nn.Linear(2 * D, H), nn.ReLU())

    @torch.no_grad()
    def update_norms(self, f):
        self.n_self.update(f['self'])
        for k, _, mk in ENTS:
            self.norms[k].update(f[k], None if mk is None else f[mk])

    def forward(self, f):
        """f の各値は (B, ...)。返り値 (B,H)"""
        s = self.n_self(f['self'])
        toks = [F.relu(self.e_self(s))[:, None]]
        masks = [torch.ones(s.shape[0], 1, dtype=torch.bool, device=s.device)]
        for k, _, mk in ENTS:
            x = self.norms[k](f[k])
            x = torch.cat([s[:, None].expand(-1, x.shape[1], -1), x], -1)
            toks.append(F.relu(self.e[k](x)))
            masks.append(torch.ones(x.shape[:2], dtype=torch.bool, device=s.device) if mk is None else f[mk])
        tok = torch.cat(toks, 1)
        tok = F.relu(self.e2(tok)) + tok
        m = torch.cat(masks, 1)
        a, _ = self.attn(tok, tok, tok, key_padding_mask=~m, need_weights=False)
        tok = self.ln1(tok + a)
        tok = self.ln2(tok + self.ff(tok))
        mf = m.to(tok.dtype)[..., None]
        pooled = (tok * mf).sum(1) / mf.sum(1)
        return self.post(torch.cat([tok[:, 0], pooled], -1))


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi_enc = Encoder()
        self.v_enc = Encoder()
        self.pi_rnn = nn.GRUCell(H, H)
        self.v_rnn = nn.GRUCell(H, H)
        self.pi_head = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, sum(HEADS)))
        self.v_head = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, 1))
        nn.init.orthogonal_(self.pi_head[-1].weight, 0.01)
        nn.init.zeros_(self.pi_head[-1].bias)

    def update_norms(self, fp, fv):
        self.pi_enc.update_norms(fp)
        self.v_enc.update_norms(fv)

    def pi_step(self, fp, h):
        hp = self.pi_rnn(self.pi_enc(fp).float(), h)
        return self.pi_head(hp).float(), hp

    def v_step(self, fv, h):
        hv = self.v_rnn(self.v_enc(fv).float(), h)
        return self.v_head(hv)[:, 0].float(), hv


def split(logits, aim_ok):
    out = list(torch.split(logits, HEADS, -1))
    out[1] = out[1].masked_fill(~aim_ok, -1e9)
    return out


def head_valid(role):
    """(B,) 役 → (B,6) その頭を使うか（盾は盾役だけ）"""
    v = torch.ones(role.shape[0], 6, dtype=torch.bool, device=role.device)
    v[:, 4] = role == ROLE_G
    return v


def sample(logits, aim_ok, role, greedy=False):
    parts = split(logits, aim_ok)
    hv = head_valid(role)
    acts, lp = [], 0
    for i, l in enumerate(parts):
        d = torch.distributions.Categorical(logits=l)
        a = l.argmax(-1) if greedy else d.sample()
        a = torch.where(hv[:, i], a, torch.zeros_like(a))
        acts.append(a)
        lp = lp + d.log_prob(a) * hv[:, i]
    return torch.stack(acts, -1), lp


def logp_ent(logits, aim_ok, role, act):
    parts = split(logits, aim_ok)
    hv = head_valid(role)
    lp, ent = 0, 0
    for i, l in enumerate(parts):
        d = torch.distributions.Categorical(logits=l)
        lp = lp + d.log_prob(act[:, i]) * hv[:, i]
        ent = ent + d.entropy() * hv[:, i]
    return lp, ent
