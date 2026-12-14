"""qlearn の共通部分: 観測 → 特徴量、選択肢（3 人 × [移動・狙い・動作]）→ 実際の操作、Q ネット。

学習（train.py）と大会用（policy.py）の両方がこれを使う。使うのは api.observe() の結果と固定の地図だけ。
"""
import math

import torch
import torch.nn as nn

import api
import venv as V
import game as G

MW, MH = G.MW, G.MH
# 選手の並び 射手・突撃・盾
SPD = [G.ROLE[r]['bullet_speed'] for r in 'SBG']
RNG = [G.ROLE[r]['bullet_range'] for r in 'SBG']
TOL = [0.05, 0.22, 0.10]          # 撃つときの狙いのずれの許容（rad）

# 移動の選択肢
WAYPOINTS = [(5.4, 8.45), (4.6, 1.75), (7.0, 7.55), (7.6, 2.6), (3.55, 5.55)]   # 北の陣地・南の細道・北の扉・南の扉・広場の箱
N_MOVE = 20      # 0 止まる, 1-8 方角, 9 部屋, 10 狙う敵へ, 11 回復, 12 自陣へ下がる, 13/14 横に回る, 15-19 地点
N_TGT = 4        # 0-2 敵 j, 3 一番近い敵
N_MODE = 4       # 0 通常（自動で撃つ）, 1 撃たずにリロード, 2 特技＋撃つ, 3 射手・突撃=見えない敵へも撃つ／盾=盾を上げる
N_BR = [N_MOVE, N_TGT, N_MODE]
N_OPT = sum(N_BR)                 # 1 人あたり 28
FEAT_DIM = None                   # 下で計算


class Geo:
    """地図の固定部分（端末ごと）"""

    def __init__(self, dev, nav=None):
        self.dev = dev
        self.nav = nav or api.Nav(dev)
        self.walls = torch.tensor(api.WALLS, device=dev)                       # (W,4)
        c = torch.tensor(api.CRATES, device=dev)
        self.crate_c = c
        self.crate_r = torch.cat([c - 0.32, c + 0.32], 1)                      # (C,4)
        self.packs = torch.tensor(api.PACKS, device=dev)
        self.zone = torch.tensor(api.ZONE, device=dev)
        self.wps = torch.tensor(WAYPOINTS, device=dev)
        self.retreat = torch.tensor([1.2, 5.0], device=dev)
        self.scale = torch.tensor([MW, MH], device=dev)
        self.spd = torch.tensor(SPD, device=dev)
        self.rng = torch.tensor(RNG, device=dev)
        self.tol = torch.tensor(TOL, device=dev)
        a = torch.arange(8, device=dev).float() * (math.pi / 4)
        self.dirs = torch.stack([a.cos(), a.sin()], -1)                         # (8,2)

    def rects(self, obs):
        """見通しを遮るもの (n,R,4)"""
        n = obs['crates'].shape[0]
        far = torch.tensor([-100.0, -100.0, -99.9, -99.9], device=self.dev)
        cr = torch.where((obs['crates'] > 0)[..., None], self.crate_r.expand(n, -1, 4), far)
        b = obs['barriers']
        on = b[..., 4] > 0
        cx, cy = b[..., 1] * MW, b[..., 2] * MH
        tall = b[..., 3] > 0.5
        hw = torch.where(tall, 0.12, 0.7)
        hh = torch.where(tall, 0.7, 0.12)
        br = torch.stack([cx - hw, cy - hh, cx + hw, cy + hh], -1)
        br = torch.where(on[..., None], br, far)
        return torch.cat([self.walls.expand(n, -1, 4), cr, br], 1)


def parse(obs, geo):
    """よく使う量を取り出す"""
    s, e = obs['self'], obs['enemy']
    pos = s[..., :2] * geo.scale
    face = torch.atan2(s[..., 3], s[..., 2])
    vis = e[..., 0] > 0.5
    ealive = e[..., 1] > 0.5
    last = e[..., 3:5] * geo.scale
    known = (last.abs().sum(-1) > 0) | vis
    cur = e[..., 6:8] * geo.scale
    epos = torch.where(vis[..., None], cur, last)
    evel = e[..., 10:12] * 3
    return dict(pos=pos, face=face, vis=vis, ealive=ealive, known=known & ealive, epos=epos, evel=evel,
                alive=s[..., 7] > 0.5, ammo=s[..., 9], reloading=s[..., 10] > 0.5)


def los(geo, rects, p_from, p_to):
    """p_from (n,A,2) → p_to (n,B,2) の見通し (n,A,B)"""
    t = V.seg_aabb(p_from[:, :, None, None], p_to[:, None, :, None], rects[:, None, None])
    return ~(t < 0.999).any(-1)


def features(obs, prev_opt, geo):
    """特徴量 (n,D)。prev_opt: (n,3,3) 直前の選択肢（-1=なし）"""
    n = obs['self'].shape[0]
    P = parse(obs, geo)
    pos, epos = P['pos'], P['epos']
    rects = geo.rects(obs)
    raw = [obs['self'].reshape(n, -1), obs['enemy'].reshape(n, -1), obs['glob'], obs['crates'],
           obs['barriers'].reshape(n, -1), obs['packs']]
    # 自分 i と敵 j の組
    d = epos[:, None] - pos[:, :, None]                                        # (n,3,3,2)
    dist = d.norm(dim=-1)
    navd = geo.nav.dist(pos[:, :, None].expand(-1, -1, 3, -1), epos[:, None].expand(-1, 3, -1, -1))
    known = P['known'][:, None].expand(-1, 3, -1).float()
    visf = P['vis'][:, None].expand(-1, 3, -1).float()
    lo = los(geo, rects, pos, epos).float()
    ef = torch.atan2(-d[..., 1], -d[..., 0])                                   # 敵から自分への向き
    eface = torch.atan2(obs['enemy'][..., 9], obs['enemy'][..., 8])[:, None]
    facing = torch.cos(V.angwrap(ef - eface)) * visf
    myang = torch.cos(V.angwrap(torch.atan2(d[..., 1], d[..., 0]) - P['face'][:, :, None]))
    pair = torch.stack([known, visf, known * d[..., 0] / MW, known * d[..., 1] / MH, known * dist / 10,
                        known * (navd / 20).clamp(max=2), known * lo, facing, known * myang,
                        (dist < geo.rng[None, :, None]).float() * known], -1)
    # 自分ごと
    zd = (geo.nav.dist(pos, geo.zone.expand_as(pos)) / 20).clamp(max=2)
    p0 = (geo.nav.dist(pos, geo.packs[0].expand_as(pos)) / 20).clamp(max=2)
    p1 = (geo.nav.dist(pos, geo.packs[1].expand_as(pos)) / 20).clamp(max=2)
    zdir = geo.nav.direction(pos, geo.zone.expand_as(pos))
    inz = ((pos - geo.zone).norm(dim=-1) < G.ZONE_R).float()
    # 敵の弾の危険度
    b = obs['bullets']
    benemy = (b[..., 4] > 0.5) & (b[..., 5] > 0.5)
    bp = b[..., :2] * geo.scale
    bv = b[..., 2:4] * 24
    rel = pos[:, :, None] - bp[:, None]                                        # (n,3,K,2)
    vv = (bv * bv).sum(-1).clamp(min=1e-6)[:, None]
    tca = ((rel * bv[:, None]).sum(-1) / vv).clamp(0, 0.6)
    closest = (rel - bv[:, None] * tca[..., None]).norm(dim=-1)
    dang = benemy[:, None] & (closest < 0.5) & ((rel * bv[:, None]).sum(-1) > 0)
    dscore = torch.where(dang, 0.6 - tca, torch.zeros_like(tca))
    dmax, didx = dscore.max(-1)
    bvd = torch.gather(bv[:, None].expand(-1, 3, -1, -1), 2, didx[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
    bvd = bvd / bvd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    near_b = (benemy[:, None] & (rel.norm(dim=-1) < 3)).float().sum(-1) / 5
    me = torch.stack([zd, p0, p1, zdir[..., 0], zdir[..., 1], inz, dmax / 0.6, bvd[..., 0] * (dmax > 0),
                      bvd[..., 1] * (dmax > 0), near_b], -1)
    # 味方どうし
    al = torch.stack([pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0], pos[:, 2] - pos[:, 1]], 1) / 10
    # 直前の選択肢
    oh = []
    for k, m in enumerate(N_BR):
        o = prev_opt[..., k]
        oh.append(torch.nn.functional.one_hot(o.clamp(min=0), m).float() * (o >= 0)[..., None].float())
    oh = torch.cat(oh, -1).reshape(n, -1)
    f = torch.cat(raw + [pair.reshape(n, -1), me.reshape(n, -1), al.reshape(n, -1), oh], 1)
    return f.clamp(-4, 4)


def feat_dim():
    return 51 + 48 + 10 + 10 + 12 + 2 + 90 + 30 + 6 + 3 * N_OPT


FEAT_DIM = feat_dim()


def control(obs, opt, geo):
    """選択肢 opt (n,3,3) [移動, 狙い, 動作] → 操作の辞書（チーム目線）。毎ステップ呼ぶ。"""
    n = obs['self'].shape[0]
    dev = geo.dev
    P = parse(obs, geo)
    pos, face = P['pos'], P['face']
    mv_o, tg_o, md_o = opt[..., 0], opt[..., 1], opt[..., 2]
    # 狙う敵
    d = P['epos'][:, None] - pos[:, :, None]                                   # (n,3,3,2)
    dist = d.norm(dim=-1)
    vis3 = P['vis'][:, None].expand(-1, 3, -1) & P['ealive'][:, None]
    known3 = P['known'][:, None].expand(-1, 3, -1)
    dv_ = torch.where(vis3, dist, torch.where(known3, dist + 50, torch.full_like(dist, 999.0)))
    near = dv_.argmin(-1)
    j = torch.where(tg_o < 3, tg_o, near)
    tvalid = known3.gather(2, j[..., None])[..., 0]
    tvis = vis3.gather(2, j[..., None])[..., 0]
    tp = P['epos'].gather(1, j[..., None].expand(-1, -1, 2))
    tv = P['evel'].gather(1, j[..., None].expand(-1, -1, 2))
    td = dist.gather(2, j[..., None])[..., 0]
    lead = tp + tv * (td / geo.spd)[..., None] * 0.9
    aimp = torch.where(tvis[..., None], lead, tp)
    # 移動
    goal = geo.zone.expand(n, 3, 2).clone()
    goal = torch.where((mv_o == 10)[..., None] & tvalid[..., None], tp, goal)
    pk = obs['packs'] > 0.5                                                    # (n,2)
    pd = torch.stack([(pos - geo.packs[k]).norm(dim=-1) + 99 * (~pk[:, k:k + 1]).float() for k in range(2)], -1)
    pki = pd.argmin(-1)
    anyp = pk.any(-1, keepdim=True).expand(-1, 3)
    goal = torch.where(((mv_o == 11) & anyp)[..., None], geo.packs[pki], goal)
    goal = torch.where((mv_o == 12)[..., None], geo.retreat.expand(n, 3, 2), goal)
    for k in range(len(WAYPOINTS)):
        goal = torch.where((mv_o == 15 + k)[..., None], geo.wps[k].expand(n, 3, 2), goal)
    ndir = geo.nav.direction(pos, goal)
    arrived = (goal - pos).norm(dim=-1) < 0.3
    ndir = torch.where(arrived[..., None], torch.zeros_like(ndir), ndir)
    mv = ndir
    compass = geo.dirs[(mv_o - 1).clamp(0, 7)]
    mv = torch.where(((mv_o >= 1) & (mv_o <= 8))[..., None], compass, mv)
    mv = torch.where((mv_o == 0)[..., None], torch.zeros_like(mv), mv)
    # 横に回る（狙う敵、いなければ部屋に対して）
    ref = torch.where(tvalid[..., None], tp - pos, geo.zone - pos)
    ref = ref / ref.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    perp = torch.stack([-ref[..., 1], ref[..., 0]], -1)
    mv = torch.where((mv_o == 13)[..., None], perp, mv)
    mv = torch.where((mv_o == 14)[..., None], -perp, mv)
    # 狙い
    mvn = mv.norm(dim=-1)
    mv_ang = torch.atan2(mv[..., 1], mv[..., 0])
    z_ang = torch.atan2(geo.zone[1] - pos[..., 1], geo.zone[0] - pos[..., 0])
    t_ang = torch.atan2(aimp[..., 1] - pos[..., 1], aimp[..., 0] - pos[..., 0])
    aim = torch.where(tvalid, t_ang, torch.where(mvn > 0.1, mv_ang, z_ang))
    err = V.angwrap(aim - face).abs()
    # 撃つ
    rects = geo.rects(obs)
    lo = los(geo, rects, pos, aimp)                                            # (n,3,3) 自分 i → 各自の狙い点
    lo = torch.diagonal(lo, dim1=1, dim2=2)
    inr = td < geo.rng * 0.95
    can = tvis & inr & lo & (err < geo.tol)
    sup = tvalid & ~tvis & inr & (err < geo.tol * 2)
    is_g = torch.zeros(n, 3, dtype=torch.bool, device=dev)
    is_g[:, 2] = True
    fire = torch.where(md_o == 1, torch.zeros_like(can), can)
    fire = fire | ((md_o == 3) & ~is_g & sup)
    shield = (md_o == 3) & is_g & tvalid
    fire = fire & ~shield
    nofight = ~(tvis & (td < geo.rng * 1.3))
    full = P['ammo'] > 0.99
    reload = ~full & ~P['reloading'] & ((md_o == 1) | (nofight & (md_o != 3)) | (P['ammo'] < 0.01))
    ability = md_o == 2
    ddir = torch.where(mvn[..., None] > 0.1, mv, perp)
    return {'move': mv, 'aim': aim, 'fire': fire, 'ability': ability, 'shield': shield, 'reload': reload,
            'dash_dir': ddir}


class QNet(nn.Module):
    """分岐つきの決闘型 Q: Q = V + Σ_{人, 分岐} (A - 平均A)。LayerNorm（PQN の要点）。"""

    def __init__(self, d_in=FEAT_DIM, h=512, depth=3):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.v = nn.Linear(h, 1)
        self.a = nn.Linear(h, 3 * N_OPT)

    def forward(self, x):
        z = self.body(x)
        v = self.v(z)[..., 0]
        a = self.a(z).reshape(*x.shape[:-1], 3, N_OPT)
        parts, o = [], 0
        for m in N_BR:
            p = a[..., o:o + m]
            parts.append(p - p.mean(-1, keepdim=True))
            o += m
        return v, parts               # parts: 3 個 (…,3,m)

    @staticmethod
    def greedy(parts):
        return torch.stack([p.argmax(-1) for p in parts], -1)                  # (…,3,3)

    @staticmethod
    def value_of(v, parts, opt):
        q = v
        for k, p in enumerate(parts):
            q = q + p.gather(-1, opt[..., k:k + 1])[..., 0].sum(-1)
        return q

    @staticmethod
    def max_value(v, parts):
        q = v
        for p in parts:
            q = q + p.amax(-1).sum(-1)
        return q


def explore(opt, eps, gen=None):
    """分岐ごとに確率 eps でばらばらの選択肢に置き換える。eps: (n,) か float"""
    n = opt.shape[0]
    dev = opt.device
    if not torch.is_tensor(eps):
        eps = torch.full((n,), float(eps), device=dev)
    out = opt.clone()
    for k, m in enumerate(N_BR):
        r = torch.randint(0, m, (n, 3), device=dev)
        flip = torch.rand(n, 3, device=dev) < eps[:, None]
        out[..., k] = torch.where(flip, r, out[..., k])
    return out


class Agent:
    """選択肢を 4 ステップ（0.2 秒）保つ。大会でも学習の評価でも使う。"""
    HOLD = 4

    def __init__(self, n, dev, net, geo, eps=0.0):
        self.n, self.dev, self.net, self.geo, self.eps = n, dev, net, geo, eps
        self.opt = torch.zeros(n, 3, 3, dtype=torch.long, device=dev)
        self.prev = torch.full((n, 3, 3), -1, dtype=torch.long, device=dev)
        self.k = 0

    def reset(self, mask):
        self.prev[mask] = -1
        self.opt[mask] = 0
        if mask.all():
            self.k = 0

    @torch.no_grad()
    def act(self, obs):
        if self.k % self.HOLD == 0:
            f = features(obs, self.prev, self.geo)
            v, parts = self.net(f)
            o = QNet.greedy(parts)
            if self.eps > 0:
                o = explore(o, self.eps)
            self.opt = o
            self.prev = o
        self.k += 1
        return control(obs, self.opt, self.geo)
