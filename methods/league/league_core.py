"""リーグ戦の選手の中身（学習と大会で共通）。

選手 = 「場面の特徴 → 3 人ぶんの作戦の選択（離散）」を出すネットワーク
      ＋「選択 → 毎ステップの細かい操作」に直す手書きの下回り（道探し・先読み射撃・射撃の判断）。
選択は 2 ステップ（0.1 秒）保持し、下回りは毎ステップ観測から計算し直す。

1 人あたりの選択（7 つの頭）:
  move   23: 0 止まる / 1-8 東西南北と斜め / 9-20 決まった地点へ道探し / 21 狙う敵へ近づく / 22 狙う敵から離れる
  target  5: 0-2 敵の誰を狙うか（見えていれば先読み、見えていなければ最後に見た所） / 3 進む向き / 4 部屋の中心
  offset  5: 狙いの微調整 [-0.25, -0.08, 0, 0.08, 0.25] rad
  fire    3: 0 撃たない / 1 狙いが合っていて届くときだけ撃つ / 2 撃ち続ける
  ability 2, shield 2, reload 2
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn

MW, MH = 16.0, 10.0
HEADS = [23, 5, 5, 3, 2, 2, 2]
NH = len(HEADS)
PER_AGENT = sum(HEADS)
OFFS = [-0.25, -0.08, 0.0, 0.08, 0.25]
# 自分が青（左）として見た地点
WPS = [(8.0, 5.0), (5.4, 5.0), (3.55, 5.55), (5.4, 8.45), (7.0, 7.55), (7.6, 2.6), (4.6, 1.75),
       (8.0, 9.25), (8.0, 0.65), (1.2, 5.0), (10.6, 5.0), (6.6, 8.7)]
NWP = len(WPS)
BSPEED = [24.0, 13.0, 15.0]
BRANGE = [13.0, 3.5, 7.0]
FEAT = 51 + 48 + 144 + 10 + 12 + 2 + 10 + 9 * 6 + 3 * NWP + 3 * 3


class FastNav:
    """api.Nav と同じ距離表（cache/nav_allpairs.npz）を使い、塞がった格子の寄せ先を前計算して速くしたもの"""
    CELL = 0.25
    NX, NY = 64, 40

    def __init__(self, device, D=None, occ=None):
        self.dev = torch.device(device)
        if D is None:
            try:    # core の道探しと同じ表を使う（core が sys.path にあるとき）
                import api
                _n = api.Nav(device)
                D, occ = _n.D, _n.occ.cpu().numpy()
            except Exception:
                D = None
        if D is None:
            here = os.path.dirname(os.path.abspath(__file__))
            cands = [os.path.join(here, 'nav_allpairs.npz'), os.path.join(here, '..', '..', 'cache', 'nav_allpairs.npz'),
                     os.path.join(here, '..', '..', 'core', 'cache', 'nav_allpairs.npz')]
            path = next(p for p in cands if os.path.exists(p))
            z = np.load(path)
            D, occ = z['D'], z['occ']
        NX, NY = self.NX, self.NY
        # 塞がった格子 → 一番近い通れる格子
        remap = np.arange(NX * NY).reshape(NX, NY)
        free = np.argwhere(~occ)
        for x, y in np.argwhere(occ):
            d = ((free - np.array([x, y])) ** 2).sum(1)
            fx, fy = free[d.argmin()]
            remap[x, y] = fx * NY + fy
        self.remap = torch.tensor(remap.reshape(-1), device=self.dev)
        self.D = torch.as_tensor(D, device=self.dev).half() if not torch.is_tensor(D) else D.to(self.dev)
        nb = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        self.nb = torch.tensor(nb, device=self.dev)
        self.occ = torch.as_tensor(occ, device=self.dev)
        self._build_next()

    def _build_next(self):
        """全ての (いる格子, 目的の格子) について次に進む格子を前計算（道探しを 1 回の参照にする）"""
        NX, NY = self.NX, self.NY
        N = NX * NY
        ar = torch.arange(N, device=self.dev)
        ax, ay = ar // NY, ar % NY
        best = self.D.float().clone()                     # (a, g)
        nxt = ar[:, None].expand(N, N).clone().int()
        for k in range(8):
            ux = (ax + self.nb[k, 0]).clamp(0, NX - 1)
            uy = (ay + self.nb[k, 1]).clamp(0, NY - 1)
            ui = ux * NY + uy
            dd = self.D[ui].float() + torch.where(self.occ[ux, uy], 1e4, 0.0)[:, None]
            better = dd < best - 1e-3
            best = torch.where(better, dd, best)
            nxt = torch.where(better, ui[:, None].int().expand(N, N), nxt)
            del dd, better
        self.next = nxt
        cx = (ar // NY).float()
        cy = (ar % NY).float()
        self.center = torch.stack([(cx + 0.5) * self.CELL, (cy + 0.5) * self.CELL], -1)

    def idx(self, p):
        cx = (p[..., 0] / self.CELL).long().clamp(0, self.NX - 1)
        cy = (p[..., 1] / self.CELL).long().clamp(0, self.NY - 1)
        return self.remap[cx * self.NY + cy]

    def dist_idx(self, a, b):
        return self.D[a, b].float()

    def direction(self, p, q):
        a = self.idx(p)
        g = self.idx(q)
        tgt = self.center[self.next[a, g].long()]
        tgt = torch.where((a == g)[..., None], q, tgt)
        d = tgt - p
        return d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)


class Core:
    """特徴づくりと下回り（ネットワーク以外）"""

    def __init__(self, device, nav=None):
        self.dev = torch.device(device)
        self.nav = nav or FastNav(device)
        dv = self.dev
        self.scale = torch.tensor([MW, MH], device=dv)
        self.wps = torch.tensor(WPS, device=dv)
        self.wp_idx = self.nav.idx(self.wps)
        self.bspeed = torch.tensor(BSPEED, device=dv)
        self.brange = torch.tensor(BRANGE, device=dv)
        self.offs = torch.tensor(OFFS, device=dv)
        a = torch.arange(8, device=dv).float() * (math.pi / 4)
        self.compass = torch.stack([a.cos(), a.sin()], -1)
        self.zone = torch.tensor([8.0, 5.0], device=dv)

    def parse(self, obs):
        s, e = obs['self'], obs['enemy']
        pos = s[..., :2] * self.scale
        face = torch.atan2(s[..., 3], s[..., 2])
        vis = e[..., 0] > 0.5
        ealive = e[..., 1] > 0.5
        known = ealive & (vis | (e[..., 5] < 0.999))
        epos = torch.where(vis[..., None], e[..., 6:8], e[..., 3:5]) * self.scale
        evel = e[..., 10:12] * 3
        return pos, face, vis, known, epos, evel

    @torch.no_grad()
    def features(self, obs):
        n = obs['self'].shape[0]
        pos, face, vis, known, epos, evel = self.parse(obs)
        rel = epos[:, None] - pos[:, :, None]                                   # (n,3,3,2)
        d = rel.norm(dim=-1)
        my_idx = self.nav.idx(pos)                                               # (n,3)
        e_idx = self.nav.idx(epos)                                               # (n,3)
        nd = self.nav.D[my_idx[:, :, None], e_idx[:, None, :]].float().clamp(max=40)
        kf = known[:, None].float().expand(-1, 3, -1)
        pair = torch.stack([kf * rel[..., 0] / MW, kf * rel[..., 1] / MH, kf * d / 10, kf * nd / 20, kf,
                            vis[:, None].float().expand(-1, 3, -1)], -1)
        wpd = self.nav.D[my_idx[:, :, None], self.wp_idx[None, None]].float().clamp(max=40) / 20
        alive = obs['self'][..., 7:8]
        wpd = wpd * alive
        ezd = (epos - self.zone).norm(dim=-1) / 10 * known.float()
        f = torch.cat([obs['self'].reshape(n, -1), obs['enemy'].reshape(n, -1), obs['bullets'].reshape(n, -1),
                       obs['crates'], obs['barriers'].reshape(n, -1), obs['packs'], obs['glob'],
                       pair.reshape(n, -1), wpd.reshape(n, -1), ezd, (pos - self.zone).norm(dim=-1) / 10,
                       known.float()], 1)
        return f

    @torch.no_grad()
    def low_level(self, obs, ch):
        """ch (n,3,7) long の選択 → 操作の辞書（チーム目線）"""
        s = obs['self']
        n = s.shape[0]
        pos, face, vis, known, epos, evel = self.parse(obs)
        mv_c, tg_c, of_c, fi_c = ch[..., 0], ch[..., 1], ch[..., 2], ch[..., 3]
        # 狙う敵
        tj = tg_c.clamp(max=2)
        tpos = epos.gather(1, tj[..., None].expand(-1, -1, 2))                   # (n,3,2)
        tvel = evel.gather(1, tj[..., None].expand(-1, -1, 2))
        tvis = vis.gather(1, tj)
        tknown = known.gather(1, tj) & (tg_c <= 2)
        dvec = tpos - pos
        dist = dvec.norm(dim=-1)
        lead = tpos + tvel * (dist / self.bspeed)[..., None] * tvis[..., None].float() * 0.9
        # 移動
        wp = self.wps[(mv_c - 9).clamp(0, NWP - 1)]                              # (n,3,2)
        chase = mv_c == 21
        goal = torch.where(chase[..., None], torch.where(tknown[..., None], tpos, self.zone.expand(n, 3, 2)), wp)
        nav_dir = self.nav.direction(pos, goal)
        arrived = (goal - pos).norm(dim=-1) < 0.3
        nav_dir = torch.where(arrived[..., None], torch.zeros_like(nav_dir), nav_dir)
        comp = self.compass[(mv_c - 1).clamp(0, 7)]
        away = -dvec / dist.clamp(min=1e-6)[..., None]
        away = torch.where(tknown[..., None], away, torch.zeros_like(away))
        mv = torch.where(((mv_c >= 1) & (mv_c <= 8))[..., None], comp, torch.zeros_like(pos))
        mv = torch.where(((mv_c >= 9) & (mv_c <= 20) | chase)[..., None], nav_dir, mv)
        mv = torch.where((mv_c == 22)[..., None], away, mv)
        # 向き
        mvn = mv.norm(dim=-1)
        mv_ang = torch.where(mvn > 0.1, torch.atan2(mv[..., 1], mv[..., 0]), face)
        aim_t = torch.atan2(lead[..., 1] - pos[..., 1], lead[..., 0] - pos[..., 0])
        zang = torch.atan2(self.zone[1] - pos[..., 1], self.zone[0] - pos[..., 0])
        aim = torch.where(tknown, aim_t, mv_ang)
        aim = torch.where(tg_c == 4, zang, aim)
        aim = torch.where(tg_c == 3, mv_ang, aim)
        aim = aim + self.offs[of_c]
        # 撃つ
        err = ((aim - face + math.pi) % (2 * math.pi) - math.pi).abs()
        tol = torch.where(torch.arange(3, device=self.dev) == 1, torch.full_like(dist, 0.4), 0.35 / dist.clamp(min=0.5) + 0.05)
        smart = tvis & tknown & (err < tol) & (dist < self.brange * 0.95)
        fire = (fi_c == 2) | ((fi_c == 1) & smart)
        dash = torch.where(mvn[..., None] > 0.1, mv / mvn.clamp(min=1e-6)[..., None], torch.stack([face.cos(), face.sin()], -1))
        return {'move': mv, 'aim': aim, 'fire': fire, 'ability': ch[..., 4] == 1, 'shield': ch[..., 5] == 1,
                'reload': ch[..., 6] == 1, 'dash_dir': dash}


class Net(nn.Module):
    def __init__(self, hid=512):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(FEAT, hid), nn.LayerNorm(hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(),
                                  nn.Linear(hid, hid), nn.ReLU())
        self.pi = nn.Linear(hid, 3 * PER_AGENT)
        self.v = nn.Sequential(nn.Linear(hid, 256), nn.ReLU(), nn.Linear(256, 1))
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, f):
        h = self.body(f)
        return self.pi(h).view(-1, 3, PER_AGENT), self.v(h).squeeze(-1)


_PADIDX = {}


def _pad(logits):
    """(…, 3, PER_AGENT) → (…, 3, NH, 23)（使わない所は -inf）"""
    dv = logits.device
    if dv not in _PADIDX:
        idx = torch.zeros(NH, 23, dtype=torch.long)
        msk = torch.zeros(NH, 23, dtype=torch.bool)
        o = 0
        for k, h in enumerate(HEADS):
            idx[k, :h] = torch.arange(o, o + h)
            msk[k, :h] = True
            o += h
        _PADIDX[dv] = (idx.to(dv), msk.to(dv))
    idx, msk = _PADIDX[dv]
    lg = logits[..., idx]
    return torch.where(msk, lg, torch.full_like(lg, -1e9))


def sample(logits, greedy=False):
    ls = torch.log_softmax(_pad(logits), -1)
    if greedy:
        a = ls.argmax(-1)
    else:
        u = torch.rand_like(ls).clamp(1e-10, 1 - 1e-7)
        a = (ls - (-u.log()).log()).argmax(-1)
    lp = ls.gather(-1, a[..., None]).squeeze(-1)
    return a, lp.sum((-1, -2))


def logp_ent(logits, ch):
    ls = torch.log_softmax(_pad(logits), -1)
    lp = ls.gather(-1, ch[..., None]).squeeze(-1)
    ent = -(ls.exp() * ls).sum(-1)
    return lp.sum((-1, -2)), ent.sum((-1, -2))
