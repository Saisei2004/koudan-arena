"""codeevo の候補が共通で使う道具（obs だけから計算する。環境の中身は読まない）。

座標はすべて「自分が青（左側）」の目線。obs の正規化を外して m 単位に戻して使う。
"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_core():
    """api.py のある core を探す（entries/<名前>/、submissions/<名前>/<時刻>/、研究室の ~/arena/... どこからでも）"""
    d = HERE
    for _ in range(6):
        for c in (d, os.path.join(d, 'core')):
            if os.path.exists(os.path.join(c, 'api.py')) and os.path.exists(os.path.join(c, 'venv.py')):
                return c
        d = os.path.dirname(d)
    return None


if 'api' not in sys.modules:
    _CORE = _find_core()
    if _CORE and _CORE not in sys.path:
        sys.path.insert(0, _CORE)
import api  # noqa: E402

V = api.V

MW, MH = api.MW, api.MH
ROLES = ['S', 'B', 'G']
R = api.ROLE
BSPEED = [R[r]['bullet_speed'] for r in ROLES]
BRANGE = [R[r]['bullet_range'] for r in ROLES]
HPMAX = [R[r]['hp'] for r in ROLES]
SPEED = [R[r]['speed'] for r in ROLES]
TWO_PI = 2 * math.pi

_NAV = {}


def get_nav(dev):
    k = str(dev)
    if k not in _NAV:
        _NAV[k] = api.Nav(dev)
    return _NAV[k]


def angwrap(a):
    return (a + math.pi) % TWO_PI - math.pi


class Geo:
    """地形（壁・箱・防壁）と見通しの計算"""

    def __init__(self, dev):
        self.dev = dev
        self.walls = torch.tensor(api.WALLS, device=dev)                       # (W,4)
        c = torch.tensor(api.CRATES, device=dev)
        self.crate_c = c
        self.crate_r = torch.cat([c - 0.32, c + 0.32], 1)                      # (C,4)
        self.far = torch.tensor([-100.0, -100.0, -99.9, -99.9], device=dev)
        self.scale = torch.tensor([MW, MH], device=dev)
        self.zone = torch.tensor(api.ZONE, device=dev)
        self.packs = torch.tensor(api.PACKS, device=dev)

    def rects(self, obs, own_barrier=True, enemy_barrier=True):
        """(n,R,4) 見通し・弾を遮るもの"""
        n = obs['self'].shape[0]
        rs = [self.walls.expand(n, -1, 4)]
        alive = obs['crates'] > 0
        rs.append(torch.where(alive[..., None], self.crate_r.expand(n, -1, 4), self.far.expand(n, self.crate_r.shape[0], 4)))
        b = obs['barriers']                                                     # (n,2,6)
        on = b[..., 4] > 0
        cx, cy = b[..., 1] * MW, b[..., 2] * MH
        narrow = b[..., 3] > 0.5
        hw = torch.where(narrow, 0.12, 0.7)
        hh = torch.where(narrow, 0.7, 0.12)
        br = torch.stack([cx - hw, cy - hh, cx + hw, cy + hh], -1)
        use = torch.tensor([own_barrier, enemy_barrier], device=self.dev)
        br = torch.where((on & use)[..., None], br, self.far.expand(n, 2, 4))
        rs.append(br)
        return torch.cat(rs, 1)

    @staticmethod
    def los(p, q, rects):
        """p (n,A,2) から q (n,B,2) が見通せるか (n,A,B)"""
        t = V.seg_aabb(p[:, :, None, None], q[:, None, :, None], rects[:, None, None])
        return ~(t < 0.999).any(-1)


def unpack(obs, geo):
    """obs を m 単位の扱いやすい形に"""
    s, e = obs['self'], obs['enemy']
    sc = geo.scale
    o = {}
    o['pos'] = s[..., :2] * sc
    o['face'] = torch.atan2(s[..., 3], s[..., 2])
    o['vel'] = s[..., 4:6] * 3
    o['hp'] = s[..., 6]
    o['alive'] = s[..., 7] > 0.5
    o['ammo'] = s[..., 9]
    o['reloading'] = s[..., 10] > 0.5
    o['canfire'] = s[..., 11] > 0.5
    o['abil_ready'] = s[..., 12] <= 1e-4
    o['shield'] = s[..., 13]
    o['shield_up'] = s[..., 14] > 0.5
    o['dashing'] = s[..., 15] > 0.5
    o['evis'] = e[..., 0] > 0.5
    o['ealive'] = e[..., 1] > 0.5
    o['erespawn'] = e[..., 2] * 12
    o['elast'] = e[..., 3:5] * sc
    o['eage'] = e[..., 5] * 5          # 未発見は 5
    o['eknown'] = e[..., 5] < 0.999
    o['epos'] = torch.where(o['evis'][..., None], e[..., 6:8] * sc, o['elast'])
    o['eface'] = torch.atan2(e[..., 9], e[..., 8])
    o['evel'] = e[..., 10:12] * 3
    o['ehp'] = e[..., 12]
    o['eshield'] = e[..., 13]
    o['eshield_up'] = e[..., 14] > 0.5
    o['ereload'] = e[..., 15] > 0.5
    g = obs['glob']
    o['my_gauge'], o['their_gauge'] = g[:, 0] * 100, g[:, 1] * 100
    o['i_own'], o['they_own'], o['contest'], o['empty'] = g[:, 2] > 0.5, g[:, 3] > 0.5, g[:, 4] > 0.5, g[:, 5] > 0.5
    o['time'] = g[:, 6] * 120
    o['packs'] = obs['packs'] > 0.5
    return o


def lead(me, tp, tv, bspeed, k=1.0):
    """先読みした狙いの点"""
    d = (tp - me).norm(dim=-1)
    t = d / bspeed
    p = tp + tv * (t * k)[..., None]
    d2 = (p - me).norm(dim=-1)
    t2 = d2 / bspeed
    return tp + tv * (t2 * k)[..., None]


def heading(v):
    return torch.atan2(v[..., 1], v[..., 0])


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def dodge_vec(pos, bullets, horizon=0.35, radius=0.6):
    """敵の弾が当たりそうなら避ける向き (n,3,2) と危険度 (n,3)"""
    bp = bullets[..., 0:2] * torch.tensor([MW, MH], device=pos.device)          # (n,K,2)
    bv = bullets[..., 2:4] * 24
    en = (bullets[..., 4] > 0.5) & (bullets[..., 5] > 0.5)
    rel = pos[:, :, None] - bp[:, None]                                        # (n,3,K,2)
    vv = (bv * bv).sum(-1).clamp(min=1e-6)[:, None]                            # (n,1,K)
    tstar = (rel * bv[:, None]).sum(-1) / vv
    close = rel - bv[:, None] * tstar[..., None]
    cd = close.norm(dim=-1)
    thr = en[:, None] & (tstar > 0) & (tstar < horizon) & (cd < radius)
    perp = torch.stack([-bv[..., 1], bv[..., 0]], -1)[:, None].expand_as(close)
    side = torch.where(((close * perp).sum(-1) >= 0)[..., None], perp, -perp)
    w = thr.float() * (1.0 / (tstar + 0.05))
    d = (unit(side) * w[..., None]).sum(2)
    return unit(d), w.sum(2)


# ---------- 自前の道探し（api.Nav は西・東の扉から部屋へ入れないため、余白を小さくして作り直す） ----------
class MyNav(api.Nav):
    PAD = 0.22

    def __init__(self, device='cuda'):
        self.dev = torch.device(device)
        path = os.path.join(HERE, 'nav_codeevo.pt')
        if os.path.exists(path):
            z = torch.load(path)
            D, occ = z['D'], z['occ']
        else:
            D, occ = self._build_gpu()
            torch.save({'D': D.cpu(), 'occ': occ.cpu()}, path)
        self.D = D.to(self.dev).half()
        self.occ = occ.to(self.dev)
        nb = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        self.nb = torch.tensor(nb, device=self.dev)

    def _build_gpu(self):
        NX, NY, C = self.NX, self.NY, self.CELL
        dv = self.dev
        xs = (torch.arange(NX, device=dv) + 0.5) * C
        ys = (torch.arange(NY, device=dv) + 0.5) * C
        X, Y = torch.meshgrid(xs, ys, indexing='ij')
        occ = torch.zeros(NX, NY, dtype=torch.bool, device=dv)
        cr = torch.tensor(api.CRATES, device=dv)
        rects = torch.cat([torch.tensor(api.WALLS, device=dv), torch.cat([cr - 0.32, cr + 0.32], 1)], 0)
        for r in rects:
            dx = torch.clamp(torch.maximum(r[0] - X, X - r[2]), min=0)
            dy = torch.clamp(torch.maximum(r[1] - Y, Y - r[3]), min=0)
            occ |= dx * dx + dy * dy < self.PAD * self.PAD
        N = NX * NY
        BIG = 60000.0
        D = torch.full((N, NX, NY), BIG, device=dv)
        idx = torch.arange(N, device=dv)
        D[idx, idx // NY, idx % NY] = 0
        free = ~occ
        D[:, occ] = BIG

        def shift(t, dx, dy, fill):
            out = torch.full_like(t, fill)
            xs_d = slice(max(dx, 0), NX + min(dx, 0))
            xs_s = slice(max(-dx, 0), NX + min(-dx, 0))
            ys_d = slice(max(dy, 0), NY + min(dy, 0))
            ys_s = slice(max(-dy, 0), NY + min(-dy, 0))
            out[..., xs_d, ys_d] = t[..., xs_s, ys_s]
            return out
        moves = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if not (dx or dy):
                    continue
                ok = free.clone()
                # 先 u は自由、元 u-off も自由、斜めは角も自由
                ok &= shift(free, dx, dy, False)
                if dx and dy:
                    ok &= shift(free, dx, 0, False) & shift(free, 0, dy, False)
                moves.append((dx, dy, (1.414 if dx and dy else 1.0) * C, ok))
        for it in range(400):
            old = D
            for dx, dy, w, ok in moves:
                cand = shift(D, dx, dy, BIG) + w
                D = torch.where(ok[None], torch.minimum(D, cand), D)
            if it % 10 == 9 and torch.equal(old, D):
                break
        D = D.clamp(max=BIG).reshape(N, N)
        return D.half(), occ.cpu()


def get_mynav(dev):
    k = 'my' + str(dev)
    if k not in _NAV:
        _NAV[k] = MyNav(dev)
    return _NAV[k]
