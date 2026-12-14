"""集団学習（pbt）の選手が使う「見え方 → 特徴」と「選んだ手 → 操作」の変換。
学習（train_pbt.py）と大会（policy.py）で同じものを使う。obs だけから計算する（環境の中身は読まない）。

操作は 1 人ずつ次の 7 つを選ぶ（離散）:
  move   13: 止まる / 8 方向 / 道探しで[部屋の中心, 狙う敵, 自陣, 近い回復] へ
  target  4: 一番近い見えている敵 / 射手 / 突撃 / 盾
  aimmode 3: 狙う敵を先読みして向く / 進む向き / 部屋の中心
  fire, ability, shield, reload: 各 2
"""
import math

import torch

import api
import venv as V

MW, MH = api.MW, api.MH
HEADS = [13, 4, 3, 2, 2, 2, 2]
NLOGIT = sum(HEADS)
BSPD = [api.ROLE[r]['bullet_speed'] for r in api.ROLES]
BRNG = [api.ROLE[r]['bullet_range'] for r in api.ROLES]
F_AGENT = 20 + 2 * 20 + 3 * 25 + 34 + 5   # 1 人ぶんの平らな特徴
F_BUL = 8
NB = 24
F_TOTAL = F_AGENT + NB * F_BUL


class FastNav:
    """api.Nav と同じ道探しを、塞がった格子の寄せ先を前計算して 1 回の gather で行う（同期なし）"""

    def __init__(self, nav):
        self.D, self.NX, self.NY, self.C = nav.D, nav.NX, nav.NY, nav.CELL
        dv = self.dev = nav.dev
        gx, gy = torch.meshgrid(torch.arange(self.NX, device=dv), torch.arange(self.NY, device=dv), indexing='ij')
        fx, fy = nav.free_cell(gx.reshape(-1), gy.reshape(-1))
        self.free = (fx * self.NY + fy)                                  # (cells,) 寄せ先
        self.fx, self.fy = fx, fy
        nb = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        self.nb = torch.tensor(nb, device=dv)

    def idx(self, p):
        cx = (p[..., 0] / self.C).long().clamp(0, self.NX - 1)
        cy = (p[..., 1] / self.C).long().clamp(0, self.NY - 1)
        return self.free[cx * self.NY + cy]

    def dist(self, p, q):
        return self.D[self.idx(p), self.idx(q)].float()

    def direction(self, p, q):
        a, b = self.idx(p), self.idx(q)
        ax, ay = a // self.NY, a % self.NY
        ux = (ax[..., None] + self.nb[:, 0]).clamp(0, self.NX - 1)
        uy = (ay[..., None] + self.nb[:, 1]).clamp(0, self.NY - 1)
        dd = self.D[ux * self.NY + uy, b[..., None].expand_as(ux)].float()     # (...,8)
        here = self.D[a, b].float()
        best, k = dd.min(-1)
        better = best < here - 1e-3
        bx = torch.where(better, ux.gather(-1, k[..., None]).squeeze(-1), ax)
        by = torch.where(better, uy.gather(-1, k[..., None]).squeeze(-1), ay)
        tgt = torch.stack([(bx.float() + 0.5) * self.C, (by.float() + 0.5) * self.C], -1)
        tgt = torch.where((a == b)[..., None], q, tgt)
        d = tgt - p
        return d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)


class Feat:
    def __init__(self, device, nav=None):
        dv = self.dev = torch.device(device)
        self.nav = FastNav(nav or api.Nav(device))
        self.walls = torch.tensor(api.WALLS, device=dv)
        cr = torch.tensor(api.CRATES, device=dv)
        self.crate_r = torch.cat([cr - 0.32, cr + 0.32], 1)
        self.packs = torch.tensor(api.PACKS, device=dv)
        self.zone = torch.tensor(api.ZONE, device=dv)
        self.home = torch.tensor([1.6, 5.0], device=dv)
        self.espawn = torch.tensor([15.0, 5.0], device=dv)
        self.scale = torch.tensor([MW, MH], device=dv)
        self.bspd = torch.tensor(BSPD, device=dv)
        self.brng = torch.tensor(BRNG, device=dv)
        self.eye = torch.eye(3, device=dv)
        ang = torch.arange(8, device=dv) * (math.pi / 4)
        self.dirs = torch.stack([ang.cos(), ang.sin()], -1)
        self.others = [[1, 2], [0, 2], [0, 1]]
        self.far = torch.tensor([-100.0, -100.0, -99.9, -99.9], device=dv)

    # ---------------- 共通の下ごしらえ ----------------
    def prep(self, obs):
        s, e = obs['self'], obs['enemy']
        n = s.shape[0]
        c = {}
        c['pos'] = s[..., :2] * self.scale                                  # (n,3,2)
        c['face'] = torch.atan2(s[..., 3], s[..., 2])
        vis = e[..., 0] > 0.5
        known = (e[..., 3] + e[..., 4]) > 0
        cur = e[..., 6:8] * self.scale
        last = e[..., 3:5] * self.scale
        ep = torch.where(vis[..., None], cur, torch.where(known[..., None], last, self.espawn.expand(n, 3, 2)))
        c['vis'], c['known'], c['epos'] = vis, known, ep
        c['evel'] = torch.where(vis[..., None], e[..., 10:12] * 3, torch.zeros_like(cur))
        c['ealive'] = e[..., 1] > 0.5
        # 見通しを遮るもの（壁・残っている箱・防壁）
        crates = torch.where((obs['crates'] > 0)[..., None], self.crate_r.expand(n, -1, 4), self.far.expand(n, self.crate_r.shape[0], 4))
        b = obs['barriers']
        on = b[..., 4] > 0
        cx, cy = b[..., 1] * MW, b[..., 2] * MH
        tall = b[..., 3] > 0.5
        hw = torch.where(tall, 0.12, 0.7)
        hh = torch.where(tall, 0.7, 0.12)
        br = torch.stack([cx - hw, cy - hh, cx + hw, cy + hh], -1)
        br = torch.where(on[..., None], br, self.far.expand(n, 2, 4))
        c['rects'] = torch.cat([self.walls.expand(n, -1, 4), crates, br], 1)
        return c

    def los(self, p0, p1, rects):
        """p0 (n,A,2) → p1 (n,B,2) の見通し (n,A,B)"""
        t = V.seg_aabb(p0[:, :, None, None], p1[:, None, :, None], rects[:, None, None])
        return ~(t < 0.999).any(-1)

    # ---------------- 特徴 ----------------
    def features(self, obs, c):
        """返り値 (n,3,F_TOTAL)"""
        s, e = obs['self'], obs['enemy']
        n = s.shape[0]
        pos, face = c['pos'], c['face']
        role = self.eye.expand(n, 3, 3)
        own = torch.cat([s, role], -1)                                        # 20
        # 味方
        al = []
        for i in range(3):
            o = self.others[i]
            rel = (pos[:, o] - pos[:, i:i + 1])
            al.append(torch.cat([s[:, o], rel / 10, rel.norm(dim=-1, keepdim=True) / 10], -1).reshape(n, -1))
        ally = torch.stack(al, 1)                                             # (n,3,40)
        # 敵
        ep = c['epos']
        rel = ep[:, None] - pos[:, :, None]                                   # (n,3,3,2)
        dist = rel.norm(dim=-1)
        los = self.los(pos, ep, c['rects']).float()
        th = torch.atan2(rel[..., 1], rel[..., 0])
        da = V.angwrap(th - face[..., None])
        inrng = (dist < self.brng[None, :, None]).float()
        ef = torch.cat([e[:, None].expand(n, 3, 3, 16), rel / 10, dist[..., None] / 10, c['known'][:, None, :, None].expand(n, 3, 3, 1).float(),
                        los[..., None], da.cos()[..., None], da.sin()[..., None], inrng[..., None],
                        (c['vis'][:, None] & (los > 0.5))[..., None].float()], -1)   # 16+9 = 25
        enemy = ef.reshape(n, 3, 75)
        g = torch.cat([obs['crates'], obs['barriers'].reshape(n, 12), obs['packs'], obs['glob']], -1)   # 34
        glob = g[:, None].expand(n, 3, 34)
        dz = self.nav.dist(pos, self.zone.expand(n, 3, 2)) / 20
        dzv = self.nav.direction(pos, self.zone.expand(n, 3, 2))
        inz = ((pos - self.zone).norm(dim=-1) < 1.0).float()
        nv = torch.cat([dz[..., None], dzv, inz[..., None], (dz < 0.1).float()[..., None]], -1)   # 5
        flat = torch.cat([own, ally, enemy, glob, nv], -1)
        # 弾（1 人ずつ相対）
        bu = obs['bullets']                                                   # (n,24,6)
        bp = bu[..., :2] * self.scale
        bv = bu[..., 2:4] * 24
        ex = bu[..., 5:6]
        p = bp[:, None] - pos[:, :, None]                                     # (n,3,24,2)
        v = bv[:, None].expand(n, 3, NB, 2)
        vv = (v * v).sum(-1).clamp(min=1e-6)
        tca = (-(p * v).sum(-1) / vv).clamp(0, 1)
        dca = (p + v * tca[..., None]).norm(dim=-1)
        bf = torch.cat([p / 6, v / 24, bu[:, None, :, 4:6].expand(n, 3, NB, 2), (dca / 2).clamp(max=3)[..., None], tca[..., None]], -1)
        bf = bf * ex[:, None]
        return torch.cat([flat, bf.reshape(n, 3, NB * F_BUL)], -1)

    # ---------------- 操作 ----------------
    def decode(self, obs, c, a):
        """a: (n,3,7) long → 操作の辞書"""
        s = obs['self']
        n = s.shape[0]
        pos, face, ep = c['pos'], c['face'], c['epos']
        mv_c, tg_c, am_c = a[..., 0], a[..., 1], a[..., 2]
        # 狙う敵
        d = (ep[:, None] - pos[:, :, None]).norm(dim=-1)                       # (n,3,3)
        good = c['vis'][:, None] & c['ealive'][:, None]
        dd = torch.where(good, d, d + 50 + torch.where(c['ealive'][:, None], 0.0, 100.0))
        auto = dd.argmin(-1)
        tk = torch.where(tg_c == 0, auto, tg_c - 1)                           # (n,3)
        tp = ep.gather(1, tk[..., None].expand(n, 3, 2))
        tv = c['evel'].gather(1, tk[..., None].expand(n, 3, 2))
        tdist = (tp - pos).norm(dim=-1)
        lead = tp + tv * (tdist / self.bspd)[..., None] * 0.85
        # 移動
        nearest_pack = torch.where(obs['packs'][:, None, 0:1] > 0.5, 0.0, 50.0) + (pos - self.packs[0]).norm(dim=-1, keepdim=True)
        np1 = torch.where(obs['packs'][:, None, 1:2] > 0.5, 0.0, 50.0) + (pos - self.packs[1]).norm(dim=-1, keepdim=True)
        pk = torch.where(nearest_pack <= np1, self.packs[0], self.packs[1])
        goal = torch.where((mv_c == 9)[..., None], self.zone.expand(n, 3, 2),
               torch.where((mv_c == 10)[..., None], tp,
               torch.where((mv_c == 11)[..., None], self.home.expand(n, 3, 2), pk)))
        navd = self.nav.direction(pos, goal)
        close = (goal - pos).norm(dim=-1, keepdim=True) < 0.25
        navd = torch.where(close, torch.zeros_like(navd), navd)
        dir8 = self.dirs[(mv_c - 1).clamp(0, 7)]
        mv = torch.where((mv_c == 0)[..., None], torch.zeros_like(navd), torch.where((mv_c <= 8)[..., None], dir8, navd))
        # 向き
        mvn = mv.norm(dim=-1)
        mv_ang = torch.where(mvn > 0.1, torch.atan2(mv[..., 1], mv[..., 0]), face)
        aim_t = torch.atan2(lead[..., 1] - pos[..., 1], lead[..., 0] - pos[..., 0])
        zr = self.zone - pos
        aim_z = torch.atan2(zr[..., 1], zr[..., 0])
        aim = torch.where(am_c == 0, aim_t, torch.where(am_c == 1, mv_ang, aim_z))
        return {'move': mv, 'aim': aim, 'fire': a[..., 3] == 1, 'ability': a[..., 4] == 1,
                'shield': (a[..., 5] == 1) & (self.eye[2].bool()[None]), 'reload': a[..., 6] == 1}


def head_mask(device):
    """役ごとに意味のない選択肢（盾以外の shield）を学習から外す (3,7)"""
    m = torch.ones(3, 7, device=device)
    m[0, 5] = 0
    m[1, 5] = 0
    return m


def teacher(feat, obs, c, eps=0.0, style=None):
    """学習の出発点にする手書きの手（基準ボットに近い動き）を、この操作の形 (n,3,7) で返す。
    style (n,) 0=全員部屋へ 1=射手は手前で待つ 2=突撃は南から回り込む"""
    s = obs['self']
    n = s.shape[0]
    dv = s.device
    pos, face, ep = c['pos'], c['face'], c['epos']
    d = (ep[:, None] - pos[:, :, None]).norm(dim=-1)
    good = c['vis'][:, None] & c['ealive'][:, None]
    los = feat.los(pos, ep, c['rects'])
    dd = torch.where(good & los, d, torch.full_like(d, 99.0))
    dmin, k = dd.min(-1)
    has = dmin < 98
    a = torch.zeros(n, 3, 7, dtype=torch.long, device=dv)
    a[..., 0] = 9
    inz = (pos - feat.zone).norm(dim=-1) < 0.6
    a[..., 0] = torch.where(inz, torch.zeros_like(a[..., 0]), a[..., 0])
    a[..., 1] = 0
    a[..., 2] = torch.where(has, 0, 1)
    # 狙いの誤差
    tp = ep.gather(1, k[..., None].expand(n, 3, 2))
    th = torch.atan2(tp[..., 1] - pos[..., 1], tp[..., 0] - pos[..., 0])
    err = V.angwrap(th - face).abs()
    fire = has & (err < 0.2) & (dmin < feat.brng * 0.95)
    guard_close = has[:, 2] & (dmin[:, 2] < 3.0)
    shield = torch.zeros(n, 3, dtype=torch.bool, device=dv)
    shield[:, 2] = has[:, 2] & ~guard_close
    fire[:, 2] = fire[:, 2] & ~shield[:, 2]
    a[..., 3] = fire.long()
    a[..., 5] = shield.long()
    a[..., 6] = ((~has) & (s[..., 9] < 0.99)).long()
    # 突撃は近くの敵に突進
    a[:, 1, 4] = (has[:, 1] & (dmin[:, 1] < 4.5) & (dmin[:, 1] > 2.0)).long()
    if eps > 0:
        r = torch.rand(n, 3, 7, device=dv) < eps
        hi = torch.tensor(HEADS, device=dv)
        rnd = (torch.rand(n, 3, 7, device=dv) * hi).long()
        a = torch.where(r, rnd, a)
    return a
