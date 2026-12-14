"""真似してから強化（imitation）の共通部品。

手本（teacher.py）も学生（ニューラルネット, net.py）も、同じ「選択肢」の形で操作を出す:
  move  (n,3) long  0..NMOVE-1   止まる・8 方向・道探しの行き先・狙う敵への寄り/横歩き/離れる/弾避け
  aim   (n,3) long  0..4         0=進む向き, 1..3=敵 j（見えていれば先読み、見えなければ最後に見た所）, 4=部屋の中心
  fire, ability, shield, reload  (n,3) bool
decode() がこれを api の操作の辞書に直す。観測（obs）しか使わない。
"""
import math

import torch

import api
import game as G
import venv as V

MW, MH = api.MW, api.MH
DT = G.DT
ROLES = ['S', 'B', 'G']
SPD = [G.ROLE[r]['bullet_speed'] for r in ROLES]
RNG = [G.ROLE[r]['bullet_range'] for r in ROLES]
TURN = [G.ROLE[r]['turn'] for r in ROLES]

# 青から見た行き先（道探しで向かう）
GOALS = [
    (8.0, 5.0),    # 0 部屋の中心
    (5.35, 5.0),   # 1 西の扉の外
    (7.6, 7.5),    # 2 北の扉の外
    (7.6, 2.5),    # 3 南の扉の外
    (3.55, 5.55),  # 4 広場の箱の陰
    (5.4, 8.45),   # 5 北の通路の陣地
    (8.0, 9.25),   # 6 北の回復
    (8.0, 0.65),   # 7 南の回復
    (1.2, 5.0),    # 8 自陣
    (4.6, 1.75),   # 9 南の細道の中ほど
    (6.5, 5.9),    # 10 部屋の中 西の柱の北
    (6.6, 6.45),   # 11 部屋の中 北西の角
    (6.6, 3.55),   # 12 部屋の中 南西の角
]
NG = len(GOALS)
M_STOP, M_RAW, M_GOAL = 0, 1, 9
M_CHASE = M_GOAL + NG          # 22 狙う敵へ道探し
M_STRL, M_STRR, M_AWAY, M_DODGE = M_CHASE + 1, M_CHASE + 2, M_CHASE + 3, M_CHASE + 4
NMOVE = M_DODGE + 1            # 27
NAIM = 5


class Ctx:
    """観測から作る共通の量（手本・学生・decode で共有）"""

    def __init__(self, obs, nav):
        s, e = obs['self'], obs['enemy']
        dv = s.device
        self.dev = dv
        self.n = s.shape[0]
        sc = torch.tensor([MW, MH], device=dv)
        self.sc = sc
        self.pos = s[..., :2] * sc
        self.face = torch.atan2(s[..., 3], s[..., 2])
        self.vel = s[..., 4:6] * 3
        self.hp = s[..., 6]
        self.alive = s[..., 7] > 0.5
        self.ammo = s[..., 9]
        self.reloading = s[..., 10] > 0.5
        self.can_fire = s[..., 11] > 0.5
        self.abil = s[..., 12] * 13           # 特技まで（秒）
        self.shield = s[..., 13]
        self.shield_up = s[..., 14] > 0.5
        self.evis = e[..., 0] > 0.5
        self.ealive = e[..., 1] > 0.5
        self.eresp = e[..., 2] * 12
        self.elast = e[..., 3:5] * sc
        self.eage = e[..., 5] * 5
        self.eknown = (e[..., 5] < 0.999) & self.ealive
        self.evpos = e[..., 6:8] * sc
        self.eface = torch.atan2(e[..., 9], e[..., 8])
        self.evel = e[..., 10:12] * 3
        self.ehp = e[..., 12]
        self.eshield = e[..., 13]
        self.eshield_up = e[..., 14] > 0.5
        self.ereload = e[..., 15] > 0.5
        self.epos = torch.where(self.evis[..., None], self.evpos, self.elast)     # 推定位置
        g = obs['glob']
        self.glob = g
        self.t = g[:, 6] * 120
        self.nav = nav
        # 相対
        d = self.epos[:, None] - self.pos[:, :, None]                            # (n,i,j,2)
        self.dvec = d
        self.dist = d.norm(dim=-1)
        # 見通し（壁・残っている箱・相手の防壁）。自分 i → 敵 j（見えている位置）
        rects = self._rects(obs)
        t = V.seg_aabb(self.pos[:, :, None, None], self.evpos[:, None, :, None], rects[:, None, None], pad=0.05)
        self.los = ~(t < 0.999).any(-1) & self.evis[:, None, :] & self.alive[:, :, None]
        # 先読みの狙い
        spd = torch.tensor(SPD, device=dv)[None, :, None]
        tof = self.dist / spd
        lead = self.evpos[:, None] + self.evel[:, None] * tof[..., None] * 0.9
        dd = (lead - self.pos[:, :, None]).norm(dim=-1)
        lead = self.evpos[:, None] + self.evel[:, None] * (dd / spd)[..., None] * 0.9
        lv = lead - self.pos[:, :, None]
        self.lead_ang = torch.atan2(lv[..., 1], lv[..., 0])                      # (n,i,j)
        self.est_ang = torch.atan2(d[..., 1], d[..., 0])
        self.obs = obs

    def _rects(self, obs):
        n, dv = self.n, self.dev
        walls = torch.tensor(api.WALLS, device=dv).expand(n, -1, 4)
        cc = torch.tensor(api.CRATES, device=dv)
        cr = torch.cat([cc - 0.32, cc + 0.32], 1).expand(n, -1, 4)
        far = torch.tensor([-100.0, -100.0, -99.9, -99.9], device=dv)
        cr = torch.where((obs['crates'] > 0)[..., None], cr, far)
        b = obs['barriers'][:, 1]           # 相手の防壁
        on = b[:, 4] > 0
        cx, cy = b[:, 1] * MW, b[:, 2] * MH
        horiz = b[:, 3] > 0.5
        hw = torch.where(horiz, 0.12, 0.7)
        hh = torch.where(horiz, 0.7, 0.12)
        br = torch.stack([cx - hw, cy - hh, cx + hw, cy + hh], -1)
        br = torch.where(on[:, None], br, far)[:, None]
        return torch.cat([walls, cr, br], 1)

    def target_of(self, aim):
        """aim の選択肢から、寄る・離れる対象の敵を決める（敵を狙っていなければ一番近い分かっている敵）"""
        dd = torch.where(self.eknown[:, None], self.dist, torch.full_like(self.dist, 99.0))
        near = dd.argmin(-1)
        j = torch.where((aim >= 1) & (aim <= 3), aim - 1, near)
        return j

    def bullet_threat(self):
        """一番危ない敵の弾の向き (n,3,2) とあるか (n,3)"""
        b = self.obs['bullets']
        bp = b[..., :2] * self.sc
        bv = b[..., 2:4] * 24
        ok = (b[..., 4] > 0.5) & (b[..., 5] > 0.5)
        rel = self.pos[:, :, None] - bp[:, None]                # (n,3,K,2)
        v2 = (bv * bv).sum(-1).clamp(min=1e-6)[:, None]
        tt = (rel * bv[:, None]).sum(-1) / v2                   # 最接近までの秒
        miss = (rel - bv[:, None] * tt[..., None]).norm(dim=-1)
        thr = ok[:, None] & (tt > 0) & (tt < 0.4) & (miss < 0.5)
        score = torch.where(thr, tt, torch.full_like(tt, 9.0))
        k = score.argmin(-1)
        has = thr.any(-1)
        v = bv.gather(1, k[..., None].expand(-1, -1, 2))
        off = (rel - bv[:, None] * tt[..., None]).gather(2, k[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        perp = torch.stack([-v[..., 1], v[..., 0]], -1)
        perp = perp / perp.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        sgn = torch.sign((perp * off).sum(-1))
        sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
        return perp * sgn[..., None], has


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def decode(ctx, o):
    """選択肢 → api の操作の辞書"""
    n, dv = ctx.n, ctx.dev
    mv_i, aim_i = o['move'], o['aim']
    pos = ctx.pos
    goals = torch.tensor(GOALS, device=dv)
    j = ctx.target_of(aim_i)
    tpos = ctx.epos.gather(1, j[..., None].expand(-1, -1, 2))                   # (n,3,2)
    is_goal = (mv_i >= M_GOAL) & (mv_i < M_GOAL + NG)
    gi = (mv_i - M_GOAL).clamp(0, NG - 1)
    goal = torch.where(is_goal[..., None], goals[gi], tpos)
    nav_d = ctx.nav.direction(pos, goal)
    near = (goal - pos).norm(dim=-1) < 0.25
    nav_d = torch.where(near[..., None], torch.zeros_like(nav_d), nav_d)
    k = (mv_i - M_RAW).clamp(0, 7).float() * (math.pi / 4)
    raw = torch.stack([k.cos(), k.sin()], -1)
    away = _unit(pos - tpos)
    perp = torch.stack([-away[..., 1], away[..., 0]], -1)
    dodge, has_d = ctx.bullet_threat()
    mv = torch.zeros(n, 3, 2, device=dv)
    mv = torch.where(((mv_i >= M_RAW) & (mv_i < M_GOAL))[..., None], raw, mv)
    mv = torch.where((is_goal | (mv_i == M_CHASE))[..., None], nav_d, mv)
    mv = torch.where((mv_i == M_STRL)[..., None], perp, mv)
    mv = torch.where((mv_i == M_STRR)[..., None], -perp, mv)
    mv = torch.where((mv_i == M_AWAY)[..., None], away, mv)
    mv = torch.where(((mv_i == M_DODGE) & has_d)[..., None], dodge, mv)
    # 狙い
    ja = (aim_i - 1).clamp(0, 2)
    vis_j = ctx.evis.gather(1, ja)
    known_j = ctx.eknown.gather(1, ja)
    lead = ctx.lead_ang.gather(2, ja[..., None])[..., 0]
    est = ctx.est_ang.gather(2, ja[..., None])[..., 0]
    zone = torch.tensor(GOALS[0], device=dv)
    zv = zone - pos
    zang = torch.atan2(zv[..., 1], zv[..., 0])
    mvang = torch.atan2(mv[..., 1], mv[..., 0])
    moving = mv.norm(dim=-1) > 0.1
    aim = torch.where(moving, mvang, ctx.face)
    is_e = (aim_i >= 1) & (aim_i <= 3)
    aim = torch.where(is_e & vis_j, lead, aim)
    aim = torch.where(is_e & ~vis_j & known_j, est, aim)
    aim = torch.where(is_e & ~vis_j & ~known_j, zang, aim)
    aim = torch.where(aim_i == 4, zang, aim)
    out = {'move': mv, 'aim': aim, 'fire': o['fire'].bool(), 'ability': o['ability'].bool(),
           'shield': o['shield'].bool(), 'reload': o['reload'].bool()}
    out['dash_dir'] = torch.where((mv.norm(dim=-1) > 0.1)[..., None], _unit(mv),
                                  torch.stack([ctx.face.cos(), ctx.face.sin()], -1))
    return out


# ---------- 学生ネットの入力 ----------
NB = 8           # 自分の近くの敵の弾の数


def features(c):
    """(n,3,F) 自分の 3 人それぞれから見た特徴"""
    o = c.obs
    n, dv = c.n, c.dev
    s = o['self']
    role = torch.eye(3, device=dv).expand(n, 3, 3)
    team = torch.cat([o['glob'], o['packs'], o['crates'], o['barriers'].reshape(n, -1)], -1)       # (n,34)
    team = team[:, None].expand(n, 3, -1)
    # 味方（自分以外の 2 人）
    oth = torch.tensor([[1, 2], [0, 2], [0, 1]], device=dv)
    sm = s[:, oth]                                                       # (n,3,2,17)
    rel = (c.pos[:, oth] - c.pos[:, :, None]) / 10                      # (n,3,2,2)
    mates = torch.cat([sm, rel, rel.norm(dim=-1, keepdim=True)], -1).reshape(n, 3, -1)   # 2*20
    # 敵
    e = o['enemy'][:, None].expand(n, 3, 3, 16)
    dvec = c.dvec / 10
    la = V.angwrap(c.lead_ang - c.face[..., None])
    ea = V.angwrap(c.est_ang - c.face[..., None])
    to_me = torch.atan2(-c.dvec[..., 1], -c.dvec[..., 0])
    gf = (c.eshield_up[:, None, :] & (V.angwrap(to_me - c.eface[:, None, :]).abs() < 1.1)).float()
    kn = c.eknown[:, None].expand(n, 3, 3).float()
    ef = torch.cat([e, dvec * kn[..., None], (c.dist / 10 * kn)[..., None], c.los.float()[..., None],
                    la.cos()[..., None], la.sin()[..., None], ea.cos()[..., None], ea.sin()[..., None],
                    kn[..., None], gf[..., None]], -1).reshape(n, 3, -1)   # 3*(16+10)
    # 敵の弾（自分から近い順）
    b = o['bullets']
    bp = b[..., :2] * c.sc
    bv = b[..., 2:4] * 24
    ok = (b[..., 4] > 0.5) & (b[..., 5] > 0.5)
    relb = bp[:, None] - c.pos[:, :, None]                               # (n,3,K,2)
    db = torch.where(ok[:, None], relb.norm(dim=-1), torch.full(relb.shape[:-1], 99.0, device=dv))
    dk, ik = db.topk(NB, dim=-1, largest=False)
    okb = (dk < 98).float()
    rb = relb.gather(2, ik[..., None].expand(-1, -1, -1, 2)) / 6
    vb = bv[:, None].expand(n, 3, -1, 2).gather(2, ik[..., None].expand(-1, -1, -1, 2)) / 24
    bf = torch.cat([rb * okb[..., None], vb * okb[..., None], okb[..., None]], -1).reshape(n, 3, -1)   # 8*5
    dd, dh = c.bullet_threat()
    # 道のり
    goals = torch.tensor(GOALS, device=dv)
    gd = c.nav.dist(c.pos[:, :, None].expand(n, 3, NG, 2), goals[None, None].expand(n, 3, NG, 2)) / 20
    nd = c.nav.direction(c.pos, goals[0].expand(n, 3, 2))
    f = torch.cat([s, role, team, mates, ef, bf, dd * dh[..., None].float(), dh[..., None].float(), gd.clamp(max=3),
                   nd, c.face.cos()[..., None], c.face.sin()[..., None]], -1)
    return f


NFEAT = 17 + 3 + 34 + 40 + 78 + 40 + 3 + NG + 2 + 2
