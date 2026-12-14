"""観測（api.observe の結果）→ ネットワークの入力。学習と大会で同じものを使う。

すべて「自分のチーム目線」（自分が青・左側）。座標は m 単位に戻してから相対位置などを作る。
地図（壁・箱の位置・回復の位置）は公開情報なので使ってよい。見えていない敵の位置は使わない。
"""
import math

import torch

import api
import venv as V

MW, MH = api.MW, api.MH
NRAY = 16
RAY_LEN = 8.0
NBUL = 8
N_MOVE = 17          # 0=止まる, 1..16 = 16 方向
N_AIM = 20           # 0..2 = 敵 k を狙う（見えていれば先読み、見えなければ最後に見た所）, 3..18 = 16 方向, 19 = 進む向き
ROLE_SPD = [api.ROLE[r]['bullet_speed'] for r in api.ROLES]
ROLE_RNG = [api.ROLE[r]['bullet_range'] for r in api.ROLES]

F_SELF = 17 + 3 + 10 + 6 + 4 + NRAY + 2 + 3
F_MATE = 17 + 3 + 4
F_ENEMY = 16 + 3 + 3 + 2 + 1 + 2 + 3
F_BUL = 9
F_CRATE = 6
F_BAR = 9


class Geo:
    """地図の定数（デバイスごとに 1 つ）"""

    def __init__(self, dev):
        self.dev = dev
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)
        self.walls = t(api.WALLS)                                   # (Rw,4)
        self.crates = t(api.CRATES)                                 # (C,2)
        self.crate_r = torch.cat([self.crates - 0.32, self.crates + 0.32], 1)
        self.packs = t(api.PACKS)
        self.zone = t(api.ZONE)
        self.scale = t([MW, MH])
        ang = torch.arange(NRAY, device=dev, dtype=torch.float32) * (2 * math.pi / NRAY)
        self.ray_dir = torch.stack([ang.cos(), ang.sin()], -1)       # (16,2)
        ma = torch.arange(16, device=dev, dtype=torch.float32) * (2 * math.pi / 16)
        self.dir16 = torch.stack([ma.cos(), ma.sin()], -1)
        self.ang16 = V.angwrap(ma)
        self.role_eye = torch.eye(3, device=dev)
        self.spd = t(ROLE_SPD)
        self.rng = t(ROLE_RNG)
        self.far = t([-100.0, -100.0, -99.9, -99.9])
        self.nav = api.Nav(dev)
        # 部屋の中央への道の向きと道のり（格子ごとに前計算して表引き）
        nv = self.nav
        cx, cy = torch.meshgrid(torch.arange(nv.NX, device=dev), torch.arange(nv.NY, device=dev), indexing='ij')
        ctr = torch.stack([(cx.float() + 0.5) * nv.CELL, (cy.float() + 0.5) * nv.CELL], -1).reshape(-1, 2)
        zt = self.zone.expand(ctr.shape[0], 2)
        self.zdir = nv.direction(ctr, zt)                               # (cells,2)
        self.zdist = nv.dist(ctr, zt)


def _rects(o, g):
    """その時点の遮蔽物 (n,R,4)：壁・残っている箱・防壁"""
    n = o['crates'].shape[0]
    cr = torch.where((o['crates'] > 0)[..., None], g.crate_r.expand(n, -1, 4), g.far.expand(n, g.crate_r.shape[0], 4))
    b = o['barriers']
    on = b[..., 4] > 0
    c = b[..., 1:3] * g.scale
    hz = b[..., 3] > 0.5
    hw = torch.where(hz, 0.12, 0.7)
    hh = torch.where(hz, 0.7, 0.12)
    br = torch.stack([c[..., 0] - hw, c[..., 1] - hh, c[..., 0] + hw, c[..., 1] + hh], -1)
    br = torch.where(on[..., None], br, g.far.expand(n, 2, 4))
    return torch.cat([g.walls.expand(n, -1, 4), cr, br], 1)


def _los(p0, p1, rects):
    """p0 (n,A,2) → p1 (n,A,B,2) が通るか (n,A,B)"""
    t = V.seg_aabb(p0[:, :, None, None], p1[:, :, :, None], rects[:, None, None])
    return ~(t < 0.999).any(-1)


@torch.no_grad()
def build(o, g, priv_enemy=None):
    """o: observe() の辞書。priv_enemy: 学習時の評価役用に、全部見えている版の enemy (n,3,16) を渡す。
    返り値: 入力の辞書（各 (n,3,...)）と、操作の組み立てに要る補助（aim 角など）。"""
    s = o['self']
    e = o['enemy'] if priv_enemy is None else priv_enemy
    n = s.shape[0]
    sc = g.scale
    pos = s[..., :2] * sc                                         # (n,3,2)
    face = torch.atan2(s[..., 3], s[..., 2])
    role = g.role_eye.expand(n, 3, 3)
    glob = o['glob']
    rects = _rects(o, g)

    # 光線（壁・箱・防壁までの距離）
    p1 = pos[:, :, None] + RAY_LEN * g.ray_dir                    # (n,3,16,2)
    tr = V.seg_aabb(pos[:, :, None, None], p1[:, :, :, None], rects[:, None, None]).amin(-1)
    rays = tr.clamp(max=1.0)

    # 道探し（部屋の中央へ）
    zone = g.zone.expand(n, 3, 2)
    cx, cy = g.nav.cell(pos)
    ci = cx * g.nav.NY + cy
    ndir = g.zdir[ci]
    ndist = g.zdist[ci]
    zrel = zone - pos
    inz = (zrel.norm(dim=-1) < 1.0).float()
    prel = (g.packs[None, None] - pos[:, :, None]) / 8           # (n,3,2,2)
    f_self = torch.cat([s, role, glob[:, None].expand(n, 3, -1), o['packs'][:, None].expand(n, 3, 2),
                        prel.flatten(2), ndir, (ndist / 10).clamp(max=3)[..., None], inz[..., None],
                        rays, zrel / 8, s[..., 7:8] * s[..., 11:12], s[..., 9:10] * s[..., 7:8],
                        (s[..., 12:13] <= 0).float()], -1)

    # 味方
    idx = torch.tensor([[1, 2], [0, 2], [0, 1]], device=g.dev)
    ms = s[:, idx]                                                 # (n,3,2,17)
    mpos = pos[:, idx]
    mrel = mpos - pos[:, :, None]
    mlos = _los(pos, mpos, rects).float()
    f_mate = torch.cat([ms, g.role_eye[idx].expand(n, 3, 2, 3), mrel / 8, mrel.norm(dim=-1, keepdim=True) / 8,
                        mlos[..., None]], -1)

    f_enemy, aim_e, known, alive = _enemy(e, pos, face, rects, g)
    if priv_enemy is not None:
        f_enemy_v = _enemy(priv_enemy, pos, face, rects, g)[0]
    else:
        f_enemy_v = None
    return _rest(o, g, s, pos, face, rects, rays, f_self, f_mate, f_enemy, f_enemy_v, aim_e, known, alive)


def _enemy(e, pos, face, rects, g):
    n = e.shape[0]
    sc = g.scale
    vis = e[..., 0] > 0.5                                          # (n,3)
    alive = e[..., 1] > 0.5
    epos = e[..., 6:8] * sc
    evel = e[..., 10:12] * 3
    lpos = e[..., 3:5] * sc
    known = vis | (lpos.abs().sum(-1) > 0)
    tpos = torch.where(vis[..., None], epos, lpos)                 # (n,3,2) 狙う元
    erel = tpos[:, None] - pos[:, :, None]                         # (n,3 自分,3 敵,2)
    dist = erel.norm(dim=-1)
    spd = g.spd.view(1, 3, 1)
    lead = tpos[:, None] + evel[:, None] * (dist / spd)[..., None] * 0.9 * vis[:, None, :, None]
    lrel = lead - pos[:, :, None]
    aim_e = torch.atan2(lrel[..., 1], lrel[..., 0])                # (n,3,3)
    da = V.angwrap(aim_e - face[..., None])
    elos = _los(pos, tpos[:, None].expand(n, 3, 3, 2), rects) & vis[:, None]
    inrng = (dist < g.rng.view(1, 3, 1)).float()
    lr = (lpos[:, None] - pos[:, :, None]) / 8
    f_enemy = torch.cat([e[:, None].expand(n, 3, 3, -1), g.role_eye.expand(n, 3, 3, 3),
                         erel / 8 * vis[:, None, :, None], (dist / 8 * vis[:, None]).clamp(max=2)[..., None],
                         lr * known[:, None, :, None], elos.float()[..., None], da.cos()[..., None], da.sin()[..., None],
                         inrng[..., None] * vis[:, None, :, None], known[:, None].expand(n, 3, 3).float()[..., None],
                         (da.abs() < 0.12).float()[..., None]], -1)
    return f_enemy, aim_e, known, alive


def _rest(o, g, s, pos, face, rects, rays, f_self, f_mate, f_enemy, f_enemy_v, aim_e, known, alive):
    n = s.shape[0]
    sc = g.scale
    # 弾（自分に近い 8 個）
    b = o['bullets']
    bex = b[..., 5] > 0.5
    bp = b[..., :2] * sc
    bv = b[..., 2:4] * 24
    br = bp[:, None] - pos[:, :, None]                             # (n,3,24,2)
    bd = br.norm(dim=-1)
    bd = torch.where(bex[:, None], bd, torch.full_like(bd, 1e9))
    dk, ik = bd.topk(NBUL, dim=2, largest=False)
    bm = dk < 1e8
    gi = lambda x: x.gather(2, ik[..., None].expand(-1, -1, -1, x.shape[-1]))
    br_k = gi(br)
    bv_k = gi(bv[:, None].expand(n, 3, -1, 2))
    ben = gi(b[..., 4:5][:, None].expand(n, 3, -1, 1))
    vv = (bv_k * bv_k).sum(-1).clamp(min=1e-6)
    tc = (-(br_k * bv_k).sum(-1) / vv).clamp(0, 1.0)
    miss = (br_k + bv_k * tc[..., None]).norm(dim=-1)
    bmf = bm.float()[..., None]
    f_bul = torch.cat([br_k / 6, bv_k / 24, ben, tc[..., None], (miss / 2).clamp(max=2)[..., None],
                       (dk.clamp(max=6) / 6)[..., None], (miss < 0.45).float()[..., None] * ben], -1) * bmf

    # 箱
    cpos = g.crates.expand(n, 3, -1, 2)
    crel = cpos - pos[:, :, None]
    chp = o['crates'][:, None].expand(n, 3, -1)
    f_crate = torch.cat([crel / 8, cpos / sc, chp[..., None], crel.norm(dim=-1, keepdim=True) / 8], -1)
    cm = chp > 0

    # 防壁
    bb = o['barriers'][:, None].expand(n, 3, 2, 6)
    bc = bb[..., 1:3] * sc
    brl = bc - pos[:, :, None]
    f_bar = torch.cat([bb, brl / 8, brl.norm(dim=-1, keepdim=True) / 8], -1)
    barm = bb[..., 4] > 0

    feats = {'self': f_self, 'mate': f_mate, 'enemy': f_enemy, 'bul': f_bul, 'bul_m': bm, 'crate': f_crate,
             'crate_m': cm, 'bar': f_bar, 'bar_m': barm}
    if f_enemy_v is not None:
        feats['enemy_v'] = f_enemy_v
    # 狙いの候補が使えるか
    aim_ok = torch.ones(n, 3, N_AIM, dtype=torch.bool, device=g.dev)
    aim_ok[..., :3] = (known & alive)[:, None].expand(n, 3, 3)
    aux = {'aim_e': aim_e, 'aim_ok': aim_ok, 'face': face}
    return feats, aux


def decode(act, aux, g):
    """離散の操作 (n,3,6) [move, aim, fire, ability, shield, reload] → api の操作辞書"""
    mvi, ami = act[..., 0], act[..., 1]
    n = mvi.shape[0]
    d16 = g.dir16[(mvi - 1).clamp(min=0)]
    move = torch.where((mvi > 0)[..., None], d16, torch.zeros_like(d16))
    aim_t = aux['aim_e'].gather(2, ami.clamp(max=2)[..., None])[..., 0]
    aim_a = g.ang16[(ami - 3).clamp(0, 15)]
    mv_ang = torch.atan2(move[..., 1], move[..., 0])
    aim_m = torch.where(mvi > 0, mv_ang, aux['face'])
    aim = torch.where(ami < 3, aim_t, torch.where(ami < 19, aim_a, aim_m))
    face_v = torch.stack([aux['face'].cos(), aux['face'].sin()], -1)
    dash = torch.where((mvi > 0)[..., None], move, face_v)
    return {'move': move, 'aim': aim, 'fire': act[..., 2] > 0, 'ability': act[..., 3] > 0,
            'shield': act[..., 4] > 0, 'reload': act[..., 5] > 0, 'dash_dir': dash}
