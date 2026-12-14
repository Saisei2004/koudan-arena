"""先読み用のシミュレーター（core/venv.py の VecArena と同じ決まり）。

違いは「CUDA グラフに丸ごと記録できる」ことだけ:
  - 途中で GPU→CPU の問い合わせ（.any() など）をしない、ステップ中に新しい定数テンソルを作らない
  - 描画用の記録・撃破の記録はしない
  - 状態はすべて self.S（辞書）に入れ、ステップは S を読んで新しい S を返す（記録しやすい形）
決まりの数字・処理の順番は venv.py の step と同じにしてある（parity_check() で突き合わせ）。
"""
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# core（game.py・venv.py・api.py）の場所: 上の階層を順に探す（entries/ でも submissions/ でも動くように）
_d = HERE
for _ in range(5):
    _d = os.path.dirname(_d)
    for _p in (_d, os.path.join(_d, 'core')):
        if os.path.exists(os.path.join(_p, 'game.py')) and os.path.exists(os.path.join(_p, 'api.py')):
            if _p not in sys.path:
                sys.path.insert(0, _p)
            break
    else:
        continue
    break
import game as G  # noqa: E402
import venv as V  # noqa: E402

DT = G.DT
INF = float('inf')
SLOT_TEAM = [0, 0, 0, 1, 1, 1]
SLOT_ROLE = ['S', 'B', 'G', 'S', 'B', 'G']

STATE_KEYS = ['pos', 'vel', 'dash_dir', 'face', 'hp', 'respawn', 'alive', 'deaths', 'ammo', 'reload_t', 'fire_t',
              'ability_t', 'shield', 'shield_idle', 'dash_t', 'shield_up', 'crate_hp', 'bar_rect', 'bar_hp', 'bar_t',
              'pack_t', 'b_pos', 'b_vel', 'b_alive', 'b_team', 'b_dmg', 'b_left', 'b_brawl', 'gauge', 'owner', 't',
              'done', 'winner', 'vis', 'sees', 'los']


class Consts:
    """地図・役割の定数（GPU に 1 回だけ置く）"""

    def __init__(self, dev):
        self.dev = dev
        walls, crates, packs, spawns = G.build_map()
        f = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)
        self.walls = f(walls)
        self.crate_c = f(crates)
        self.C = len(crates)
        self.crate_r = torch.cat([self.crate_c - 0.32, self.crate_c + 0.32], 1)
        self.packs = f(packs)
        self.spawn_pos = f([spawns[SLOT_TEAM[s]][s % 3] for s in range(6)])
        self.spawn_face = f([0.0, 0.0, 0.0, math.pi, math.pi, math.pi])
        self.team = torch.tensor(SLOT_TEAM, device=dev)
        P = lambda k: f([G.ROLE[r].get(k, 0.0) for r in SLOT_ROLE])
        self.p = {k: P(k) for k in ['hp', 'speed', 'turn', 'mag', 'reload', 'interval', 'pellets', 'spread',
                                     'bullet_speed', 'bullet_range', 'dmg', 'ability_cd', 'shield']}
        g = G.ROLE['G']
        self.g = dict(regen=g['shield_regen'], delay=g['shield_delay'], arc=g['shield_arc'], sspeed=g['shield_speed'],
                      smax=float(g['shield']))
        self.is_g = torch.tensor([r == 'G' for r in SLOT_ROLE], device=dev)
        self.is_s = torch.tensor([r == 'S' for r in SLOT_ROLE], device=dev)
        self.is_b = torch.tensor([r == 'B' for r in SLOT_ROLE], device=dev)
        self.dash_time = torch.where(self.is_s, 0.22, 0.38)
        self.dash_speed = torch.where(self.is_s, 9.0, 8.0)
        self.far4 = f([-100.0, -100.0, -99.9, -99.9])
        self.zone = f(G.ZONE)
        self.dirs4 = f([[-1.0, 0], [1, 0], [0, -1], [0, 1]])
        self.bar_team = torch.tensor([0, 1], device=dev)
        self.eye6 = torch.eye(6, dtype=torch.bool, device=dev)
        self.enemy_mask = self.team[:, None] != self.team[None, :]
        self.cos75 = math.radians(75)
        self.role_id = torch.tensor([0, 1, 2, 0, 1, 2], device=dev)
        self.arangeK = torch.arange(6, device=dev)
        self.owner_slot = torch.arange(6, device=dev)
        self.gi = torch.tensor([2, 5], device=dev)
        self.los_tab = None
        self.team_g = self.team[self.gi]

    def load_los_table(self):
        """壁（壊れない物だけ）の見通し表: 0.25m 格子の中心どうし。先読み用（近似）"""
        path = os.path.join(HERE, 'los_table.npz')
        NXc, NYc = int(G.MW / 0.25), int(G.MH / 0.25)
        NC = NXc * NYc
        if os.path.exists(path):
            tab = np.unpackbits(np.load(path)['t'])[:NC * NC].astype(bool)
            tab = torch.tensor(tab, device=self.dev)
        else:
            cx = (torch.arange(NC, device=self.dev) // NYc + 0.5) * 0.25
            cy = (torch.arange(NC, device=self.dev) % NYc + 0.5) * 0.25
            c = torch.stack([cx, cy], 1)
            rows = []
            for i in range(0, NC, 32):
                a = c[i:i + 32]
                t = seg_aabb(a[:, None, None], c[None, :, None], self.walls[None, None])
                rows.append(~(t < 0.999).any(-1))
            tab = torch.cat(rows, 0).reshape(-1)
            np.savez_compressed(path, t=np.packbits(tab.cpu().numpy()))
        self.los_tab = tab
        self.NYc, self.NC = NYc, NC
        self.NXc = NXc
        self.dyn_r = None

    def cell(self, p):
        cx = (p[..., 0] / 0.25).long().clamp(0, self.NXc - 1)
        cy = (p[..., 1] / 0.25).long().clamp(0, self.NYc - 1)
        return cx * self.NYc + cy


def angwrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def seg_aabb(p0, p1, r):
    return V.seg_aabb(p0, p1, r)


def seg_circle(p0, p1, c, r):
    return V.seg_circle(p0, p1, c, r)


def blockers(K, S):
    n = S['pos'].shape[0]
    far = K.far4
    rs = [K.walls.expand(n, -1, 4),
          torch.where((S['crate_hp'] > 0)[..., None], K.crate_r.expand(n, -1, 4), far.expand(n, K.C, 4)),
          torch.where(((S['bar_t'] > 0) & (S['bar_hp'] > 0))[..., None], S['bar_rect'], far.expand(n, 2, 4))]
    return torch.cat(rs, 1)


def dyn_blockers(K, S):
    n = S['pos'].shape[0]
    far = K.far4
    return torch.cat([torch.where((S['crate_hp'] > 0)[..., None], K.crate_r.expand(n, -1, 4), far.expand(n, K.C, 4)),
                      torch.where(((S['bar_t'] > 0) & (S['bar_hp'] > 0))[..., None], S['bar_rect'], far.expand(n, 2, 4))], 1)


def vision(K, S, rects=None, fast=False):
    """S に vis (N,2,6)・sees (N,6,6)・los (N,6,6) を入れる。fast: 壁は見通し表で（近似）"""
    pos, alive = S['pos'], S['alive']
    if fast:
        c = K.cell(pos)
        los = K.los_tab[c[:, :, None] * K.NC + c[:, None, :]]
        t = seg_aabb(pos[:, :, None, None], pos[:, None, :, None], dyn_blockers(K, S)[:, None, None])
        los = los & ~(t < 0.999).any(-1)
    else:
        if rects is None:
            rects = blockers(K, S)
        t = seg_aabb(pos[:, :, None, None], pos[:, None, :, None], rects[:, None, None])
        los = ~(t < 0.999).any(-1)
    d = pos[:, None] - pos[:, :, None]
    dist = d.norm(dim=-1)
    th = torch.atan2(d[..., 1], d[..., 0])
    incone = (angwrap(th - S['face'][:, :, None]).abs() < K.cos75) | (dist < 2.2)
    both = alive[:, :, None] & alive[:, None, :]
    los = los & both & (dist < 11.0)
    sees = los & incone & K.enemy_mask
    S['los'] = los
    S['sees'] = sees
    S['vis'] = torch.stack([sees[:, :3].any(1), sees[:, 3:].any(1)], 1)
    return S


def _push_out(K, pos, rects):
    R = G.R_AGENT
    lo, hi = rects[:, None, :, :2], rects[:, None, :, 2:]
    p = pos[:, :, None]
    c = torch.minimum(torch.maximum(p, lo), hi)
    d = p - c
    d2 = (d * d).sum(-1)
    inside = d2 < 1e-12
    pen = d2 < R * R
    dn = d2.clamp(min=1e-12).sqrt()
    push = d / dn[..., None] * (R - dn)[..., None]
    dists = torch.stack([p[..., 0] - lo[..., 0], hi[..., 0] - p[..., 0], p[..., 1] - lo[..., 1], hi[..., 1] - p[..., 1]], -1)
    k = dists.argmin(-1)
    dirs = K.dirs4[k]
    push_in = dirs * (dists.gather(-1, k[..., None]) + R)
    push = torch.where(inside[..., None], push_in, push)
    push = torch.where(pen[..., None], push, torch.zeros_like(push))
    return pos + push.sum(2)


def _separate(K, pos, live):
    d = pos[:, None] - pos[:, :, None]
    nrm = d.norm(dim=-1)
    R2 = 2 * G.R_AGENT
    ov = live[:, :, None] & live[:, None, :] & (nrm > 1e-6) & (nrm < R2) & ~K.eye6
    push = torch.where(ov[..., None], d / nrm.clamp(min=1e-6)[..., None] * ((R2 - nrm) / 2)[..., None], torch.zeros_like(d))
    return pos - push.sum(2)


def _spawn_mask(K, S, m):
    n = m.shape[0]
    S['pos'] = torch.where(m[..., None], K.spawn_pos.expand(n, 6, 2), S['pos'])
    S['face'] = torch.where(m, K.spawn_face.expand(n, 6), S['face'])
    S['vel'] = torch.where(m[..., None], torch.zeros_like(S['vel']), S['vel'])
    S['hp'] = torch.where(m, K.p['hp'].expand(n, 6), S['hp'])
    S['alive'] = S['alive'] | m
    S['ammo'] = torch.where(m, K.p['mag'].expand(n, 6), S['ammo'])
    for name in ('reload_t', 'fire_t', 'dash_t', 'respawn', 'shield_idle'):
        S[name] = torch.where(m, torch.zeros_like(S[name]), S[name])
    S['shield'] = torch.where(m, K.p['shield'].expand(n, 6), S['shield'])
    S['shield_up'] = S['shield_up'] & ~m


def step(K, S, act, noise=None, fast=False):
    """venv.VecArena.step と同じ決まり。S（辞書）を書き換えて返す。act は 6 人ぶん（環境の座標）。
    noise: (N,6,6) の標準正規乱数（None ならぶれなし）"""
    p = K.p
    n = S['pos'].shape[0]
    done = S['done']
    live = S['alive'] & ~done[:, None]
    dead = ~S['alive'] & ~done[:, None]
    S['respawn'] = torch.where(dead, S['respawn'] - DT, S['respawn'])
    rs = dead & (S['respawn'] <= 1e-5)
    _spawn_mask(K, S, rs)
    # 向き
    turn = p['turn'] * DT
    dth = angwrap(act['aim'] - S['face']).clamp(-turn, turn)
    S['face'] = torch.where(live, angwrap(S['face'] + dth), S['face'])
    # 盾
    S['shield_up'] = live & K.is_g & act['shield'] & (S['shield'] > 0)
    S['shield_idle'] = S['shield_idle'] + DT
    regen = K.is_g & (S['shield_idle'] > K.g['delay'])
    S['shield'] = torch.where(regen, (S['shield'] + K.g['regen'] * DT).clamp(max=K.g['smax']), S['shield'])
    # 特技
    S['ability_t'] = (S['ability_t'] - DT).clamp(min=0)
    use = live & act['ability'] & (S['ability_t'] <= 0)
    mv = act['move']
    mn = mv.norm(dim=-1, keepdim=True)
    mv = torch.where(mn > 1, mv / mn.clamp(min=1e-9), mv)
    face = S['face']
    facev = torch.stack([face.cos(), face.sin()], -1)
    ddir = act.get('dash_dir')
    if ddir is None:
        ddir = torch.where(mn > 0.2, mv / mn.clamp(min=1e-9), facev)
    else:
        ddir = ddir / ddir.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    dash = use & ~K.is_g
    S['dash_dir'] = torch.where(dash[..., None], ddir, S['dash_dir'])
    S['dash_t'] = torch.where(dash, K.dash_time.expand(n, 6), S['dash_t'])
    bar = use & K.is_g
    gi = K.gi
    c = S['pos'].index_select(1, gi) + 0.9 * facev.index_select(1, gi)        # (N,2,2)
    gf = face.index_select(1, gi)
    horiz = gf.cos().abs() > gf.sin().abs()
    hw = torch.where(horiz, 0.12, 0.7)
    hh = torch.where(horiz, 0.7, 0.12)
    rect = torch.stack([c[..., 0] - hw, c[..., 1] - hh, c[..., 0] + hw, c[..., 1] + hh], -1)
    b2 = bar.index_select(1, gi)
    S['bar_rect'] = torch.where(b2[..., None], rect, S['bar_rect'])
    S['bar_hp'] = torch.where(b2, torch.full_like(S['bar_hp'], G.BARRIER_HP), S['bar_hp'])
    S['bar_t'] = torch.where(b2, torch.full_like(S['bar_t'], G.BARRIER_TIME), S['bar_t'])
    S['ability_t'] = torch.where(use, p['ability_cd'].expand(n, 6), S['ability_t'])
    # 移動
    speed = torch.where(S['shield_up'], K.g['sspeed'], p['speed'].expand(n, 6))
    speed = torch.where(S['reload_t'] > 0, speed * 0.85, speed)
    vel = mv * speed[..., None]
    dashing = S['dash_t'] > 0
    S['dash_t'] = (S['dash_t'] - DT).clamp(min=0)
    vel = torch.where(dashing[..., None], S['dash_dir'] * K.dash_speed[None, :, None], vel)
    vel = torch.where(live[..., None], vel, torch.zeros_like(vel))
    S['vel'] = vel
    rects = blockers(K, S)
    pos = S['pos']
    for _ in range(2):
        pos = pos + vel * DT / 2
        pos = _push_out(K, pos, rects)
    S['pos'] = _separate(K, pos, live)
    # 射撃・リロード
    S['fire_t'] = (S['fire_t'] - DT).clamp(min=0)
    reloading = S['reload_t'] > 0
    S['reload_t'] = torch.where(reloading, S['reload_t'] - DT, S['reload_t'])
    fin = reloading & (S['reload_t'] <= 1e-5)
    S['ammo'] = torch.where(fin, p['mag'].expand(n, 6), S['ammo'])
    start_rl = live & ~reloading & act['reload'] & (S['ammo'] < p['mag'])
    fire = live & ~reloading & ~start_rl & act['fire'] & (S['fire_t'] <= 0) & (S['ammo'] > 0) & ~S['shield_up']
    S['reload_t'] = torch.where(start_rl, p['reload'].expand(n, 6), S['reload_t'])
    _fire(K, S, fire, noise)
    S['ammo'] = torch.where(fire, S['ammo'] - 1, S['ammo'])
    S['fire_t'] = torch.where(fire, p['interval'].expand(n, 6), S['fire_t'])
    S['shield_idle'] = torch.where(fire & K.is_g, torch.zeros_like(S['shield_idle']), S['shield_idle'])
    auto_rl = fire & (S['ammo'] <= 0)
    S['reload_t'] = torch.where(auto_rl, p['reload'].expand(n, 6), S['reload_t'])
    # 弾
    _bullets(K, S, fast)
    S['bar_t'] = (S['bar_t'] - DT).clamp(min=0)
    # 撃破
    died = S['alive'] & (S['hp'] <= 0)
    S['alive'] = S['alive'] & ~died
    S['deaths'] = S['deaths'] + died.float()
    S['respawn'] = torch.where(died, (2.0 + 1.5 * (S['deaths'] - 1)).clamp(max=12.0), S['respawn'])
    S['shield_up'] = S['shield_up'] & ~died
    S['died'] = died
    # 回復
    hp = S['hp']
    pt = []
    for k in range(2):
        avail = S['pack_t'][:, k] <= 0
        near = (S['pos'] - K.packs[k]).norm(dim=-1) < 0.5
        cand = S['alive'] & near & (hp < p['hp']) & avail[:, None]
        take = cand.any(1)
        who = cand.float().argmax(1)
        heal = torch.zeros_like(hp).scatter(1, who[:, None], take[:, None].float() * G.PACK_HEAL)
        hp = torch.minimum(hp + heal, p['hp'])
        pt.append(torch.where(take, torch.full_like(S['pack_t'][:, k], G.PACK_RESPAWN), (S['pack_t'][:, k] - DT).clamp(min=0)))
    S['hp'] = hp
    S['pack_t'] = torch.stack(pt, 1)
    # 占拠
    S['t'] = S['t'] + (~done).float()
    inz = S['alive'] & ((S['pos'] - K.zone).norm(dim=-1) < G.ZONE_R)
    pres = torch.stack([inz[:, :3].any(1), inz[:, 3:].any(1)], 1)
    unlocked = S['t'] * DT >= G.ZONE_UNLOCK - 1e-6
    solo = pres[:, 0] ^ pres[:, 1]
    own = torch.where(pres[:, 0], 0, 1)
    S['owner'] = torch.where(unlocked & solo, own, torch.where(unlocked & pres[:, 0] & pres[:, 1], 2, -1))
    add = (unlocked & solo & ~done).float() * G.CAP_RATE * DT
    S['gauge'] = (S['gauge'] + torch.stack([add * (own == 0), add * (own == 1)], 1)).clamp(max=100.0)
    vision(K, S, fast=fast)
    fin_g = S['gauge'].amax(1) >= 100
    fin_t = S['t'] >= G.T_MAX - 0.5
    newly = ~done & (fin_g | fin_t)
    win = torch.where(S['gauge'][:, 0] > S['gauge'][:, 1], 0, torch.where(S['gauge'][:, 1] > S['gauge'][:, 0], 1, -1))
    S['winner'] = torch.where(newly, win, S['winner'])
    S['done'] = done | newly
    return S


def _fire(K, S, fire, noise):
    n = fire.shape[0]
    B = S['b_alive'].shape[1]
    p = K.p
    Kk = 6
    k = K.arangeK
    pel = p['pellets']
    valid = fire[..., None] & (k[None, None, :] < pel[None, :, None])
    if noise is None:
        noise = torch.zeros(n, 6, Kk, device=fire.device)
    single = pel[None, :, None] == 1
    spread = p['spread'][None, :, None]
    frac = k[None, None, :] / (pel[None, :, None] - 1).clamp(min=1)
    face = S['face']
    th = torch.where(single, face[..., None] + noise * spread, face[..., None] + spread * (frac - 0.5) * 2 + noise * 0.03)
    v = torch.stack([th.cos(), th.sin()], -1) * p['bullet_speed'][None, :, None, None]
    fv = torch.stack([face.cos(), face.sin()], -1)
    muzzle = (S['pos'] + 0.35 * fv)[:, :, None].expand(-1, -1, Kk, -1)
    req = valid.reshape(n, 6 * Kk)
    rank = req.long().cumsum(1) - 1
    free = ~S['b_alive']
    nfree = free.sum(1, keepdim=True)
    order = torch.argsort((~free).float(), dim=1, stable=True)
    ok = req & (rank < nfree)
    slot = order.gather(1, rank.clamp(min=0, max=B - 1))
    slot = torch.where(ok, slot, torch.full_like(slot, B))

    def put(dst, src):
        ext = torch.cat([dst, torch.zeros_like(dst[:, :1])], 1)
        idx = slot if src.dim() == 2 else slot[..., None].expand(-1, -1, src.shape[-1])
        ext = ext.scatter(1, idx, src)
        return ext[:, :B]
    owner = K.owner_slot[None, :, None].expand(n, 6, Kk).reshape(n, -1)
    S['b_pos'] = put(S['b_pos'], muzzle.reshape(n, -1, 2))
    S['b_vel'] = put(S['b_vel'], v.reshape(n, -1, 2))
    S['b_team'] = put(S['b_team'], K.team[owner])
    S['b_dmg'] = put(S['b_dmg'], p['dmg'][owner])
    S['b_left'] = put(S['b_left'], p['bullet_range'][owner])
    S['b_brawl'] = put(S['b_brawl'], K.is_b[owner])
    S['b_alive'] = put(S['b_alive'], ok)


def _bullets(K, S, fast=False):
    n, B = S['b_alive'].shape
    p0 = S['b_pos']
    step_ = S['b_vel'] * DT
    p1 = p0 + step_
    al = S['b_alive']
    bt = S['b_team']
    if fast:
        blocked = ~K.los_tab[K.cell(p0) * K.NC + K.cell(p1)]
        tw = torch.where(blocked, torch.full_like(p0[..., 0], 0.5), torch.full_like(p0[..., 0], INF))
    else:
        tw = seg_aabb(p0[:, :, None], p1[:, :, None], K.walls[None, None]).amin(-1)
    tc = seg_aabb(p0[:, :, None], p1[:, :, None], K.crate_r[None, None])
    tc = torch.where((S['crate_hp'] > 0)[:, None], tc, torch.full_like(tc, INF))
    tb = seg_aabb(p0[:, :, None], p1[:, :, None], S['bar_rect'][:, None])
    bok = (S['bar_t'] > 0)[:, None] & (S['bar_hp'] > 0)[:, None] & (K.bar_team[None, None] != bt[..., None])
    tb = torch.where(bok, tb, torch.full_like(tb, INF))
    GU = K.gi
    gpos = S['pos'].index_select(1, GU)
    ts = seg_circle(p0[:, :, None], p1[:, :, None], gpos[:, None], 0.5)
    hp_pt = p0[:, :, None] + step_[:, :, None] * ts.clamp(max=1)[..., None]
    thh = torch.atan2(hp_pt[..., 1] - gpos[:, None, :, 1], hp_pt[..., 0] - gpos[:, None, :, 0])
    front = angwrap(thh - S['face'].index_select(1, GU)[:, None]).abs() < K.g['arc']
    sok = S['shield_up'].index_select(1, GU)[:, None] & (S['shield'].index_select(1, GU)[:, None] > 0) & front & (K.team_g[None, None] != bt[..., None])
    ts = torch.where(sok, ts, torch.full_like(ts, INF))
    ta = seg_circle(p0[:, :, None], p1[:, :, None], S['pos'][:, None], G.R_AGENT)
    aok = S['alive'][:, None] & (K.team[None, None] != bt[..., None])
    ta = torch.where(aok, ta, torch.full_like(ta, INF))
    allt = torch.cat([tw[..., None], tc, tb, ts, ta], -1)
    tmin, kidx = allt.min(-1)
    hit = al & torch.isfinite(tmin)
    tt = torch.where(hit, tmin, torch.ones_like(tmin))
    S['b_pos'] = torch.where(al[..., None], p0 + step_ * tt[..., None], p0)
    S['b_left'] = S['b_left'] - step_.norm(dim=-1) * tt
    C = K.C
    mult = torch.where(S['b_brawl'], 2.0, 1.0)
    dmg = S['b_dmg']
    o_c, o_b, o_s, o_a = 1, 1 + C, 3 + C, 5 + C
    hc = hit & (kidx >= o_c) & (kidx < o_b)
    hb = hit & (kidx >= o_b) & (kidx < o_s)
    hs = hit & (kidx >= o_s) & (kidx < o_a)
    ha = hit & (kidx >= o_a)
    z = lambda m: torch.zeros(n, m, device=p0.device)
    ci = (kidx - o_c).clamp(0, C - 1)
    S['crate_hp'] = S['crate_hp'] - z(C).scatter_add(1, ci, (dmg * mult) * hc)
    bi = (kidx - o_b).clamp(0, 1)
    S['bar_hp'] = S['bar_hp'] - z(2).scatter_add(1, bi, (dmg * mult) * hb)
    si = (kidx - o_s).clamp(0, 1)
    sd = z(2).scatter_add(1, si, (dmg * mult) * hs)
    gs = S['shield'].index_select(1, GU)
    news = (gs - sd).clamp(min=0)
    gmask = K.is_g.expand(n, 6)
    sh_full = torch.stack([S['shield'][:, 0], S['shield'][:, 1], news[:, 0], S['shield'][:, 3], S['shield'][:, 4], news[:, 1]], 1)
    S['shield'] = sh_full
    si_full = torch.stack([torch.zeros_like(sd[:, 0])] * 2 + [sd[:, 0]] + [torch.zeros_like(sd[:, 0])] * 2 + [sd[:, 1]], 1)
    S['shield_idle'] = torch.where(gmask & (si_full > 0), torch.zeros_like(S['shield_idle']), S['shield_idle'])
    ai = (kidx - o_a).clamp(0, 5)
    ad = z(6).scatter_add(1, ai, dmg * ha)
    S['hp'] = S['hp'] - ad
    S['shield_idle'] = torch.where(K.is_g & (ad > 0), torch.zeros_like(S['shield_idle']), S['shield_idle'])
    S['b_alive'] = al & ~hit & (S['b_left'] > 0)


def from_env(env):
    """VecArena の中身 → S（突き合わせ用）"""
    S = {}
    for k in STATE_KEYS:
        if k in ('vis', 'sees', 'los'):
            continue
        v = getattr(env, k)
        if k in ('deaths', 't'):
            v = v.float()
        S[k] = v.clone()
    return S


def parity_check(n=256, steps=400, seed=3):
    """乱れなし（noise=False）で VecArena と同じに進むか"""
    dev = torch.device('cuda')
    env = V.VecArena(n, dev, seed=seed, noise=False)
    K = Consts(dev)
    S = from_env(env)
    vision(K, S)
    g = torch.Generator(device=dev)
    g.manual_seed(1)
    worst = 0.0
    import api
    b0, b1 = api.BaselineBot(n), api.BaselineBot(n)
    for t in range(steps):
        a0 = api.to_env_actions(b0.act(api.observe(env, 0)), 0, n, dev)
        a1 = api.to_env_actions(b1.act(api.observe(env, 1)), 1, n, dev)
        a = api.merge(a0, a1, env)
        r = V.random_actions(env)
        a['ability'] = r['ability']
        a['dash_dir'] = torch.randn(n, 6, 2, device=dev)
        env.step(a, auto_reset=False)
        S = step(K, S, a)
        e = max(float((env.pos - S['pos']).abs().max()), float((env.hp - S['hp']).abs().max()),
                float((env.gauge - S['gauge']).abs().max()))
        worst = max(worst, e)
        if e > 1e-3:
            print('ずれ', t, e)
            break
    print('最大のずれ', worst, '撃破', int(env.deaths.sum()), int(S['deaths'].sum()))


if __name__ == '__main__':
    parity_check()
