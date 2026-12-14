"""光弾アリーナ v2 の GPU 並列版（PyTorch）。game.py と同じ決まりを N 試合同時に進める。

  env = VecArena(4096, 'cuda')
  env.step(actions)   # actions: dict(move=(N,6,2), aim=(N,6), fire/ability/shield/reload=(N,6) bool, dash_dir=(N,6,2) 任意)
スロット: 0..2 = 青（射手・突撃・盾）、3..5 = オレンジ（同じ順）
record=i を渡すと、その試合の出来事を描画用に残す（frame() で render2 と同じ形の辞書を返す）
"""
import math

import numpy as np
import torch

import game as G

SLOT_TEAM = [0, 0, 0, 1, 1, 1]
SLOT_ROLE = ['S', 'B', 'G', 'S', 'B', 'G']
GUARDS = [2, 5]
FAR = torch.tensor([-100.0, -100.0, -99.9, -99.9])
INF = float('inf')


def seg_aabb(p0, p1, r, pad=0.0):
    """線分 p0→p1 と矩形 r=(x0,y0,x1,y1) の最初の交点の t（0..1）。当たらなければ inf。形はブロードキャスト。"""
    d = p1 - p0
    lo = r[..., :2] - pad
    hi = r[..., 2:] + pad
    eps = 1e-9
    dz = d.abs() < eps
    dd = torch.where(dz, torch.full_like(d, eps), d)
    t1 = (lo - p0) / dd
    t2 = (hi - p0) / dd
    tmin_ax = torch.minimum(t1, t2)
    tmax_ax = torch.maximum(t1, t2)
    inside = (p0 >= lo) & (p0 <= hi)
    tmin_ax = torch.where(dz, torch.where(inside, -INF, INF), tmin_ax)
    tmax_ax = torch.where(dz, torch.where(inside, INF, -INF), tmax_ax)
    tmin = tmin_ax.amax(-1).clamp(min=0.0)
    tmax = tmax_ax.amin(-1).clamp(max=1.0)
    return torch.where(tmin <= tmax, tmin, torch.full_like(tmin, INF))


def seg_circle(p0, p1, c, r):
    d = p1 - p0
    f = p0 - c
    a = (d * d).sum(-1).clamp(min=1e-12)
    b = 2 * (f * d).sum(-1)
    cc = (f * f).sum(-1) - r * r
    disc = b * b - 4 * a * cc
    s = disc.clamp(min=0).sqrt()
    t = (-b - s) / (2 * a)
    hit = (disc >= 0) & (t >= 0) & (t <= 1)
    t = torch.where(hit, t, torch.full_like(t, INF))
    return torch.where(cc <= 0, torch.zeros_like(t), t)


def angwrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class VecArena:
    def __init__(self, n, device='cuda', seed=0, nbullet=64, record=None, noise=True):
        self.n, self.dev, self.B = n, torch.device(device), nbullet
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        walls, crates, packs, spawns = G.build_map()
        dv = self.dev
        self.walls = torch.tensor(walls, dtype=torch.float32, device=dv)                 # (Rw,4)
        self.crate_c = torch.tensor(crates, dtype=torch.float32, device=dv)              # (C,2)
        self.C = len(crates)
        h = 0.32
        self.crate_r = torch.cat([self.crate_c - h, self.crate_c + h], 1)                # (C,4)
        self.packs = torch.tensor(packs, dtype=torch.float32, device=dv)
        self.spawn_pos = torch.tensor([spawns[SLOT_TEAM[s]][s % 3] for s in range(6)], dtype=torch.float32, device=dv)
        self.spawn_face = torch.tensor([0.0, 0.0, 0.0, math.pi, math.pi, math.pi], device=dv)
        self.team = torch.tensor(SLOT_TEAM, device=dv)
        P = lambda k, d=0.0: torch.tensor([G.ROLE[r].get(k, d) for r in SLOT_ROLE], dtype=torch.float32, device=dv)
        self.p = {k: P(k) for k in ['hp', 'speed', 'turn', 'mag', 'reload', 'interval', 'pellets', 'spread',
                                     'bullet_speed', 'bullet_range', 'dmg', 'ability_cd', 'shield']}
        g = G.ROLE['G']
        self.g = dict(regen=g['shield_regen'], delay=g['shield_delay'], arc=g['shield_arc'], sspeed=g['shield_speed'])
        self.is_g = torch.tensor([r == 'G' for r in SLOT_ROLE], device=dv)
        self.is_s = torch.tensor([r == 'S' for r in SLOT_ROLE], device=dv)
        self.is_b = torch.tensor([r == 'B' for r in SLOT_ROLE], device=dv)
        self.record = record
        self.noise = noise
        self._alloc()
        self.reset()

    # ---------- 状態 ----------
    def _alloc(self):
        n, dv, B = self.n, self.dev, self.B
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=dv)
        self.pos, self.vel, self.dash_dir = z(n, 6, 2), z(n, 6, 2), z(n, 6, 2)
        self.face, self.hp, self.respawn = z(n, 6), z(n, 6), z(n, 6)
        self.alive = z(n, 6, dt=torch.bool)
        self.deaths, self.kills = z(n, 6, dt=torch.int32), z(n, 6, dt=torch.int32)
        self.ammo, self.reload_t, self.fire_t, self.ability_t = z(n, 6), z(n, 6), z(n, 6), z(n, 6)
        self.shield, self.shield_idle, self.dash_t = z(n, 6), z(n, 6), z(n, 6)
        self.shield_up = z(n, 6, dt=torch.bool)
        self.last_hit = torch.full((n, 6), -1, dtype=torch.long, device=dv)
        self.crate_hp = z(n, self.C)
        self.bar_rect, self.bar_hp, self.bar_t = z(n, 2, 4), z(n, 2), z(n, 2)
        self.pack_t = z(n, 2)
        self.b_pos, self.b_vel, self.b_trail = z(n, B, 2), z(n, B, 2), z(n, B, 2)
        self.b_alive = z(n, B, dt=torch.bool)
        self.b_team = z(n, B, dt=torch.long)
        self.b_owner = z(n, B, dt=torch.long)
        self.b_dmg, self.b_left = z(n, B), z(n, B)
        self.b_brawl = z(n, B, dt=torch.bool)
        self.b_role = z(n, B, dt=torch.long)
        self.gauge = z(n, 2)
        self.owner = torch.full((n,), -1, dtype=torch.long, device=dv)
        self.t = z(n, dt=torch.long)
        self.done = z(n, dt=torch.bool)
        self.winner = torch.full((n,), -2, dtype=torch.long, device=dv)
        self.vis = z(n, 2, 6, dt=torch.bool)
        self.last_seen = z(n, 2, 6, 2)
        self.seen_age = torch.full((n, 2, 6), 99.0, device=dv)

    def reset(self, idx=None):
        if idx is None:
            idx = torch.arange(self.n, device=self.dev)
        if idx.numel() == 0:
            return
        self.deaths[idx] = 0
        self.kills[idx] = 0
        self.crate_hp[idx] = G.CRATE_HP
        self.bar_hp[idx] = 0
        self.bar_t[idx] = 0
        self.bar_rect[idx] = FAR.to(self.dev)
        self.pack_t[idx] = 0
        self.b_alive[idx] = False
        self.gauge[idx] = 0
        self.owner[idx] = -1
        self.t[idx] = 0
        self.done[idx] = False
        self.winner[idx] = -2
        self.seen_age[idx] = 99.0
        self.ability_t[idx] = 0
        all6 = torch.ones(idx.numel(), 6, dtype=torch.bool, device=self.dev)
        self._spawn(idx, all6)
        self._vision()

    def _spawn(self, idx, mask):
        """idx の試合の mask (k,6) の選手を出現させる"""
        m = torch.zeros(self.n, 6, dtype=torch.bool, device=self.dev)
        m[idx] = mask
        sp = self.spawn_pos.expand(self.n, 6, 2)
        self.pos = torch.where(m[..., None], sp, self.pos)
        self.face = torch.where(m, self.spawn_face.expand(self.n, 6), self.face)
        self.vel = torch.where(m[..., None], torch.zeros_like(self.vel), self.vel)
        self.hp = torch.where(m, self.p['hp'].expand(self.n, 6), self.hp)
        self.alive = self.alive | m
        self.ammo = torch.where(m, self.p['mag'].expand(self.n, 6), self.ammo)
        for name in ('reload_t', 'fire_t', 'dash_t', 'respawn', 'shield_idle'):
            setattr(self, name, torch.where(m, torch.zeros_like(getattr(self, name)), getattr(self, name)))
        self.shield = torch.where(m, self.p['shield'].expand(self.n, 6), self.shield)
        self.shield_up = self.shield_up & ~m
        self.last_hit = torch.where(m, torch.full_like(self.last_hit, -1), self.last_hit)

    # ---------- 地形 ----------
    def blockers(self, crates=True, barriers=True):
        n = self.n
        rs = [self.walls.expand(n, -1, 4)]
        if crates:
            far = FAR.to(self.dev).expand(n, self.C, 4)
            rs.append(torch.where((self.crate_hp > 0)[..., None], self.crate_r.expand(n, -1, 4), far))
        if barriers:
            far = FAR.to(self.dev).expand(n, 2, 4)
            rs.append(torch.where((self.bar_t > 0)[..., None] & (self.bar_hp > 0)[..., None], self.bar_rect, far))
        return torch.cat(rs, 1)

    def los_pairs(self, p_from, p_to, rects):
        """p_from (N,A,2) から p_to (N,B,2) が見通せるか (N,A,B)"""
        t = seg_aabb(p_from[:, :, None, None], p_to[:, None, :, None], rects[:, None, None])
        return ~(t < 0.999).any(-1)

    def _vision(self):
        rects = self.blockers()
        los = self.los_pairs(self.pos, self.pos, rects)                       # (N,6,6)
        d = self.pos[:, None] - self.pos[:, :, None]                          # (N,i,j,2) i→j
        dist = d.norm(dim=-1)
        th = torch.atan2(d[..., 1], d[..., 0])
        incone = (angwrap(th - self.face[:, :, None]).abs() < math.radians(75)) | (dist < 2.2)
        enemy = self.team[:, None] != self.team[None, :]
        sees = los & incone & (dist < 11.0) & self.alive[:, :, None] & self.alive[:, None, :] & enemy
        vis = torch.stack([sees[:, :3].any(1), sees[:, 3:].any(1)], 1)       # (N,2,6)
        self.sees = sees
        self.vis = vis
        self.last_seen = torch.where(vis[..., None], self.pos[:, None].expand(-1, 2, -1, -1), self.last_seen)
        self.seen_age = torch.where(vis, torch.zeros_like(self.seen_age), self.seen_age + G.DT)

    # ---------- 1 ステップ ----------
    @torch.no_grad()
    def step(self, act, auto_reset=True):
        n, dv, DT = self.n, self.dev, G.DT
        p = self.p
        ev = {'fire': [], 'hit': [], 'kill': [], 'crate_break': [], 'shield_break': [], 'barrier': [], 'heal': [],
              'dash': [], 'spawn': []} if self.record is not None else None
        prev_gauge = self.gauge.clone()
        prev_kills = self.kills.clone()
        prev_deaths = self.deaths.clone()
        dmg_dealt = torch.zeros(n, 6, device=dv)
        live = self.alive & ~self.done[:, None]
        # 復活
        dead = ~self.alive & ~self.done[:, None]
        self.respawn = torch.where(dead, self.respawn - DT, self.respawn)
        rs = dead & (self.respawn <= 1e-5)
        if rs.any():
            if ev is not None:
                ev['spawn'] = rs[self.record].nonzero().flatten().tolist()
            self._spawn(torch.arange(n, device=dv), rs)
        # 向き
        want = act['aim']
        turn = p['turn'] * DT
        dth = angwrap(want - self.face).clamp(-turn, turn)
        self.face = torch.where(live, angwrap(self.face + dth), self.face)
        # 盾
        self.shield_up = live & self.is_g & act['shield'] & (self.shield > 0)
        self.shield_idle = self.shield_idle + DT
        regen = self.is_g & (self.shield_idle > self.g['delay'])
        self.shield = torch.where(regen, (self.shield + self.g['regen'] * DT).clamp(max=float(G.ROLE['G']['shield'])), self.shield)
        # 特技
        self.ability_t = (self.ability_t - DT).clamp(min=0)
        use = live & act['ability'] & (self.ability_t <= 0)
        mv = act['move']
        mn = mv.norm(dim=-1, keepdim=True)
        mv = torch.where(mn > 1, mv / mn.clamp(min=1e-9), mv)
        facev = torch.stack([self.face.cos(), self.face.sin()], -1)
        ddir = act.get('dash_dir')
        if ddir is None:
            ddir = torch.where(mn > 0.2, mv / mn.clamp(min=1e-9), facev)
        else:
            ddir = ddir / ddir.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        dash = use & ~self.is_g
        self.dash_dir = torch.where(dash[..., None], ddir, self.dash_dir)
        self.dash_t = torch.where(dash, torch.where(self.is_s, 0.22, 0.38).expand(n, 6), self.dash_t)
        bar = use & self.is_g
        if bar.any():
            for k, s in enumerate(GUARDS):
                b = bar[:, s]
                c = self.pos[:, s] + 0.9 * facev[:, s]
                horiz = self.face[:, s].cos().abs() > self.face[:, s].sin().abs()
                hw = torch.where(horiz, 0.12, 0.7)
                hh = torch.where(horiz, 0.7, 0.12)
                rect = torch.stack([c[:, 0] - hw, c[:, 1] - hh, c[:, 0] + hw, c[:, 1] + hh], -1)
                self.bar_rect[:, k] = torch.where(b[:, None], rect, self.bar_rect[:, k])
                self.bar_hp[:, k] = torch.where(b, torch.full_like(self.bar_hp[:, k], G.BARRIER_HP), self.bar_hp[:, k])
                self.bar_t[:, k] = torch.where(b, torch.full_like(self.bar_t[:, k], G.BARRIER_TIME), self.bar_t[:, k])
        self.ability_t = torch.where(use, p['ability_cd'].expand(n, 6), self.ability_t)
        if ev is not None:
            ev['dash'] = dash[self.record].nonzero().flatten().tolist()
            ev['barrier'] = bar[self.record].nonzero().flatten().tolist()
        # 移動
        speed = torch.where(self.shield_up, self.g['sspeed'], p['speed'].expand(n, 6))
        speed = torch.where(self.reload_t > 0, speed * 0.85, speed)
        vel = mv * speed[..., None]
        dashing = self.dash_t > 0
        self.dash_t = (self.dash_t - DT).clamp(min=0)
        vel = torch.where(dashing[..., None], self.dash_dir * torch.where(self.is_s, 9.0, 8.0)[None, :, None], vel)
        vel = torch.where(live[..., None], vel, torch.zeros_like(vel))
        self.vel = vel
        rects = self.blockers()
        for _ in range(2):
            self.pos = self.pos + vel * DT / 2
            self.pos = self._push_out(self.pos, rects)
        self._separate(live)
        # 射撃・リロード
        self.fire_t = (self.fire_t - DT).clamp(min=0)
        reloading = self.reload_t > 0
        self.reload_t = torch.where(reloading, self.reload_t - DT, self.reload_t)
        fin = reloading & (self.reload_t <= 1e-5)
        self.ammo = torch.where(fin, p['mag'].expand(n, 6), self.ammo)
        start_rl = live & ~reloading & act['reload'] & (self.ammo < p['mag'])
        fire = live & ~reloading & ~start_rl & act['fire'] & (self.fire_t <= 0) & (self.ammo > 0) & ~self.shield_up
        self.reload_t = torch.where(start_rl, p['reload'].expand(n, 6), self.reload_t)
        if fire.any():
            self._fire(fire, ev)
        self.ammo = torch.where(fire, self.ammo - 1, self.ammo)
        self.fire_t = torch.where(fire, p['interval'].expand(n, 6), self.fire_t)
        self.shield_idle = torch.where(fire & self.is_g, torch.zeros_like(self.shield_idle), self.shield_idle)
        auto_rl = fire & (self.ammo <= 0)
        self.reload_t = torch.where(auto_rl, p['reload'].expand(n, 6), self.reload_t)
        # 弾
        self._bullets(ev, dmg_dealt)
        # 防壁の寿命
        self.bar_t = (self.bar_t - DT).clamp(min=0)
        # 撃破
        died = self.alive & (self.hp <= 0)
        if died.any():
            self.alive = self.alive & ~died
            self.deaths = self.deaths + died.int()
            self.respawn = torch.where(died, (2.0 + 1.5 * (self.deaths.float() - 1)).clamp(max=12.0), self.respawn)
            by = self.last_hit.clamp(min=0)
            self.kills = self.kills.scatter_add(1, by, (died & (self.last_hit >= 0)).int())
            self.shield_up = self.shield_up & ~died
            if ev is not None:
                for j in died[self.record].nonzero().flatten().tolist():
                    ev['kill'].append((j, int(self.last_hit[self.record, j]), self.pos[self.record, j].tolist()))
        # 回復
        for k in range(2):
            avail = self.pack_t[:, k] <= 0
            near = (self.pos - self.packs[k]).norm(dim=-1) < 0.5
            cand = self.alive & near & (self.hp < self.p['hp']) & avail[:, None]
            take = cand.any(1)
            who = cand.float().argmax(1)
            heal = torch.zeros(n, 6, device=dv).scatter(1, who[:, None], take[:, None].float() * G.PACK_HEAL)
            self.hp = torch.minimum(self.hp + heal, self.p['hp'])
            self.pack_t[:, k] = torch.where(take, torch.full_like(self.pack_t[:, k], G.PACK_RESPAWN),
                                            (self.pack_t[:, k] - DT).clamp(min=0))
            if ev is not None and bool(take[self.record]):
                ev['heal'].append((int(who[self.record]), k))
        # 占拠
        self.t = self.t + (~self.done).long()
        inz = self.alive & ((self.pos - torch.tensor(G.ZONE, device=dv)).norm(dim=-1) < G.ZONE_R)
        pres = torch.stack([inz[:, :3].any(1), inz[:, 3:].any(1)], 1)
        unlocked = self.t.float() * DT >= G.ZONE_UNLOCK
        solo = pres[:, 0] ^ pres[:, 1]
        own = torch.where(pres[:, 0], 0, 1)
        self.owner = torch.where(unlocked & solo, own, torch.where(unlocked & pres[:, 0] & pres[:, 1], 2, -1))
        add = (unlocked & solo & ~self.done).float() * G.CAP_RATE * DT
        self.gauge = (self.gauge + torch.stack([add * (own == 0), add * (own == 1)], 1)).clamp(max=100.0)
        self._vision()
        # 終了
        fin_g = self.gauge.amax(1) >= 100
        fin_t = self.t >= G.T_MAX
        newly = ~self.done & (fin_g | fin_t)
        win = torch.where(self.gauge[:, 0] > self.gauge[:, 1], 0, torch.where(self.gauge[:, 1] > self.gauge[:, 0], 1, -1))
        self.winner = torch.where(newly, win, self.winner)
        self.done = self.done | newly
        info = {'d_gauge': self.gauge - prev_gauge, 'd_kills': (self.kills - prev_kills).float(),
                'd_deaths': (self.deaths - prev_deaths).float(), 'dmg': dmg_dealt, 'newly_done': newly,
                'winner': self.winner.clone()}
        self.ev = ev
        if auto_reset and newly.any():
            self.reset(newly.nonzero().flatten())
        return info

    def _push_out(self, pos, rects):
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
        # 中心が矩形の中: 一番近い辺へ
        dists = torch.stack([p[..., 0] - lo[..., 0], hi[..., 0] - p[..., 0], p[..., 1] - lo[..., 1], hi[..., 1] - p[..., 1]], -1)
        k = dists.argmin(-1)
        dirs = torch.tensor([[-1.0, 0], [1, 0], [0, -1], [0, 1]], device=pos.device)[k]
        push_in = dirs * (dists.gather(-1, k[..., None]) + R)
        push = torch.where(inside[..., None], push_in, push)
        push = torch.where(pen[..., None], push, torch.zeros_like(push))
        return pos + push.sum(2)

    def _separate(self, live):
        d = self.pos[:, None] - self.pos[:, :, None]          # i→j
        nrm = d.norm(dim=-1)
        R2 = 2 * G.R_AGENT
        ov = live[:, :, None] & live[:, None, :] & (nrm > 1e-6) & (nrm < R2)
        ov = ov & ~torch.eye(6, dtype=torch.bool, device=self.dev)
        push = torch.where(ov[..., None], d / nrm.clamp(min=1e-6)[..., None] * ((R2 - nrm) / 2)[..., None], torch.zeros_like(d))
        self.pos = self.pos - push.sum(2)

    def _fire(self, fire, ev):
        n, B, dv = self.n, self.B, self.dev
        p = self.p
        K = 6
        k = torch.arange(K, device=dv)
        pel = p['pellets']
        valid = fire[..., None] & (k[None, None, :] < pel[None, :, None])        # (N,6,K)
        noise = torch.randn(n, 6, K, device=dv, generator=self.gen) * float(self.noise)
        single = pel[None, :, None] == 1
        spread = p['spread'][None, :, None]
        frac = k[None, None, :] / (pel[None, :, None] - 1).clamp(min=1)
        th = torch.where(single, self.face[..., None] + noise * spread,
                         self.face[..., None] + spread * (frac - 0.5) * 2 + noise * 0.03)
        v = torch.stack([th.cos(), th.sin()], -1) * p['bullet_speed'][None, :, None, None]
        fv = torch.stack([self.face.cos(), self.face.sin()], -1)
        muzzle = (self.pos + 0.35 * fv)[:, :, None].expand(-1, -1, K, -1)
        req = valid.reshape(n, 6 * K)
        rank = req.long().cumsum(1) - 1
        free = ~self.b_alive
        nfree = free.sum(1, keepdim=True)
        order = torch.argsort((~free).float(), dim=1, stable=True)               # 空きの番号が先頭に
        ok = req & (rank < nfree)
        slot = order.gather(1, rank.clamp(min=0, max=B - 1))
        slot = torch.where(ok, slot, torch.full_like(slot, B))                    # B = 捨て場
        def put(dst, src):
            ext = torch.cat([dst, torch.zeros_like(dst[:, :1])], 1)
            idx = slot if src.dim() == 2 else slot[..., None].expand(-1, -1, src.shape[-1])
            ext = ext.scatter(1, idx, src)
            return ext[:, :B]
        owner = torch.arange(6, device=dv)[None, :, None].expand(n, 6, K).reshape(n, -1)
        self.b_pos = put(self.b_pos, muzzle.reshape(n, -1, 2))
        self.b_trail = put(self.b_trail, muzzle.reshape(n, -1, 2))
        self.b_vel = put(self.b_vel, v.reshape(n, -1, 2))
        self.b_owner = put(self.b_owner, owner)
        self.b_team = put(self.b_team, self.team[owner])
        self.b_dmg = put(self.b_dmg, p['dmg'][owner])
        self.b_left = put(self.b_left, p['bullet_range'][owner])
        self.b_brawl = put(self.b_brawl, self.is_b[owner])
        role_id = torch.tensor([0, 1, 2, 0, 1, 2], device=dv)
        self.b_role = put(self.b_role, role_id[owner])
        self.b_alive = put(self.b_alive, ok)
        if ev is not None:
            ev['fire'] = fire[self.record].nonzero().flatten().tolist()

    def _bullets(self, ev, dmg_dealt):
        n, B, dv, DT = self.n, self.B, self.dev, G.DT
        if not self.b_alive.any():
            return
        p0 = self.b_pos
        step = self.b_vel * DT
        p1 = p0 + step
        al = self.b_alive
        # 壁
        tw = seg_aabb(p0[:, :, None], p1[:, :, None], self.walls[None, None]).amin(-1)
        # 箱
        tc = seg_aabb(p0[:, :, None], p1[:, :, None], self.crate_r[None, None])
        tc = torch.where((self.crate_hp > 0)[:, None], tc, torch.full_like(tc, INF))
        # 防壁（相手チームのもの）
        tb = seg_aabb(p0[:, :, None], p1[:, :, None], self.bar_rect[:, None])
        bar_team = torch.tensor([0, 1], device=dv)
        bok = (self.bar_t > 0)[:, None] & (self.bar_hp > 0)[:, None] & (bar_team[None, None] != self.b_team[..., None])
        tb = torch.where(bok, tb, torch.full_like(tb, INF))
        # 盾
        gpos = self.pos[:, GUARDS]                                    # (N,2,2)
        ts = seg_circle(p0[:, :, None], p1[:, :, None], gpos[:, None], 0.5)
        hp_pt = p0[:, :, None] + step[:, :, None] * ts.clamp(max=1)[..., None]
        thh = torch.atan2(hp_pt[..., 1] - gpos[:, None, :, 1], hp_pt[..., 0] - gpos[:, None, :, 0])
        front = angwrap(thh - self.face[:, None, GUARDS]).abs() < self.g['arc']
        sok = self.shield_up[:, None, GUARDS] & (self.shield[:, None, GUARDS] > 0) & front & \
            (self.team[GUARDS][None, None] != self.b_team[..., None])
        ts = torch.where(sok, ts, torch.full_like(ts, INF))
        # 選手
        ta = seg_circle(p0[:, :, None], p1[:, :, None], self.pos[:, None], G.R_AGENT)
        aok = self.alive[:, None] & (self.team[None, None] != self.b_team[..., None])
        ta = torch.where(aok, ta, torch.full_like(ta, INF))
        allt = torch.cat([tw[..., None], tc, tb, ts, ta], -1)         # (N,B,1+C+2+2+6)
        tmin, kidx = allt.min(-1)
        hit = al & torch.isfinite(tmin)
        tt = torch.where(hit, tmin, torch.ones_like(tmin))
        self.b_trail = torch.where(al[..., None], p0, self.b_trail)
        self.b_pos = torch.where(al[..., None], p0 + step * tt[..., None], self.b_pos)
        self.b_left = self.b_left - step.norm(dim=-1) * tt
        C = self.C
        mult = torch.where(self.b_brawl, 2.0, 1.0)
        dmg = self.b_dmg
        # 種類ごとの番号
        o_c, o_b, o_s, o_a = 1, 1 + C, 3 + C, 5 + C
        hc = hit & (kidx >= o_c) & (kidx < o_b)
        hb = hit & (kidx >= o_b) & (kidx < o_s)
        hs = hit & (kidx >= o_s) & (kidx < o_a)
        ha = hit & (kidx >= o_a)
        if hc.any():
            ci = (kidx - o_c).clamp(0, C - 1)
            before = self.crate_hp > 0
            self.crate_hp = self.crate_hp - torch.zeros(n, C, device=dv).scatter_add(1, ci, (dmg * mult) * hc)
            if ev is not None:
                ev['crate_break'] = (before & (self.crate_hp <= 0))[self.record].nonzero().flatten().tolist()
        if hb.any():
            bi = (kidx - o_b).clamp(0, 1)
            self.bar_hp = self.bar_hp - torch.zeros(n, 2, device=dv).scatter_add(1, bi, (dmg * mult) * hb)
        if hs.any():
            si = (kidx - o_s).clamp(0, 1)
            sd = torch.zeros(n, 2, device=dv).scatter_add(1, si, (dmg * mult) * hs)
            gs = self.shield[:, GUARDS]
            news = (gs - sd).clamp(min=0)
            broke = (gs > 0) & (news <= 0)
            self.shield[:, GUARDS] = news
            self.shield_idle[:, GUARDS] = torch.where(sd > 0, torch.zeros_like(sd), self.shield_idle[:, GUARDS])
            if ev is not None:
                ev['shield_break'] = [GUARDS[k] for k in broke[self.record].nonzero().flatten().tolist()]
        if ha.any():
            ai = (kidx - o_a).clamp(0, 5)
            ad = torch.zeros(n, 6, device=dv).scatter_add(1, ai, dmg * ha)
            self.hp = self.hp - ad
            dmg_dealt += torch.zeros(n, 6, device=dv).scatter_add(1, self.b_owner, dmg * ha)
            lh = torch.full((n, 6), -1, dtype=torch.long, device=dv)
            lh = torch.cat([lh, torch.zeros(n, 1, dtype=torch.long, device=dv)], 1)
            lh = lh.scatter(1, torch.where(ha, ai, torch.full_like(ai, 6)), self.b_owner)[:, :6]
            self.last_hit = torch.where(lh >= 0, lh, self.last_hit)
            self.shield_idle = torch.where(self.is_g & (ad > 0), torch.zeros_like(self.shield_idle), self.shield_idle)
        if ev is not None:
            r = self.record
            kinds = ['wall'] + ['crate'] * C + ['barrier'] * 2 + ['shield'] * 2 + ['agent'] * 6
            for b in hit[r].nonzero().flatten().tolist():
                ev['hit'].append((self.b_pos[r, b].tolist(), kinds[int(kidx[r, b])], int(self.b_team[r, b]),
                                  'SBG'[int(self.b_role[r, b])]))
        self.b_alive = al & ~hit & (self.b_left > 0)

    # ---------- 描画用 ----------
    def frame(self, plans=('front', 'front')):
        """record で指定した試合の今の様子を render2 と同じ形で返す"""
        i = self.record
        ag = []
        for s in range(6):
            r = SLOT_ROLE[s]
            ag.append({'pos': self.pos[i, s].tolist(), 'face': float(self.face[i, s]),
                       'hp': max(float(self.hp[i, s]), 0) / G.ROLE[r]['hp'], 'alive': bool(self.alive[i, s]),
                       'respawn': float(self.respawn[i, s]), 'deaths': int(self.deaths[i, s]), 'kills': int(self.kills[i, s]),
                       'ammo': int(self.ammo[i, s]), 'mag': G.ROLE[r]['mag'], 'reload': bool(self.reload_t[i, s] > 0),
                       'shield': float(self.shield[i, s]) / G.ROLE['G']['shield'] if r == 'G' else 0,
                       'shield_up': bool(self.shield_up[i, s]), 'dash': bool(self.dash_t[i, s] > 0), 'role': r,
                       'team': SLOT_TEAM[s], 'seen': bool(self.vis[i, 1 - SLOT_TEAM[s], s])})
        bl = [{'pos': self.b_pos[i, b].tolist(), 'trail': self.b_trail[i, b].tolist(), 'team': int(self.b_team[i, b]),
               'role': 'SBG'[int(self.b_role[i, b])]} for b in self.b_alive[i].nonzero().flatten().tolist()]
        evs = []
        if self.ev is not None:
            for j in self.ev['fire']:
                evs.append(('fire', j))
            for h in self.ev['hit']:
                evs.append(('hit', np.array(h[0]), h[1], h[2], h[3]))
            for (j, by, pp) in self.ev['kill']:
                evs.append(('kill', j, by, np.array(pp)))
                self._feed.append((int(self.t[i]), by, j))
            for k in self.ev['crate_break']:
                evs.append(('crate_break', k))
            for j in self.ev['spawn']:
                evs.append(('spawn', j))
            for (j, k) in self.ev['heal']:
                evs.append(('heal', j, k))
        return {'t': float(self.t[i]) * G.DT, 'agents': ag, 'bullets': bl,
                'crates': (self.crate_hp[i].clamp(min=0) / G.CRATE_HP).tolist(),
                'barriers': [{'rect': self.bar_rect[i, k].tolist(), 'hp': float(self.bar_hp[i, k]) / G.BARRIER_HP, 'team': k}
                             for k in range(2) if self.bar_t[i, k] > 0 and self.bar_hp[i, k] > 0],
                'packs': (self.pack_t[i] <= 0).tolist(), 'gauge': self.gauge[i].tolist(), 'owner': int(self.owner[i]),
                'events': evs, 'plans': list(plans), 'feed': list(self._feed[-4:])}

    _feed = []


def random_actions(env, gen=None):
    n, dv = env.n, env.dev
    ang_ = torch.rand(n, 6, device=dv) * 2 * math.pi
    return {'move': torch.stack([ang_.cos(), ang_.sin()], -1) * (torch.rand(n, 6, 1, device=dv) > 0.2),
            'aim': torch.rand(n, 6, device=dv) * 2 * math.pi - math.pi,
            'fire': torch.rand(n, 6, device=dv) < 0.5, 'ability': torch.rand(n, 6, device=dv) < 0.02,
            'shield': torch.rand(n, 6, device=dv) < 0.5, 'reload': torch.rand(n, 6, device=dv) < 0.01}


if __name__ == '__main__':
    import time
    for N in (256, 2048, 8192):
        env = VecArena(N, 'cuda')
        torch.cuda.synchronize()
        t0 = time.time()
        steps = 200
        done = 0
        for _ in range(steps):
            info = env.step(random_actions(env))
            done += int(info['newly_done'].sum())
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(f'N={N}: {N * steps / dt:,.0f} 手/秒（試合×ステップ）  終わった試合 {done}  撃破 {int(env.kills.sum())}  '
              f'弾 {int(env.b_alive.sum())}  箱 {int((env.crate_hp <= 0).sum())} 壊れ')
