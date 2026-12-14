"""光弾アリーナ v2 ― ゲーム本体（1 試合ぶん、描画なし）。

設計の芯
  - 地図は左右対称（x=8 で鏡写し）。中央に 4 方向の扉を持つ占拠部屋。北は見通しの長い通路（射手の場所）、
    南は曲がりくねった細道（突撃の回り込み路）。その間に壊せる箱のある広場。
  - 視界: チームの誰かから見えている敵だけが分かる（壁・箱・防壁で遮られる）。見えない敵は撃てない
  - 弾は飛ぶ（避けられる）。弾倉とリロードがある
  - 復活までの時間は倒されるたびに延びる（2 秒＋1.5 秒×倒された回数、最大 12 秒）
  - 勝ち: 部屋の中央の円に自分のチームだけがいるとゲージが進み 100 で勝ち。120 秒で時間切れ
"""
import math
from dataclasses import dataclass, field

import numpy as np

DT = 0.05
T_MAX = int(120 / DT)
MW, MH = 16.0, 10.0
ZONE = np.array([8.0, 5.0])
ZONE_R = 1.0
ZONE_UNLOCK = 5.0
CAP_RATE = 100 / 11.0          # 単独占拠 11 秒で勝ち
R_AGENT = 0.28
ROLES = ['S', 'B', 'G']
NAME = {'S': '射手', 'B': '突撃', 'G': '盾'}

ROLE = {
    # 体力, 速さ, 旋回(rad/s), 武器
    'S': dict(hp=110, speed=2.1, turn=7.0, mag=5, reload=1.7, interval=0.55, pellets=1, spread=0.012,
              bullet_speed=24.0, bullet_range=13.0, dmg=48, ability_cd=5.0),
    'B': dict(hp=145, speed=2.6, turn=7.0, mag=3, reload=2.0, interval=0.9, pellets=6, spread=0.24,
              bullet_speed=13.0, bullet_range=3.5, dmg=11, ability_cd=8.0),
    'G': dict(hp=210, speed=2.15, turn=3.2, mag=8, reload=1.6, interval=0.33, pellets=1, spread=0.06,
              bullet_speed=15.0, bullet_range=7.0, dmg=11, ability_cd=13.0,
              shield=320, shield_regen=30, shield_delay=1.5, shield_arc=math.radians(62), shield_speed=1.45),
}
CRATE_HP = 90
BARRIER_HP = 260
BARRIER_TIME = 7.0
PACK_HEAL = 70
PACK_RESPAWN = 15.0


def mirror_rect(r):
    x0, y0, x1, y1 = r
    return (MW - x1, y0, MW - x0, y1)


def build_map():
    """壁（高い・壊れない）と箱（壊れる）。左半分だけ書いて鏡写しにする。"""
    half_walls = [
        # 中央の部屋（x 6..10, y 3..7）の左半分。扉: 西 y4.3..5.7、北 x7.3..8.7、南 x7.3..8.7
        (5.85, 3.0, 6.15, 4.3), (5.85, 5.7, 6.15, 7.0),
        (5.85, 6.85, 7.3, 7.15), (5.85, 2.85, 7.3, 3.15),
        # 部屋の中の柱（扉から中を見通せないように）
        (6.9, 4.65, 7.25, 5.35),
        # 北の通路と広場の仕切り（すき間 x3.2..4.2）
        (1.6, 7.45, 3.2, 7.75), (4.2, 7.45, 5.85, 7.75),
        # 北の通路の中の小さな壁（射手の陣取り場所）
        (4.6, 8.75, 5.1, 9.25),
        # 南の細道と広場の仕切り（すき間 x2.2..3.0）
        (3.0, 2.25, 5.85, 2.55), (1.6, 2.25, 2.2, 2.55),
        # 南の細道のジグザグ
        (3.9, 0.0, 4.2, 1.35), (5.1, 0.95, 5.4, 2.25), (6.4, 0.0, 6.7, 1.4),
        # 自陣の前の壁（出口は上下）
        (1.55, 3.9, 1.85, 6.1),
    ]
    walls = []
    for r in half_walls:
        walls.append(r)
        walls.append(mirror_rect(r))
    # 外周
    walls += [(-0.3, -0.3, MW + 0.3, 0.0), (-0.3, MH, MW + 0.3, MH + 0.3), (-0.3, 0, 0, MH), (MW, 0, MW + 0.3, MH)]
    # 北の通路の中央の仕切り（両チーム共通、部屋の真上）
    walls.append((7.5, 7.9, 8.5, 8.2))
    walls.append((7.6, 1.2, 8.4, 1.5))   # 南の細道の中央の壁
    half_crates = [(3.0, 5.0), (4.6, 4.0), (4.6, 6.0), (2.9, 8.6), (2.7, 1.2)]
    crates = []
    for c in half_crates:
        crates.append(c)
        crates.append((MW - c[0], c[1]))
    packs = [(8.0, 9.25), (8.0, 0.65)]
    spawns = {0: [(0.7, 4.3), (0.7, 5.0), (0.7, 5.7)], 1: [(MW - 0.7, 4.3), (MW - 0.7, 5.0), (MW - 0.7, 5.7)]}
    return walls, crates, packs, spawns


def seg_aabb(p0, p1, r, pad=0.0):
    """線分 p0→p1 が矩形に当たる最初の t（0..1）。当たらなければ None。"""
    x0, y0, x1, y1 = r[0] - pad, r[1] - pad, r[2] + pad, r[3] + pad
    d = (p1[0] - p0[0], p1[1] - p0[1])
    tmin, tmax = 0.0, 1.0
    for a, lo, hi in ((0, x0, x1), (1, y0, y1)):
        if abs(d[a]) < 1e-12:
            if p0[a] < lo or p0[a] > hi:
                return None
        else:
            t1, t2 = (lo - p0[a]) / d[a], (hi - p0[a]) / d[a]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin, tmax = max(tmin, t1), min(tmax, t2)
            if tmin > tmax:
                return None
    return tmin


def seg_circle(p0, p1, c, r):
    d = p1 - p0
    f = p0 - c
    a = d @ d
    if a < 1e-12:
        return 0.0 if f @ f <= r * r else None
    b = 2 * f @ d
    cc = f @ f - r * r
    disc = b * b - 4 * a * cc
    if disc < 0:
        return None
    s = math.sqrt(disc)
    t = (-b - s) / (2 * a)
    if 0 <= t <= 1:
        return t
    if cc <= 0:
        return 0.0
    return None


def ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Agent:
    team: int
    role: str
    slot: int
    pos: np.ndarray = None
    face: float = 0.0
    hp: float = 0.0
    alive: bool = True
    respawn: float = 0.0
    deaths: int = 0
    kills: int = 0
    ammo: int = 0
    reload_t: float = 0.0
    fire_t: float = 0.0
    ability_t: float = 0.0
    shield: float = 0.0
    shield_up: bool = False
    shield_idle: float = 0.0
    dash_t: float = 0.0
    dash_dir: np.ndarray = None
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    last_hit_by: int = -1

    @property
    def R(self):
        return ROLE[self.role]


class Game:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.walls, crates, self.packs, self.spawns = build_map()
        self.crates = [{'pos': np.array(c, float), 'hp': CRATE_HP, 'h': 0.32} for c in crates]
        self.pack_t = [0.0 for _ in self.packs]      # 0 なら取れる
        self.barriers = []                            # {'rect', 'hp', 't', 'team'}
        self.bullets = []
        self.agents = [Agent(t, r, i) for t in (0, 1) for i, r in enumerate(ROLES)]
        for a in self.agents:
            self.spawn(a)
        self.t = 0
        self.gauge = [0.0, 0.0]
        self.owner = -1
        self.events = []           # このステップの出来事（描画・記録用）
        self.feed = []             # 撃破の記録
        self.winner = None

    # ---------- 地形 ----------
    def blockers(self, include_crates=True, include_barriers=True):
        rs = list(self.walls)
        if include_crates:
            rs += [(c['pos'][0] - c['h'], c['pos'][1] - c['h'], c['pos'][0] + c['h'], c['pos'][1] + c['h'])
                   for c in self.crates if c['hp'] > 0]
        if include_barriers:
            rs += [b['rect'] for b in self.barriers]
        return rs

    def los(self, p0, p1):
        for r in self.blockers():
            t = seg_aabb(p0, p1, r)
            if t is not None and t < 0.999:
                return False
        return True

    def spawn(self, a):
        a.pos = np.array(self.spawns[a.team][a.slot], float)
        a.face = 0.0 if a.team == 0 else math.pi
        a.hp = a.R['hp']
        a.alive = True
        a.ammo = a.R['mag']
        a.reload_t = 0.0
        a.fire_t = 0.0
        a.shield = a.R.get('shield', 0)
        a.shield_up = False
        a.dash_t = 0.0

    # ---------- 視界 ----------
    def sees(self, a, b):
        if not (a.alive and b.alive):
            return False
        d = b.pos - a.pos
        dist = np.linalg.norm(d)
        if dist > 11.0:
            return False
        if dist > 2.2 and abs(ang(math.atan2(d[1], d[0]) - a.face)) > math.radians(75):
            return False
        return self.los(a.pos, b.pos)

    def team_vision(self):
        """vis[t][j] = チーム t の誰かが敵 j を見ているか"""
        vis = [[False] * 6, [False] * 6]
        self.seen_by = [[[] for _ in range(6)], [[] for _ in range(6)]]
        for i, a in enumerate(self.agents):
            for j, b in enumerate(self.agents):
                if a.team != b.team and self.sees(a, b):
                    vis[a.team][j] = True
                    self.seen_by[a.team][j].append(i)
        self.vis = vis
        return vis

    # ---------- 1 ステップ ----------
    def step(self, actions):
        """actions[i] = dict(move=(x,y) 単位以内, aim=角度, fire=bool, ability=bool, shield=bool, reload=bool)"""
        self.events = []
        dt = DT
        for i, a in enumerate(self.agents):
            if not a.alive:
                a.respawn -= dt
                if a.respawn <= 0:
                    self.spawn(a)
                    self.events.append(('spawn', i))
                continue
            act = actions[i]
            R = a.R
            # 向き
            want = act.get('aim', a.face)
            a.face = a.face + max(-R['turn'] * dt, min(R['turn'] * dt, ang(want - a.face)))
            # 盾
            if a.role == 'G':
                a.shield_up = bool(act.get('shield', False)) and a.shield > 0
                a.shield_idle += dt
                if a.shield_idle > R['shield_delay']:
                    a.shield = min(R['shield'], a.shield + R['shield_regen'] * dt)
            # 特技
            a.ability_t = max(0.0, a.ability_t - dt)
            if act.get('ability') and a.ability_t <= 0:
                self.use_ability(i, a, act)
            # 移動
            mv = np.array(act.get('move', (0, 0)), float)
            n = np.linalg.norm(mv)
            if n > 1:
                mv /= n
            speed = R['speed']
            if a.role == 'G' and a.shield_up:
                speed = R['shield_speed']
            if a.reload_t > 0:
                speed *= 0.85
            vel = mv * speed
            if a.dash_t > 0:
                a.dash_t -= dt
                vel = a.dash_dir * (9.0 if a.role == 'S' else 8.0)
            a.vel = vel
            self.move(a, vel * dt)
            # 射撃・リロード
            a.fire_t = max(0.0, a.fire_t - dt)
            if a.reload_t > 0:
                a.reload_t -= dt
                if a.reload_t <= 0:
                    a.ammo = R['mag']
            elif act.get('reload') and a.ammo < R['mag']:
                a.reload_t = R['reload']
                self.events.append(('reload', i))
            elif act.get('fire') and a.fire_t <= 0 and a.ammo > 0 and not (a.role == 'G' and a.shield_up):
                self.fire(i, a)
                if a.ammo == 0:
                    a.reload_t = R['reload']
                    self.events.append(('reload', i))
        self.separate()
        self.step_bullets(dt)
        # 防壁の寿命
        for b in self.barriers:
            b['t'] -= dt
        self.barriers = [b for b in self.barriers if b['t'] > 0 and b['hp'] > 0]
        # 回復
        for k, p in enumerate(self.packs):
            if self.pack_t[k] > 0:
                self.pack_t[k] -= dt
                continue
            for i, a in enumerate(self.agents):
                if a.alive and a.hp < a.R['hp'] and np.linalg.norm(a.pos - p) < 0.5:
                    a.hp = min(a.R['hp'], a.hp + PACK_HEAL)
                    self.pack_t[k] = PACK_RESPAWN
                    self.events.append(('heal', i, k))
                    break
        # 占拠
        self.t += 1
        inz = [any(a.alive and np.linalg.norm(a.pos - ZONE) < ZONE_R for a in self.agents if a.team == k) for k in (0, 1)]
        self.owner = -1
        if self.t * DT >= ZONE_UNLOCK:
            if inz[0] != inz[1]:
                self.owner = 0 if inz[0] else 1
                self.gauge[self.owner] = min(100.0, self.gauge[self.owner] + CAP_RATE * DT)
            elif inz[0] and inz[1]:
                self.owner = 2   # 取り合い中
        self.team_vision()
        if max(self.gauge) >= 100:
            self.winner = int(np.argmax(self.gauge))
        elif self.t >= T_MAX:
            self.winner = 0 if self.gauge[0] > self.gauge[1] else (1 if self.gauge[1] > self.gauge[0] else -1)
        return self.winner

    def use_ability(self, i, a, act):
        R = a.R
        if a.role in ('S', 'B'):
            d = np.array(act.get('dash_dir', (math.cos(a.face), math.sin(a.face))), float)
            n = np.linalg.norm(d)
            if n < 1e-6:
                return
            a.dash_dir = d / n
            a.dash_t = 0.22 if a.role == 'S' else 0.38
            a.ability_t = R['ability_cd']
            self.events.append(('dash', i))
        else:   # 盾: 向いている方向 0.9m 先に防壁
            c = a.pos + 0.9 * np.array([math.cos(a.face), math.sin(a.face)])
            horiz = abs(math.cos(a.face)) > abs(math.sin(a.face))
            hw, hh = (0.12, 0.7) if horiz else (0.7, 0.12)
            rect = (c[0] - hw, c[1] - hh, c[0] + hw, c[1] + hh)
            for r in self.walls:
                if seg_aabb(c, c, r, 0.05) is not None:
                    return
            self.barriers.append({'rect': rect, 'hp': BARRIER_HP, 't': BARRIER_TIME, 'team': a.team})
            a.ability_t = R['ability_cd']
            self.events.append(('barrier', i))

    def move(self, a, delta):
        # 2 回に分けて動かし、壁・箱・防壁から押し出す
        for _ in range(2):
            a.pos = a.pos + delta / 2
            for r in self.blockers():
                cx = min(max(a.pos[0], r[0]), r[2])
                cy = min(max(a.pos[1], r[1]), r[3])
                dx, dy = a.pos[0] - cx, a.pos[1] - cy
                d2 = dx * dx + dy * dy
                if d2 < R_AGENT * R_AGENT:
                    if d2 > 1e-12:
                        d = math.sqrt(d2)
                        a.pos = a.pos + np.array([dx, dy]) / d * (R_AGENT - d)
                    else:   # 中心が矩形の中: 一番近い辺へ
                        opts = [(a.pos[0] - r[0], (-1, 0)), (r[2] - a.pos[0], (1, 0)),
                                (a.pos[1] - r[1], (0, -1)), (r[3] - a.pos[1], (0, 1))]
                        dist, n = min(opts)
                        a.pos = a.pos + np.array(n) * (dist + R_AGENT)

    def separate(self):
        live = [a for a in self.agents if a.alive]
        for x in range(len(live)):
            for y in range(x + 1, len(live)):
                a, b = live[x], live[y]
                d = b.pos - a.pos
                n = np.linalg.norm(d)
                if 1e-9 < n < 2 * R_AGENT:
                    push = d / n * (2 * R_AGENT - n) / 2
                    a.pos -= push
                    b.pos += push

    def fire(self, i, a):
        R = a.R
        a.ammo -= 1
        a.fire_t = R['interval']
        if a.role == 'G':
            a.shield_idle = 0.0
        muzzle = a.pos + 0.35 * np.array([math.cos(a.face), math.sin(a.face)])
        for k in range(R['pellets']):
            th = a.face + self.rng.normal(0, R['spread']) if R['pellets'] == 1 else \
                a.face + R['spread'] * (k / (R['pellets'] - 1) - 0.5) * 2 + self.rng.normal(0, 0.03)
            v = R['bullet_speed'] * np.array([math.cos(th), math.sin(th)])
            self.bullets.append({'pos': muzzle.copy(), 'vel': v, 'owner': i, 'team': a.team, 'dmg': R['dmg'],
                                 'left': R['bullet_range'], 'role': a.role, 'trail': muzzle.copy()})
        self.events.append(('fire', i))

    def step_bullets(self, dt):
        keep = []
        for b in self.bullets:
            p0 = b['pos']
            step = b['vel'] * dt
            p1 = p0 + step
            hit_t, hit = 1.0, None
            for r in self.walls:
                t = seg_aabb(p0, p1, r)
                if t is not None and t < hit_t:
                    hit_t, hit = t, ('wall', None)
            for k, c in enumerate(self.crates):
                if c['hp'] <= 0:
                    continue
                r = (c['pos'][0] - c['h'], c['pos'][1] - c['h'], c['pos'][0] + c['h'], c['pos'][1] + c['h'])
                t = seg_aabb(p0, p1, r)
                if t is not None and t < hit_t:
                    hit_t, hit = t, ('crate', k)
            for k, br in enumerate(self.barriers):
                if br['team'] == b['team']:
                    continue
                t = seg_aabb(p0, p1, br['rect'])
                if t is not None and t < hit_t:
                    hit_t, hit = t, ('barrier', k)
            for j, a in enumerate(self.agents):
                if not a.alive or a.team == b['team']:
                    continue
                if a.role == 'G' and a.shield_up and a.shield > 0:   # 盾の板（前方の弧）
                    t = seg_circle(p0, p1, a.pos, 0.5)
                    if t is not None and t < hit_t:
                        hp_pt = p0 + step * t
                        th = math.atan2(hp_pt[1] - a.pos[1], hp_pt[0] - a.pos[0])
                        if abs(ang(th - a.face)) < a.R['shield_arc']:
                            hit_t, hit = t, ('shield', j)
                            continue
                t = seg_circle(p0, p1, a.pos, R_AGENT)
                if t is not None and t < hit_t:
                    hit_t, hit = t, ('agent', j)
            p_hit = p0 + step * hit_t
            b['trail'] = p0.copy()
            b['pos'] = p_hit
            b['left'] -= np.linalg.norm(step) * hit_t
            if hit is None:
                if b['left'] > 0:
                    keep.append(b)
                else:
                    self.events.append(('fizzle', p_hit.copy(), b['team']))
                continue
            kind, k = hit
            dmg = b['dmg']
            if b['role'] == 'B' and kind in ('shield', 'barrier', 'crate'):
                dmg *= 2.0
            if kind == 'crate':
                c = self.crates[k]
                c['hp'] -= dmg
                if c['hp'] <= 0:
                    self.events.append(('crate_break', k))
            elif kind == 'barrier':
                self.barriers[k]['hp'] -= dmg
            elif kind == 'shield':
                a = self.agents[k]
                a.shield = max(0.0, a.shield - dmg)
                a.shield_idle = 0.0
                if a.shield <= 0:
                    a.shield_up = False
                    self.events.append(('shield_break', k))
            elif kind == 'agent':
                a = self.agents[k]
                a.hp -= dmg
                a.last_hit_by = b['owner']
                if a.role == 'G':
                    a.shield_idle = 0.0
                if a.hp <= 0:
                    self.kill(k, b['owner'])
            self.events.append(('hit', p_hit.copy(), kind, b['team'], b['role']))
        self.bullets = keep

    def kill(self, j, by):
        a = self.agents[j]
        a.alive = False
        a.deaths += 1
        a.respawn = min(12.0, 2.0 + 1.5 * (a.deaths - 1))
        self.agents[by].kills += 1
        self.feed.append((self.t, by, j))
        self.events.append(('kill', j, by, a.pos.copy()))
