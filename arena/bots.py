"""光弾アリーナ v2 ― 手書きの作戦（ルールベースの選手）。

道探し: 0.25m の格子で、目的地までの距離の地図（ダイクストラ）を作って下っていく（箱が壊れたら作り直す）。
チームの作戦（試合中に入れ替わる）:
  正面   盾が西の扉から部屋へ、射手は広場の箱の陰から扉を見張る、突撃は盾の後ろ
  分散   射手は北の通路の陣地、突撃は南の細道から回り込み、盾は正面
  北集中 盾と射手が北の通路から北の扉へ、突撃は南から
役割ごとの動き:
  射手  見えている敵を先読みして撃つ。近寄られたら横に転がって下がる。リロードは見えない場所で
  突撃  射手を優先して狙う。盾の正面は避けて横に回る。間合い 2.5〜5m で突進
  盾    部屋の中心を取りに行き、一番危ない敵（射手）に盾を向ける。近くの敵には盾を下ろして撃つ。防壁を置く
"""
import heapq
import math

import numpy as np

import game as G

CELL = 0.25
NX, NY = int(G.MW / CELL), int(G.MH / CELL)


def mx(p, team):
    """チーム 0 から見た座標を、そのチームの座標に直す（鏡写し）"""
    return np.array([p[0], p[1]]) if team == 0 else np.array([G.MW - p[0], p[1]])


def mxv(v, team):
    """向き（ベクトル）の鏡写し"""
    return np.array([v[0], v[1]]) if team == 0 else np.array([-v[0], v[1]])


WP = {   # チーム 0 から見た場所
    'zone': (8.0, 5.0), 'door_w': (5.4, 5.0), 'in_w': (6.5, 5.6),
    'perch_mid': (3.55, 5.55), 'perch_n': (5.4, 8.45), 'n_lane': (6.6, 8.7), 'n_door': (7.0, 7.55),
    's_gap': (2.6, 1.9), 's_mid': (4.6, 1.75), 's_end': (7.0, 2.0), 's_door': (7.6, 2.6),
    'retreat': (1.2, 5.0),
}
PLANS = {
    'front': {'S': ['perch_mid'], 'B': ['door_w', 'in_w', 'zone'], 'G': ['door_w', 'in_w', 'zone']},
    'split': {'S': ['n_lane', 'perch_n'], 'B': ['s_gap', 's_mid', 's_end', 's_door', 'zone'], 'G': ['door_w', 'in_w', 'zone']},
    'north': {'S': ['n_lane', 'perch_n'], 'B': ['s_gap', 's_mid', 's_end', 's_door', 'zone'],
              'G': ['n_lane', 'n_door', 'zone']},
}
PLAN_JA = {'front': '正面突破', 'split': '三方向に分散', 'north': '北から攻める'}


class Nav:
    def __init__(self, game):
        self.g = game
        self.version = -1
        self.cache = {}
        self.rebuild()

    def rebuild(self):
        occ = np.zeros((NX, NY), bool)
        xs = (np.arange(NX) + 0.5) * CELL
        ys = (np.arange(NY) + 0.5) * CELL
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        pad = G.R_AGENT + 0.01
        for r in self.g.blockers(include_barriers=False):
            dx = np.maximum(np.maximum(r[0] - X, X - r[2]), 0)
            dy = np.maximum(np.maximum(r[1] - Y, Y - r[3]), 0)
            occ |= dx * dx + dy * dy < pad * pad
        self.occ = occ
        self.cache = {}
        self.version = sum(c['hp'] > 0 for c in self.g.crates)

    def check(self):
        v = sum(c['hp'] > 0 for c in self.g.crates)
        if v != self.version:
            self.rebuild()

    def cell(self, p):
        return (min(NX - 1, max(0, int(p[0] / CELL))), min(NY - 1, max(0, int(p[1] / CELL))))

    def field(self, goal):
        gc = self.cell(goal)
        if self.occ[gc]:   # 目的地が塞がっていたら近くの空きへ
            best = None
            for r in range(1, 6):
                for dx in range(-r, r + 1):
                    for dy in range(-r, r + 1):
                        c = (gc[0] + dx, gc[1] + dy)
                        if 0 <= c[0] < NX and 0 <= c[1] < NY and not self.occ[c]:
                            best = c
                            break
                    if best:
                        break
                if best:
                    break
            gc = best or gc
        if gc in self.cache:
            return self.cache[gc]
        dist = np.full((NX, NY), np.inf)
        dist[gc] = 0
        pq = [(0.0, gc)]
        nb = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        occ = self.occ
        while pq:
            d, (x, y) = heapq.heappop(pq)
            if d > dist[x, y]:
                continue
            for dx, dy, w in nb:
                u, v = x + dx, y + dy
                if 0 <= u < NX and 0 <= v < NY and not occ[u, v]:
                    if dx and dy and (occ[x + dx, y] or occ[x, y + dy]):
                        continue
                    nd = d + w
                    if nd < dist[u, v]:
                        dist[u, v] = nd
                        heapq.heappush(pq, (nd, (u, v)))
        self.cache[gc] = dist
        return dist

    def path_dist(self, p, goal):
        return self.field(goal)[self.cell(p)] * CELL

    def direction(self, p, goal):
        """p から goal へ向かう方向（距離の地図を数マス先まで下り、見通せる一番先を目指す）"""
        if np.linalg.norm(goal - p) < 0.15:
            return np.zeros(2)
        dist = self.field(goal)
        c = self.cell(p)
        if not np.isfinite(dist[c]):   # 塞がった判定の場所にいる → 近くの通れる場所のうち一番近道になる所へ
            best, bv = None, np.inf
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    u, v = c[0] + dx, c[1] + dy
                    if 0 <= u < NX and 0 <= v < NY and np.isfinite(dist[u, v]):
                        val = dist[u, v] + math.hypot(dx, dy)
                        if val < bv:
                            best, bv = (u, v), val
            if best is None:
                d = goal - p
                return d / (np.linalg.norm(d) + 1e-9)
            c = best
            q = np.array([(c[0] + 0.5) * CELL, (c[1] + 0.5) * CELL])
            if np.linalg.norm(q - p) > 0.12:
                d = q - p
                return d / (np.linalg.norm(d) + 1e-9)
        pts = []
        cur = c
        for _ in range(10):
            best, bd = None, dist[cur]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    u, v = cur[0] + dx, cur[1] + dy
                    if (dx or dy) and 0 <= u < NX and 0 <= v < NY and dist[u, v] < bd:
                        best, bd = (u, v), dist[u, v]
            if best is None:
                break
            cur = best
            pts.append(np.array([(cur[0] + 0.5) * CELL, (cur[1] + 0.5) * CELL]))
            if bd == 0:
                break
        if not pts:
            d = goal - p
            return d / (np.linalg.norm(d) + 1e-9)
        tgt = pts[0]
        for q in pts[1:]:
            if self.clear(p, q):
                tgt = q
            else:
                break
        if dist[self.cell(goal)] == 0 and self.clear(p, goal) and np.linalg.norm(goal - p) < len(pts) * CELL + 0.3:
            tgt = goal
        d = tgt - p
        return d / (np.linalg.norm(d) + 1e-9)

    def clear(self, p, q):
        for r in self.g.blockers(include_barriers=False):
            if G.seg_aabb(p, q, r, G.R_AGENT * 0.9) is not None:
                return False
        return True


class TeamBrain:
    def __init__(self, team, rng, style=None):
        self.team = team
        self.rng = rng
        self.plan = style or rng.choice(list(PLANS))
        self.plan_t = 0.0
        self.stage = {r: 0 for r in G.ROLES}
        self.memory = {}       # 敵 index -> (pos, 時刻)
        self.strafe = {r: 1 for r in G.ROLES}

    def repick(self):
        self.plan = self.rng.choice([p for p in PLANS if p != self.plan])
        self.stage = {r: 0 for r in G.ROLES}


class Bots:
    def __init__(self, game, seed=0, styles=(None, None)):
        self.g = game
        self.nav = Nav(game)
        self.rng = np.random.default_rng(seed + 1000)
        self.brains = [TeamBrain(0, self.rng, styles[0]), TeamBrain(1, self.rng, styles[1])]

    def act(self):
        g = self.g
        self.nav.check()
        now = g.t * G.DT
        acts = []
        for b in self.brains:
            for j, e in enumerate(g.agents):
                if e.team != b.team and g.vis[b.team][j]:
                    b.memory[j] = (e.pos.copy(), now)
            for j in list(b.memory):
                if now - b.memory[j][1] > 4.0 or not g.agents[j].alive:
                    b.memory.pop(j)
            b.plan_t += G.DT
            alive = [a for a in g.agents if a.team == b.team and a.alive]
            if b.plan_t > 22 or (not alive and b.plan_t > 5):
                b.repick()
                b.plan_t = 0
        for i, a in enumerate(g.agents):
            if not a.alive:
                acts.append({})
                continue
            acts.append(self.act_one(i, a, now))
        return acts

    # ---------- 共通 ----------
    def enemies_in_sight(self, a):
        g = self.g
        out = []
        for j, e in enumerate(g.agents):
            if e.team != a.team and e.alive and g.vis[a.team][j] and g.los(a.pos, e.pos):
                out.append((j, e, float(np.linalg.norm(e.pos - a.pos))))
        return out

    def lead_aim(self, a, e):
        R = a.R
        d = np.linalg.norm(e.pos - a.pos)
        tof = d / R['bullet_speed']
        p = e.pos + e.vel * tof * 0.8
        return math.atan2(p[1] - a.pos[1], p[0] - a.pos[0])

    def goto(self, a, p):
        return self.nav.direction(a.pos, np.asarray(p, float))

    def cover_spot(self, a, threat):
        """threat から見えない、近くの場所"""
        best, bd = None, 1e9
        for _ in range(24):
            q = a.pos + self.rng.uniform(-2.2, 2.2, 2)
            if not (0.4 < q[0] < G.MW - 0.4 and 0.4 < q[1] < G.MH - 0.4):
                continue
            if self.nav.occ[self.nav.cell(q)]:
                continue
            if self.g.los(threat, q):
                continue
            d = self.nav.path_dist(a.pos, q)
            if d < bd:
                best, bd = q, d
        return best

    def need_heal(self, a):
        if a.hp > 0.4 * a.R['hp']:
            return None
        best, bd = None, 7.0
        for k, p in enumerate(self.g.packs):
            if self.g.pack_t[k] <= 0:
                d = self.nav.path_dist(a.pos, np.array(p))
                if d < bd:
                    best, bd = np.array(p), d
        return best

    def route_point(self, a, brain):
        route = PLANS[brain.plan][a.role]
        st = min(brain.stage[a.role], len(route) - 1)
        p = mx(WP[route[st]], a.team)
        if np.linalg.norm(a.pos - p) < 0.7 and st < len(route) - 1:
            brain.stage[a.role] = st + 1
            p = mx(WP[route[st + 1]], a.team)
        return p

    def act_one(self, i, a, now):
        g = self.g
        brain = self.brains[a.team]
        R = a.R
        act = {'move': (0, 0), 'aim': a.face, 'fire': False}
        seen = self.enemies_in_sight(a)
        zone = G.ZONE
        enemy_owns = g.owner == 1 - a.team
        desperate = g.gauge[1 - a.team] > 65 or enemy_owns
        heal = self.need_heal(a)
        # 狙う相手
        tgt = None
        if seen:
            if a.role == 'B':
                key = lambda x: x[2] - (2.5 if x[1].role == 'S' else 0) + (1.5 if x[1].role == 'G' and x[1].shield_up else 0)
            elif a.role == 'G':
                key = lambda x: x[2] - (3.0 if x[1].role == 'S' else 0) - (4.0 if x[1].role == 'B' and x[2] < 3.0 else 0)
            else:
                key = lambda x: x[2] - (3.0 if x[1].role == 'B' and x[2] < 6 else 0) + x[1].hp / 100
            tgt = min(seen, key=key)
        # ---------- 射手 ----------
        if a.role == 'S':
            if tgt is not None:
                j, e, d = tgt
                act['aim'] = self.lead_aim(a, e)
                ok = abs(G.ang(act['aim'] - a.face)) < 0.06
                act['fire'] = ok and d < R['bullet_range'] * 0.9 and a.reload_t <= 0
                away = (a.pos - e.pos) / (d + 1e-9)
                perp = np.array([-away[1], away[0]]) * brain.strafe['S']
                if self.rng.random() < 0.02:
                    brain.strafe['S'] *= -1
                if d < 3.6:
                    act['move'] = away * 0.7 + perp * 0.7
                    act['ability'] = e.role == 'B' and d < 3.0
                    act['dash_dir'] = (away + perp) / 1.4
                elif a.reload_t > 0 or a.ammo == 0:
                    c = self.cover_spot(a, e.pos)
                    act['move'] = self.goto(a, c) if c is not None else away
                else:
                    act['move'] = perp * 0.55
            else:
                if heal is not None:
                    act['move'] = self.goto(a, heal)
                elif desperate:
                    act['move'] = self.goto(a, zone + mxv((-1.0, 0.6), a.team))
                else:
                    act['move'] = self.goto(a, self.route_point(a, brain))
                look = self.look_target(a, brain)
                act['aim'] = math.atan2(look[1] - a.pos[1], look[0] - a.pos[0])
                act['reload'] = a.ammo < R['mag']
        # ---------- 突撃 ----------
        elif a.role == 'B':
            if tgt is not None and (tgt[2] < 7.0 or tgt[1].role == 'S'):
                j, e, d = tgt
                goal = e.pos
                if e.role == 'G' and e.shield_up:
                    to_me = math.atan2(a.pos[1] - e.pos[1], a.pos[0] - e.pos[0])
                    if abs(G.ang(to_me - e.face)) < math.radians(80) and d < 4.5:
                        side = 1 if G.ang(to_me - e.face) > 0 else -1
                        th = e.face + side * 2.2
                        goal = e.pos + 1.4 * np.array([math.cos(th), math.sin(th)])
                act['move'] = self.goto(a, goal)
                act['aim'] = self.lead_aim(a, e)
                act['fire'] = d < 3.3 and abs(G.ang(act['aim'] - a.face)) < 0.25
                if 2.4 < d < 5.5 and g.los(a.pos, e.pos) and not (e.role == 'G' and e.shield_up):
                    act['ability'] = True
                    act['dash_dir'] = (e.pos - a.pos) / d
                if a.ammo == 0 and d > 4:
                    act['reload'] = True
            else:
                hunt = None
                for j, (p, t) in brain.memory.items():
                    if np.linalg.norm(p - a.pos) < 6:
                        hunt = p
                if heal is not None:
                    act['move'] = self.goto(a, heal)
                elif desperate:
                    act['move'] = self.goto(a, zone)
                elif hunt is not None:
                    act['move'] = self.goto(a, hunt)
                else:
                    act['move'] = self.goto(a, self.route_point(a, brain))
                mvv = np.array(act['move'])
                if np.linalg.norm(mvv) > 0.1:
                    act['aim'] = math.atan2(mvv[1], mvv[0])
                act['reload'] = a.ammo < R['mag']
        # ---------- 盾 ----------
        else:
            goal = self.route_point(a, brain) if np.linalg.norm(a.pos - zone) > 1.2 else zone + 0.3 * mxv((-1, 0), a.team)
            if desperate:
                goal = zone
            if heal is not None and np.linalg.norm(a.pos - zone) > 2:
                goal = heal
            if tgt is not None:
                j, e, d = tgt
                act['aim'] = math.atan2(e.pos[1] - a.pos[1], e.pos[0] - a.pos[0])
                close_threat = d < 3.0 or (e.role == 'B' and d < 4.0)
                act['shield'] = (not close_threat) and a.shield > 50
                if close_threat or a.shield < 50:
                    act['fire'] = abs(G.ang(act['aim'] - a.face)) < 0.15 and d < 6.5
                    act['aim'] = self.lead_aim(a, e)
                if e.role == 'S' and d > 4.0 and np.linalg.norm(a.pos - zone) < 1.6:
                    act['ability'] = True
                act['move'] = self.goto(a, goal) * (0.6 if act['shield'] else 1.0)
            else:
                act['move'] = self.goto(a, goal)
                look = self.look_target(a, brain)
                act['aim'] = math.atan2(look[1] - a.pos[1], look[0] - a.pos[0])
                act['reload'] = a.ammo < R['mag']
        m = np.array(act['move'], float)
        act['move'] = tuple(m)
        return act

    def look_target(self, a, brain):
        if brain.memory:
            p = min(brain.memory.values(), key=lambda x: np.linalg.norm(x[0] - a.pos))[0]
            return p
        mv = a.vel
        if np.linalg.norm(mv) > 0.3:
            return a.pos + mv
        return G.ZONE if np.linalg.norm(a.pos - G.ZONE) > 1.5 else mx((12, 5), a.team)


def play(seed=0, styles=(None, None), record=True):
    g = G.Game(seed)
    bots = Bots(g, seed, styles)
    g.team_vision()
    frames = []
    while g.winner is None:
        acts = bots.act()
        g.step(acts)
        if record:
            frames.append(snapshot(g, bots))
    return g, frames


def snapshot(g, bots):
    return {
        't': g.t * G.DT,
        'agents': [{'pos': a.pos.tolist(), 'face': a.face, 'hp': max(a.hp, 0) / a.R['hp'], 'alive': a.alive,
                    'respawn': a.respawn, 'deaths': a.deaths, 'kills': a.kills, 'ammo': a.ammo, 'mag': a.R['mag'],
                    'reload': a.reload_t > 0, 'shield': a.shield / a.R.get('shield', 1) if a.role == 'G' else 0,
                    'shield_up': a.shield_up, 'dash': a.dash_t > 0, 'role': a.role, 'team': a.team,
                    'seen': bool(g.vis[1 - a.team][i])} for i, a in enumerate(g.agents)],
        'bullets': [{'pos': b['pos'].tolist(), 'trail': b['trail'].tolist(), 'team': b['team'], 'role': b['role']}
                    for b in g.bullets],
        'crates': [c['hp'] / G.CRATE_HP for c in g.crates],
        'barriers': [{'rect': list(b['rect']), 'hp': b['hp'] / G.BARRIER_HP, 'team': b['team']} for b in g.barriers],
        'packs': [t <= 0 for t in g.pack_t],
        'gauge': list(g.gauge), 'owner': g.owner,
        'events': [e for e in g.events if e[0] in ('fire', 'hit', 'kill', 'crate_break', 'shield_break', 'barrier', 'heal', 'dash', 'spawn')],
        'plans': [b.plan for b in bots.brains],
        'feed': list(g.feed[-4:]),
    }


if __name__ == '__main__':
    import time
    t0 = time.time()
    res = []
    for s in range(16):
        g, _ = play(s, record=False)
        res.append((g.winner, g.t * G.DT, [a.kills for a in g.agents], [round(x) for x in g.gauge]))
        print(s, res[-1], flush=True)
    w = [r[0] for r in res]
    print('青', w.count(0), 'オレンジ', w.count(1), '引き分け', w.count(-1), '平均', np.mean([r[1] for r in res]).round(1), '秒',
          f'{time.time() - t0:.0f}s')
    K = np.array([r[2] for r in res])
    print('役割ごとの撃破（平均）', dict(zip(['青射手', '青突撃', '青盾', '橙射手', '橙突撃', '橙盾'], K.mean(0).round(2))))
