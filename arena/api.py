"""光弾アリーナ 共通の土台（全手法がこれだけを通してゲームとやりとりする）。

■ 選手（手法）の作り方
  entries/<名前>/policy.py に次のクラスを置く:

    class Policy:
        def __init__(self, n, device): ...          # n 試合ぶんを同時に動かす
        def reset(self, mask): ...                   # mask (n,) bool: 新しく始まった試合（記憶を消す）
        def act(self, obs): ...                      # obs → 操作（下の形）。torch.no_grad で呼ばれる

  見え方・操作はすべて「自分のチームが青（左側）」として渡される（オレンジ側のときは左右を鏡写しにして渡し、
  操作も鏡写しで戻す）。だから 1 つの手法がどちら側でもそのまま戦える。

■ obs（observe() が返す辞書、全部 torch テンソル、n 試合ぶん）
  self      (n,3,17)  自分のチームの 3 人（並びは 射手・突撃・盾）
            [x/16, y/10, cos向き, sin向き, vx/3, vy/3, 体力割合, 生きている, 復活まで/12, 弾/弾倉, リロード中,
             撃てる, 特技までの秒/13, 盾の耐久割合, 盾を上げている, 突進中, 倒された回数/5]
  enemy     (n,3,16)  敵 3 人（同じ並び）。今見えている敵だけ現在の情報が入る
            [今見えている, 生きている, 復活まで/12, 最後に見た x/16, 最後に見た y/10, 見てからの秒/5（未発見は 1）,
             x/16, y/10, cos向き, sin向き, vx/3, vy/3, 体力割合, 盾の耐久割合, 盾を上げている, リロード中]
             ※「今見えている」が 0 のときは x 以降は 0。生死と復活までの秒は公開情報（撃破の記録が出るため）
  bullets   (n,24,6)  味方の誰かから 6m 以内の弾（近い順、足りない分は 0）[x/16, y/10, vx/24, vy/24, 敵の弾, ある]
  crates    (n,10)    箱の耐久割合（位置は api.CRATES、固定）
  barriers  (n,2,6)   [自分のチームの防壁か, 中心x/16, 中心y/10, 横長か, 耐久割合, 残り秒/7]（0 番=自分、1 番=相手）
  packs     (n,2)     回復が取れるか（位置は api.PACKS）
  glob      (n,10)    [自分のゲージ/100, 相手のゲージ/100, 自分が占拠中, 相手が占拠中, 取り合い中, 空き,
                       経過時間/120, 占拠が始まったか, 自分の撃破数/20, 相手の撃破数/20]

■ 操作（act() が返す辞書。3 人ぶん。自分が青として考えた座標・角度で）
  move     (n,3,2)  移動の向きと強さ（長さ 1 まで）
  aim      (n,3)    向きたい角度（rad。旋回の速さには上限がある）
  fire, ability, shield, reload  (n,3) bool
  dash_dir (n,3,2)  任意。射手・突撃の特技（転がり・突進）の方向。なければ移動の向き（止まっていれば正面）

■ 考える時間の上限（大会）
  64 試合ぶんの act() 1 回が平均 50 ミリ秒以内（研究室の RTX 6000 Ada 1 枚で測る）。
"""
import math
import os
import time

import numpy as np
import torch

import game as G
import venv as V

HERE = os.path.dirname(os.path.abspath(__file__))
_w, _c, _p, _s = G.build_map()
WALLS = np.array(_w, np.float32)
CRATES = np.array(_c, np.float32)
PACKS = np.array(_p, np.float32)
ZONE = np.array(G.ZONE, np.float32)
MW, MH = G.MW, G.MH
ROLES = ['S', 'B', 'G']
ROLE = G.ROLE


# ---------- 鏡写し ----------
def _mx(x, team):
    return x if team == 0 else MW - x


def _mvx(vx, team):
    return vx if team == 0 else -vx


def _mang(a, team):
    return a if team == 0 else V.angwrap(math.pi - a)


# ---------- 観測 ----------
@torch.no_grad()
def observe(env, team):
    n, dv = env.n, env.dev
    mine = slice(0, 3) if team == 0 else slice(3, 6)
    theirs = slice(3, 6) if team == 0 else slice(0, 3)
    p = env.p
    # 自分
    pos, vel, face = env.pos[:, mine], env.vel[:, mine], env.face[:, mine]
    fm = _mang(face, team)
    rmine = list(range(6))[mine]
    self_ = torch.stack([
        _mx(pos[..., 0], team) / MW, pos[..., 1] / MH, fm.cos(), fm.sin(), _mvx(vel[..., 0], team) / 3, vel[..., 1] / 3,
        env.hp[:, mine].clamp(min=0) / p['hp'][mine], env.alive[:, mine].float(), env.respawn[:, mine] / 12,
        env.ammo[:, mine] / p['mag'][mine], (env.reload_t[:, mine] > 0).float(), (env.fire_t[:, mine] <= 0).float(),
        env.ability_t[:, mine] / 13, env.shield[:, mine] / ROLE['G']['shield'], env.shield_up[:, mine].float(),
        (env.dash_t[:, mine] > 0).float(), env.deaths[:, mine].float() / 5], -1)
    # 敵
    vis = env.vis[:, team, theirs]
    ls = env.last_seen[:, team, theirs]
    age = env.seen_age[:, team, theirs]
    known = age < 98
    epos, evel, eface = env.pos[:, theirs], env.vel[:, theirs], env.face[:, theirs]
    efm = _mang(eface, team)
    vf = vis.float()
    enemy = torch.stack([
        vf, env.alive[:, theirs].float(), env.respawn[:, theirs] / 12,
        torch.where(known, _mx(ls[..., 0], team) / MW, torch.zeros_like(age)), torch.where(known, ls[..., 1] / MH, torch.zeros_like(age)),
        torch.where(known, (age / 5).clamp(max=1), torch.ones_like(age)),
        vf * _mx(epos[..., 0], team) / MW, vf * epos[..., 1] / MH, vf * efm.cos(), vf * efm.sin(),
        vf * _mvx(evel[..., 0], team) / 3, vf * evel[..., 1] / 3,
        vf * env.hp[:, theirs].clamp(min=0) / p['hp'][theirs], vf * env.shield[:, theirs] / ROLE['G']['shield'],
        vf * env.shield_up[:, theirs].float(), vf * (env.reload_t[:, theirs] > 0).float()], -1)
    # 弾（味方の誰かから 6m 以内、近い順 24 個）
    K = 24
    bp = env.b_pos
    d = (bp[:, :, None] - pos[:, None]).norm(dim=-1)                 # (n,B,3)
    d = torch.where(env.alive[:, mine][:, None], d, torch.full_like(d, 99.0)).amin(-1)
    d = torch.where(env.b_alive & (d < 6.0), d, torch.full_like(d, 1e9))
    dk, ik = d.topk(K, dim=1, largest=False)
    ok = dk < 1e8
    g = lambda x: x.gather(1, ik[..., None].expand(-1, -1, x.shape[-1])) if x.dim() == 3 else x.gather(1, ik)
    bpos, bvel, bteam = g(env.b_pos), g(env.b_vel), g(env.b_team)
    okf = ok.float()
    bullets = torch.stack([okf * _mx(bpos[..., 0], team) / MW, okf * bpos[..., 1] / MH,
                           okf * _mvx(bvel[..., 0], team) / 24, okf * bvel[..., 1] / 24,
                           okf * (bteam != team).float(), okf], -1)
    # 地形の変化
    crates = (env.crate_hp.clamp(min=0) / G.CRATE_HP)
    if team == 1:   # 箱は鏡写しの対になる番号へ並べ替え（偶数=左, 奇数=右 の対）
        perm = torch.tensor([i ^ 1 for i in range(env.C)], device=dv)
        crates = crates[:, perm]
    bo = [team, 1 - team]
    bars = []
    for k in bo:
        r = env.bar_rect[:, k]
        on = ((env.bar_t[:, k] > 0) & (env.bar_hp[:, k] > 0)).float()
        cx = _mx((r[:, 0] + r[:, 2]) / 2, team)
        cy = (r[:, 1] + r[:, 3]) / 2
        horiz = ((r[:, 2] - r[:, 0]) < (r[:, 3] - r[:, 1])).float()
        bars.append(torch.stack([on * float(k == team), on * cx / MW, on * cy / MH, on * horiz,
                                 on * env.bar_hp[:, k] / G.BARRIER_HP, on * env.bar_t[:, k] / G.BARRIER_TIME], -1))
    barriers = torch.stack(bars, 1)
    packs = (env.pack_t <= 0).float()
    ow = env.owner
    t = env.t.float() * G.DT
    glob = torch.stack([env.gauge[:, team] / 100, env.gauge[:, 1 - team] / 100, (ow == team).float(), (ow == 1 - team).float(),
                        (ow == 2).float(), (ow == -1).float(), t / 120, (t >= G.ZONE_UNLOCK).float(),
                        env.kills[:, mine].sum(1).float() / 20, env.kills[:, theirs].sum(1).float() / 20], -1)
    return {'self': self_, 'enemy': enemy, 'bullets': bullets, 'crates': crates, 'barriers': barriers,
            'packs': packs, 'glob': glob, 'team': team}


def to_env_actions(a, team, n, dv):
    """チーム目線の操作 → 環境の 6 人ぶん（片方のチームの 3 人の所だけ埋める）"""
    mv = a['move'].float()
    mv = torch.stack([_mvx(mv[..., 0], team), mv[..., 1]], -1)
    aim = _mang(a['aim'].float(), team)
    out = {'move': mv, 'aim': aim}
    for k in ('fire', 'ability', 'shield', 'reload'):
        out[k] = a[k].bool()
    dd = a.get('dash_dir')
    if dd is not None:
        out['dash_dir'] = torch.stack([_mvx(dd[..., 0].float(), team), dd[..., 1].float()], -1)
    return out


def merge(a0, a1, env):
    """2 チームの操作をまとめる"""
    out = {}
    for k in ('move', 'aim', 'fire', 'ability', 'shield', 'reload'):
        out[k] = torch.cat([a0[k], a1[k]], 1)
    if 'dash_dir' in a0 or 'dash_dir' in a1:
        def dd(a, team):
            if 'dash_dir' in a:
                return a['dash_dir']
            mv = a['move']
            n_ = mv.norm(dim=-1, keepdim=True)
            sl = slice(0, 3) if team == 0 else slice(3, 6)
            fv = torch.stack([env.face[:, sl].cos(), env.face[:, sl].sin()], -1)
            return torch.where(n_ > 0.2, mv / n_.clamp(min=1e-9), fv)
        out['dash_dir'] = torch.cat([dd(a0, 0), dd(a1, 1)], 1)
    return out


# ---------- 道探し（格子 0.25m、全点間の距離を前計算。箱はあるものとして扱う） ----------
class Nav:
    CELL = 0.25
    NX, NY = int(MW / 0.25), int(MH / 0.25)

    def __init__(self, device='cuda'):
        path = os.path.join(HERE, 'cache', 'nav_allpairs.npz')
        if os.path.exists(path):
            z = np.load(path)
            D, occ = z['D'], z['occ']
        else:
            D, occ = self._build()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez_compressed(path, D=D, occ=occ)
        self.dev = torch.device(device)
        self.D = torch.tensor(D, dtype=torch.float16, device=self.dev)        # (cells, cells) 単位 m、通れない=60000
        self.occ = torch.tensor(occ, device=self.dev)
        nb = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        self.nb = torch.tensor(nb, device=self.dev)

    def _build(self):
        import heapq
        NX, NY, C = self.NX, self.NY, self.CELL
        xs = (np.arange(NX) + 0.5) * C
        ys = (np.arange(NY) + 0.5) * C
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        occ = np.zeros((NX, NY), bool)
        rects = [tuple(r) for r in WALLS] + [(c[0] - 0.32, c[1] - 0.32, c[0] + 0.32, c[1] + 0.32) for c in CRATES]
        pad = 0.20   # 道探し用の余白（実際の半径 0.28 より小さくして狭い扉も通す。ぶつかりは押し出しで解決）
        for r in rects:
            dx = np.maximum(np.maximum(r[0] - X, X - r[2]), 0)
            dy = np.maximum(np.maximum(r[1] - Y, Y - r[3]), 0)
            occ |= dx * dx + dy * dy < pad * pad
        N = NX * NY
        D = np.full((N, N), 60000.0, np.float32)
        nb = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        for s in range(N):
            sx, sy = divmod(s, NY)
            if occ[sx, sy]:
                continue
            dist = np.full((NX, NY), np.inf)
            dist[sx, sy] = 0
            pq = [(0.0, sx, sy)]
            while pq:
                d, x, y = heapq.heappop(pq)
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
                            heapq.heappush(pq, (nd, u, v))
            row = dist.reshape(-1) * C
            D[s] = np.where(np.isfinite(row), row, 60000.0)
        return D.astype(np.float16), occ

    def cell(self, p):
        cx = (p[..., 0] / self.CELL).long().clamp(0, self.NX - 1)
        cy = (p[..., 1] / self.CELL).long().clamp(0, self.NY - 1)
        return cx, cy

    def free_cell(self, cx, cy):
        """塞がった格子なら、近くの通れる格子に寄せる"""
        bad = self.occ[cx, cy]
        if not bad.any():
            return cx, cy
        best_x, best_y, best_d = cx, cy, torch.full(cx.shape, 1e9, device=self.dev)
        for r in (1, 2):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    ux, uy = (cx + dx).clamp(0, self.NX - 1), (cy + dy).clamp(0, self.NY - 1)
                    ok = ~self.occ[ux, uy]
                    dd = torch.full(cx.shape, float(dx * dx + dy * dy), device=self.dev)
                    better = bad & ok & (dd < best_d)
                    best_x = torch.where(better, ux, best_x)
                    best_y = torch.where(better, uy, best_y)
                    best_d = torch.where(better, dd, best_d)
        return best_x, best_y

    def dist(self, p, q):
        """p から q までの道のりの長さ (m)。形 (...,2)"""
        ax, ay = self.free_cell(*self.cell(p))
        bx, by = self.free_cell(*self.cell(q))
        return self.D[ax * self.NY + ay, bx * self.NY + by].float()

    def direction(self, p, q):
        """p から q へ進む向き（単位ベクトル）。q が近く見通せるなら直接"""
        ax, ay = self.free_cell(*self.cell(p))
        bx, by = self.free_cell(*self.cell(q))
        gi = bx * self.NY + by
        best = self.D[ax * self.NY + ay, gi].float()
        bnx, bny = ax, ay
        for k in range(8):
            ux = (ax + self.nb[k, 0]).clamp(0, self.NX - 1)
            uy = (ay + self.nb[k, 1]).clamp(0, self.NY - 1)
            dd = self.D[ux * self.NY + uy, gi].float()
            better = dd < best - 1e-3
            best = torch.where(better, dd, best)
            bnx = torch.where(better, ux, bnx)
            bny = torch.where(better, uy, bny)
        tgt = torch.stack([(bnx.float() + 0.5) * self.CELL, (bny.float() + 0.5) * self.CELL], -1)
        same = (ax == bx) & (ay == by)
        tgt = torch.where(same[..., None], q, tgt)
        d = tgt - p
        return d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)


# ---------- 対戦 ----------
@torch.no_grad()
def play(pol_a, pol_b, n, device='cuda', seed=0, swap=False, max_steps=None, record=None, timing=False):
    """pol_a（青）対 pol_b（オレンジ）を n 試合同時に 1 回ずつ。swap=True なら a がオレンジ。
    返り値: dict(a_win, b_win, draw, ms_a, ms_b, frames)"""
    env = V.VecArena(n, device, seed=seed, record=record)
    blue, orange = (pol_b, pol_a) if swap else (pol_a, pol_b)
    blue.reset(torch.ones(n, dtype=torch.bool, device=env.dev))
    orange.reset(torch.ones(n, dtype=torch.bool, device=env.dev))
    finished = torch.zeros(n, dtype=torch.bool, device=env.dev)
    result = torch.full((n,), -2, dtype=torch.long, device=env.dev)
    tb, to, steps = 0.0, 0.0, 0
    frames = []
    while not finished.all():
        o0, o1 = observe(env, 0), observe(env, 1)
        if timing:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        a0 = to_env_actions(blue.act(o0), 0, n, env.dev)
        if timing:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        a1 = to_env_actions(orange.act(o1), 1, n, env.dev)
        if timing:
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        tb += t1 - t0
        to += t2 - t1
        info = env.step(merge(a0, a1, env), auto_reset=False)
        newly = info['newly_done'] & ~finished
        result = torch.where(newly, info['winner'], result)
        finished |= newly
        steps += 1
        if record is not None and not bool(finished[record]) or (record is not None and bool(newly[record])):
            frames.append(env.frame())
        if max_steps and steps >= max_steps:
            break
    a_team = 1 if swap else 0
    return {'a_win': int((result == a_team).sum()), 'b_win': int((result == 1 - a_team).sum()), 'draw': int((result == -1).sum()),
            'ms_a': 1000 * (to if swap else tb) / steps, 'ms_b': 1000 * (tb if swap else to) / steps, 'frames': frames,
            'steps': steps}


def load_entry(name, n, device='cuda'):
    """entries/<name>/policy.py の Policy を読み込む"""
    import importlib.util
    path = os.path.join(HERE, 'entries', name, 'policy.py')
    spec = importlib.util.spec_from_file_location(f'entry_{name}', path)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, os.path.dirname(path))
    spec.loader.exec_module(mod)
    sys.path.pop(0)
    return mod.Policy(n, device)


# ---------- 基準ボット（全員が使える練習相手・物差し） ----------
class BaselineBot:
    """単純な作戦: 全員で部屋へ向かう。見えている敵を先読みして撃つ。盾は敵が見えたら上げ、近い敵には下ろして撃つ。"""
    name = 'baseline'

    def __init__(self, n, device='cuda', nav=None):
        self.n, self.dev = n, torch.device(device)
        self.nav = nav or Nav(device)
        z = torch.tensor(ZONE, device=self.dev)
        self.goals = torch.stack([z + torch.tensor([-1.6, 0.8], device=self.dev),     # 射手は少し手前
                                  z + torch.tensor([0.0, -0.2], device=self.dev), z])

    def reset(self, mask):
        pass

    def act(self, obs):
        s, e = obs['self'], obs['enemy']
        n = s.shape[0]
        pos = s[..., :2] * torch.tensor([MW, MH], device=self.dev)
        face = torch.atan2(s[..., 3], s[..., 2])
        vis = e[..., 0] > 0.5
        epos = e[..., 6:8] * torch.tensor([MW, MH], device=self.dev)
        evel = e[..., 10:12] * 3
        d = (epos[:, None] - pos[:, :, None]).norm(dim=-1)                       # (n,3 自分,3 敵)
        d = torch.where(vis[:, None], d, torch.full_like(d, 99.0))
        dmin, k = d.min(-1)
        tp = epos.gather(1, k[..., None].expand(-1, -1, 2))
        tv = evel.gather(1, k[..., None].expand(-1, -1, 2))
        spd = torch.tensor([ROLE[r]['bullet_speed'] for r in ROLES], device=self.dev)
        rng = torch.tensor([ROLE[r]['bullet_range'] for r in ROLES], device=self.dev)
        lead = tp + tv * (dmin / spd)[..., None] * 0.8
        aim_t = torch.atan2(lead[..., 1] - pos[..., 1], lead[..., 0] - pos[..., 0])
        has = dmin < 98
        goal = self.goals.expand(n, 3, 2)
        mv = self.nav.direction(pos, goal)
        near_goal = (goal - pos).norm(dim=-1) < 0.4
        mv = torch.where(near_goal[..., None], torch.zeros_like(mv), mv)
        mv_ang = torch.atan2(mv[..., 1], mv[..., 0])
        aim = torch.where(has, aim_t, torch.where(near_goal, torch.zeros_like(mv_ang), mv_ang))
        aim_err = V.angwrap(aim - face).abs()
        fire = has & (aim_err < 0.15) & (dmin < rng * 0.95)
        guard_close = has[:, 2] & (dmin[:, 2] < 3.0)
        shield = torch.zeros(n, 3, dtype=torch.bool, device=self.dev)
        shield[:, 2] = has[:, 2] & ~guard_close
        fire[:, 2] = fire[:, 2] & ~shield[:, 2]
        reload = (~has) & (s[..., 9] < 0.99)
        ability = torch.zeros(n, 3, dtype=torch.bool, device=self.dev)
        return {'move': mv, 'aim': aim, 'fire': fire, 'ability': ability, 'shield': shield, 'reload': reload}


class RandomBot:
    name = 'random'

    def __init__(self, n, device='cuda'):
        self.n, self.dev = n, torch.device(device)

    def reset(self, mask):
        pass

    def act(self, obs):
        n, dv = self.n, self.dev
        a = torch.rand(n, 3, device=dv) * 2 * math.pi
        return {'move': torch.stack([a.cos(), a.sin()], -1), 'aim': torch.rand(n, 3, device=dv) * 6.28 - 3.14,
                'fire': torch.rand(n, 3, device=dv) < 0.5, 'ability': torch.rand(n, 3, device=dv) < 0.02,
                'shield': torch.rand(n, 3, device=dv) < 0.5, 'reload': torch.zeros(n, 3, dtype=torch.bool, device=dv)}


if __name__ == '__main__':
    t0 = time.time()
    nav = Nav('cuda')
    print(f'道探しの準備 {time.time() - t0:.0f}s')
    n = 64
    bb, rb = BaselineBot(n, nav=nav), RandomBot(n)
    for name, (a, b) in {'基準 対 でたらめ': (bb, rb), '基準 対 基準': (bb, BaselineBot(n, nav=nav))}.items():
        r1 = play(a, b, n, seed=1, timing=True)
        r2 = play(a, b, n, seed=2, swap=True, timing=True)
        print(name, '青側', r1['a_win'], r1['b_win'], r1['draw'], '／オレンジ側', r2['a_win'], r2['b_win'], r2['draw'],
              f"考える時間 {r1['ms_a']:.1f}ms  {r1['steps']} 手")
