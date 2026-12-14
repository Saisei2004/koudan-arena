"""手書きの作戦（先読みの中で両チームを動かす係・実際に動かす係を兼ねる）。

作戦（plan）は 1 人ずつ「目的地の番号 goal」と「構え stance（0=陣取り、1=攻め）」の組。
CUDA グラフに記録できるよう、GPU→CPU の問い合わせをしない作りにしてある。
"""
import math

import numpy as np
import torch

from sim import G, angwrap

MW, MH = G.MW, G.MH

# チーム 0（左）から見た目的地
WAYPOINTS = [
    ('zone', 8.0, 5.0), ('in_w', 6.5, 5.6), ('door_w', 5.3, 5.0), ('perch_mid', 3.55, 5.55),
    ('perch_n', 5.4, 8.45), ('n_door', 7.0, 7.5), ('in_n', 7.7, 6.3), ('s_door', 7.0, 2.45),
    ('in_s', 7.7, 3.7), ('s_mid', 4.6, 1.75), ('pack_n', 8.0, 9.25), ('pack_s', 8.0, 0.65),
    ('retreat', 1.2, 5.0), ('e_door_w', 10.7, 5.0), ('e_flank_s', 9.3, 2.1), ('e_flank_n', 9.0, 7.5),
    ('in_e', 9.4, 4.4), ('box_cover', 4.0, 4.0),
]
WP_INDEX = {w[0]: i for i, w in enumerate(WAYPOINTS)}
NW = len(WAYPOINTS)
CELL = 0.25
NX, NY = int(MW / CELL), int(MH / CELL)

PREF_LO = [4.5, 0.0, 1.8]     # 射手・突撃・盾の好きな間合い
PREF_HI = [9.5, 1.8, 4.5]


class Brain:
    # 作戦の細かい切り替え（調整用）
    BAR = False       # 盾の防壁（自分の道をふさぐので既定は使わない）
    DASH = True       # 突撃の突進
    DODGE = True      # 射手の転がり
    STRAFE = 0.8      # 目的地の周りの横歩きの強さ
    FLEE = False       # 射手が近寄られたら下がる
    SHIELD_D = 2.6    # 盾を上げる距離（陣取り）
    SHIELD_DP = 4.0   # 盾を上げる距離（攻め）
    REPEL = 1.2       # 味方どうし離れる強さ
    BAR_GOAL = 1.0    # 防壁は持ち場からこの距離以内でだけ置く
    HPW = 3.0         # 狙う敵を選ぶとき、体力の少なさをどれだけ重く見るか（距離 m 換算）
    TOLK = 1.0        # 撃つときの狙いのずれの許し幅（倍率）
    LEADK = 0.0       # 先読み撃ちの倍率（相手の速度×飛行時間にかける）
    BSLOW = 1.0       # 突撃が敵を見ていない間の足の倍率（味方と足並みをそろえる）
    LEASH = 4.0       # 攻めでも、持ち場からこれ以上離れた敵は追わない

    def __init__(self, nav, dev):
        self.dev = dev
        self.nav = nav
        D = nav.D                                     # (cells, cells) fp16
        occ = nav.occ.cpu().numpy()
        # 塞がった格子 → 一番近い通れる格子
        free = np.argwhere(~occ)
        fx, fy = np.meshgrid(np.arange(NX), np.arange(NY), indexing='ij')
        d2 = (fx[..., None] - free[None, None, :, 0]) ** 2 + (fy[..., None] - free[None, None, :, 1]) ** 2
        near = free[d2.reshape(NX * NY, -1).argmin(1)]
        self.freecell = torch.tensor(near[:, 0] * NY + near[:, 1], device=dev).long()          # (cells,)
        # 8 近傍の格子番号（端は自分）
        nb = []
        for dx, dy in [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]:
            ux = np.clip(fx + dx, 0, NX - 1)
            uy = np.clip(fy + dy, 0, NY - 1)
            nb.append((ux * NY + uy).reshape(-1))
        self.nb = torch.tensor(np.stack(nb, 1), device=dev).long()                          # (cells,8)
        cx = (np.arange(NX * NY) // NY + 0.5) * CELL
        cy = (np.arange(NX * NY) % NY + 0.5) * CELL
        self.center = torch.tensor(np.stack([cx, cy], 1), dtype=torch.float32, device=dev)  # (cells,2)
        # 目的地（チームごと、鏡写し）
        wp = np.array([[w[1], w[2]] for w in WAYPOINTS], np.float32)
        wp1 = wp.copy()
        wp1[:, 0] = MW - wp1[:, 0]
        self.wp = torch.tensor(np.stack([wp, wp1]), device=dev)                            # (2,NW,2)
        # 目的地ごとの流れ場（各格子で進む向き）
        wcell = self.cell_of(self.wp.reshape(-1, 2))                                         # (2NW,)
        self.wcell = wcell.reshape(2, NW)
        Dg = D[:, wcell].float()                                                             # (cells,2NW)
        self.dist_to = Dg.T.reshape(2, NW, NX * NY).contiguous()                            # 道のり
        fld = self._fields(occ, self.wp.cpu().numpy())                                        # (2,NW,cells,2)
        self.field = torch.tensor(fld, dtype=torch.float32, device=dev)
        self.D = D
        P = lambda k: torch.tensor([G.ROLE[r][k] for r in 'SBG'], dtype=torch.float32, device=dev)
        self.bspeed, self.brange = P('bullet_speed'), P('bullet_range')
        self.mag = P('mag')
        self.hpmax = P('hp')
        self.bs = torch.tensor([1.0, self.BSLOW, 1.0], device=dev)[None, :, None]
        self.pref_lo = torch.tensor(PREF_LO, device=dev)
        self.pref_hi = torch.tensor(PREF_HI, device=dev)
        self.role = torch.arange(3, device=dev)
        self.zone = torch.tensor(G.ZONE, dtype=torch.float32, device=dev)
        self.packs = torch.tensor([[8.0, 9.25], [8.0, 0.65]], device=dev)
        z = self.zone
        bg = torch.stack([z + torch.tensor([-1.6, 0.8], device=dev), z + torch.tensor([0.0, -0.2], device=dev), z])
        bg1 = bg.clone()
        bg1[:, 0] = MW - bg1[:, 0]
        self.base_goals = torch.stack([bg, bg1])

    def _fields(self, occ, wp):
        """壁から離れた道を好む流れ場（目的地ごとのダイクストラ）。初回だけ計算してファイルに残す"""
        import heapq
        import os
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fields.npz')
        if os.path.exists(path):
            z = np.load(path)
            if z['wp'].shape == wp.shape and np.allclose(z['wp'], wp) and 'occ' in z and np.array_equal(z['occ'], occ):
                return z['f']
        walls, crates, _, _ = G.build_map()
        rects = [tuple(r) for r in walls] + [(c[0] - 0.32, c[1] - 0.32, c[0] + 0.32, c[1] + 0.32) for c in crates]
        xs = (np.arange(NX) + 0.5) * CELL
        ys = (np.arange(NY) + 0.5) * CELL
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        clr = np.full((NX, NY), 9.0)
        for r in rects:
            dx = np.maximum(np.maximum(r[0] - X, X - r[2]), 0)
            dy = np.maximum(np.maximum(r[1] - Y, Y - r[3]), 0)
            clr = np.minimum(clr, np.sqrt(dx * dx + dy * dy))
        pen = 1.0 + 2.5 * np.clip(0.75 - clr, 0, None) / 0.75                             # 壁の近くは割高
        nbs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        out = np.zeros((2, len(wp[0]), NX * NY, 2), np.float32)
        for tm in range(2):
            for wi, (gx, gy) in enumerate(wp[tm]):
                sx, sy = int(gx / CELL), int(gy / CELL)
                c = int(self.freecell[sx * NY + sy])
                sx, sy = divmod(c, NY)
                dist = np.full((NX, NY), np.inf)
                dist[sx, sy] = 0
                pq = [(0.0, sx, sy)]
                while pq:
                    d, x, y = heapq.heappop(pq)
                    if d > dist[x, y]:
                        continue
                    for dx, dy, w in nbs:
                        u, v = x + dx, y + dy
                        if 0 <= u < NX and 0 <= v < NY and not occ[u, v]:
                            if dx and dy and (occ[x + dx, y] or occ[x, y + dy]):
                                continue
                            nd = d + w * 0.5 * (pen[x, y] + pen[u, v])
                            if nd < dist[u, v]:
                                dist[u, v] = nd
                                heapq.heappush(pq, (nd, u, v))
                # 各格子で一番下る近傍への向き
                for x in range(NX):
                    for y in range(NY):
                        if occ[x, y] or not np.isfinite(dist[x, y]):
                            continue
                        best, bv = dist[x, y], (0.0, 0.0)
                        for dx, dy, w in nbs:
                            u, v = x + dx, y + dy
                            if 0 <= u < NX and 0 <= v < NY and dist[u, v] < best - 1e-6:
                                if dx and dy and (occ[x + dx, y] or occ[x, y + dy]):
                                    continue
                                best, bv = dist[u, v], (dx / w, dy / w)
                        out[tm, wi, x * NY + y] = bv
        # 塞がった格子は近くの通れる格子の向きを使う
        fc = self.freecell.cpu().numpy()
        out = out[:, :, fc]
        np.savez_compressed(path, f=out, wp=wp, occ=occ)
        return out

    def cell_of(self, p):
        cx = (p[..., 0] / CELL).long().clamp(0, NX - 1)
        cy = (p[..., 1] / CELL).long().clamp(0, NY - 1)
        return self.freecell[cx * NY + cy]

    def to_goal(self, pos, team, goal):
        """目的地へ進む向き (N,3,2)。目的地の格子に入ったら直接"""
        c = self.cell_of(pos)
        f = self.field[team]                                                                 # (NW,cells,2)
        v = f[goal, c]
        gp = self.wp[team][goal]
        d = gp - pos
        dn = d.norm(dim=-1, keepdim=True)
        direct = d / dn.clamp(min=1e-6) * (dn / 0.3).clamp(max=1)
        close = (dn < 0.45) | (v.norm(dim=-1, keepdim=True) < 0.5)
        return torch.where(close, direct, v), dn.squeeze(-1)

    def toward(self, pos, q):
        """pos から q（任意の点）へ進む向き。8 近傍で道のりが一番縮む格子へ"""
        a = self.cell_of(pos)
        b = self.cell_of(q)
        nbc = self.nb[a]                                                                     # (...,8)
        dd = self.D[nbc, b[..., None].expand_as(nbc)].float()
        here = self.D[a, b].float()
        best, bi = dd.min(-1)
        u = nbc.gather(-1, bi[..., None]).squeeze(-1)
        v = self.center[u] - pos
        v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        d = q - pos
        direct = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        use_direct = (a == b) | ~(best < here - 1e-3)
        return torch.where(use_direct[..., None], direct, v)

    def act(self, S, team, goal, stance, mods=None):
        """S（シミュレーターの状態、環境の座標）で team の 3 人の操作を返す（環境の座標）。
        goal, stance: (N,3)。返り値は 3 人ぶんの dict"""
        sl = slice(0, 3) if team == 0 else slice(3, 6)
        es = slice(3, 6) if team == 0 else slice(0, 3)
        n = S['pos'].shape[0]
        pos, face, alive = S['pos'][:, sl], S['face'][:, sl], S['alive'][:, sl]
        epos, evel, ealive = S['pos'][:, es], S['vel'][:, es], S['alive'][:, es]
        ehp = S['hp'][:, es] / self.hpmax
        vis = S['vis'][:, team, es] & ealive                                                 # (N,3)
        los = S['los'][:, sl][:, :, es]                                                      # (N,3,3)
        dvec = epos[:, None] - pos[:, :, None]                                               # (N,3,3,2)
        d = dvec.norm(dim=-1)
        score = d + self.HPW * ehp[:, None] + (~los).float() * 4.0 + (~vis[:, None]).float() * 999.0
        score = score + (d > 11.0).float() * 50.0
        sc, k = score.min(-1)                                                                # (N,3)
        has = sc < 900
        g = lambda x: x.gather(1, k[..., None].expand(-1, -1, 2))
        tp, tv = g(epos), g(evel)
        td = d.gather(-1, k[..., None]).squeeze(-1)
        tlos = los.gather(-1, k[..., None]).squeeze(-1)
        lead = tp + tv * (self.LEADK * td / self.bspeed)[..., None]
        dl = lead - pos
        aim_t = torch.atan2(dl[..., 1], dl[..., 0])
        # 見えている敵がいない: 一番近い（推定）敵の方を向いておく
        dz = torch.where(ealive[:, None], d, torch.full_like(d, 99.0))
        dmin, kn = dz.min(-1)
        np_ = epos.gather(1, kn[..., None].expand(-1, -1, 2))
        aim_idle = torch.atan2(np_[..., 1] - pos[..., 1], np_[..., 0] - pos[..., 0])
        # 移動
        mv_goal, dgoal = self.to_goal(pos, team, goal)
        push = stance > 0.5
        lo = self.pref_lo.expand(n, 3)
        hi = self.pref_hi.expand(n, 3)
        to_t = self.toward(pos, tp)
        away = -dvec.gather(2, k[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        away = away / away.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        perp = torch.stack([-away[..., 1], away[..., 0]], -1)
        ph = ((S['t'][:, None] / 14).floor() + self.role[None]) % 2 * 2 - 1
        strafe = perp * ph[..., None]
        # 目的地に着いていれば、その周りで横歩き（目的地から 0.6m 以上離れない）
        gp = self.wp[team][goal]
        back = (gp - pos)
        hold_mv = torch.where((dgoal < 0.6)[..., None], self.STRAFE * strafe + 0.8 * back, mv_goal)
        # 攻め: 間合いより遠い敵は追う。近すぎる（射手）なら下がる
        t_from_goal = (tp - gp).norm(dim=-1)
        chase = push & (td > hi) & (td < 9.0) & (t_from_goal < self.LEASH)
        flee = (td < lo) & (self.role[None] == 0) & self.FLEE
        fight_mv = torch.where(chase[..., None], to_t, torch.where(flee[..., None], 0.7 * away + 0.7 * strafe, hold_mv))
        mv = torch.where(has[..., None], fight_mv, mv_goal)
        mv = torch.where(has[..., None], mv, mv * self.bs)
        # 味方と近すぎたら離れる（詰まり防止）
        dm = pos[:, None] - pos[:, :, None]                                                  # i→j
        nm = dm.norm(dim=-1)
        both = alive[:, :, None] & alive[:, None, :] & (nm > 1e-4) & (nm < 0.9)
        rep = torch.where(both[..., None], -dm / nm.clamp(min=1e-4)[..., None] * ((0.9 - nm) / 0.9)[..., None], torch.zeros_like(dm))
        mv = mv + self.REPEL * rep.sum(2)
        idle_at_goal = (~has) & (dgoal < 0.3)
        mv = torch.where(idle_at_goal[..., None], mv * 0.5, mv)
        aim = torch.where(has, aim_t, torch.where(dgoal > 1.0, torch.atan2(mv[..., 1], mv[..., 0]), aim_idle))
        aim = torch.where(has | (dmin < 7.0), torch.where(has, aim_t, aim_idle), aim)
        # 撃つ
        aerr = angwrap(aim_t - face).abs()
        tol = (self.TOLK * 0.30 / td.clamp(min=0.5)).clamp(0.03, 0.4)
        tol = torch.where(self.role[None] == 1, torch.full_like(tol, 0.35), tol)
        fire = has & tlos & (aerr < tol) & (td < self.brange[None] * 0.95)
        # 盾（2 番）
        shield_amt = S['shield'][:, sl][:, 2] / 320.0
        g_td = td[:, 2]
        g_shield = has[:, 2] & tlos[:, 2] & (shield_amt > 0.15) & (g_td > torch.where(push[:, 2], self.SHIELD_DP, self.SHIELD_D))
        shield = torch.zeros(n, 3, dtype=torch.bool, device=self.dev)
        shield[:, 2] = g_shield
        fire[:, 2] = fire[:, 2] & ~g_shield
        # リロード
        ammo = S['ammo'][:, sl]
        reload = ((~has) & (ammo < self.mag[None])) | (ammo <= 0)
        # 特技
        ready = S['ability_t'][:, sl] <= 0
        ability = torch.zeros(n, 3, dtype=torch.bool, device=self.dev)
        dash_dir = torch.where(has[..., None], -away, mv)
        # 射手: 近寄られたら横へ転がる
        s_dodge = has[:, 0] & (td[:, 0] < 3.0) & ready[:, 0]
        # 突撃: 間合い 1.8〜4.5 で突進
        b_dash = has[:, 1] & tlos[:, 1] & (td[:, 1] > 1.8) & (td[:, 1] < 4.5) & ready[:, 1] & push[:, 1]
        # 盾: 敵が 3.5m 以上先に見えていて、ほぼその方を向いていたら防壁
        g_bar = has[:, 2] & tlos[:, 2] & (g_td > 3.5) & (g_td < 9.0) & ready[:, 2] & (aerr[:, 2] < 0.35)
        g_bar = g_bar & (dgoal[:, 2] < self.BAR_GOAL)   # 持ち場に着いてから置く（自分の道をふさがない）
        ability[:, 0] = s_dodge & self.DODGE
        ability[:, 1] = b_dash & self.DASH
        ability[:, 2] = g_bar & self.BAR
        dodge_dir = 0.6 * away[:, 0] + 0.8 * strafe[:, 0]
        dash_dir = torch.stack([dodge_dir, dash_dir[:, 1], dash_dir[:, 2]], 1)
        mv = torch.where(alive[..., None], mv, torch.zeros_like(mv))
        return {'move': mv, 'aim': aim, 'fire': fire, 'ability': ability, 'shield': shield, 'reload': reload,
                'dash_dir': dash_dir}

    def base_act(self, S, team):
        """基準ボット（api.BaselineBot）と同じ動き（相手の想定・確認用）"""
        sl = slice(0, 3) if team == 0 else slice(3, 6)
        es = slice(3, 6) if team == 0 else slice(0, 3)
        n = S['pos'].shape[0]
        pos, face = S['pos'][:, sl], S['face'][:, sl]
        vis = S['vis'][:, team, es] & S['alive'][:, es]
        epos, evel = S['pos'][:, es], S['vel'][:, es]
        d = (epos[:, None] - pos[:, :, None]).norm(dim=-1)
        d = torch.where(vis[:, None], d, torch.full_like(d, 99.0))
        dmin, k = d.min(-1)
        tp = epos.gather(1, k[..., None].expand(-1, -1, 2))
        tv = evel.gather(1, k[..., None].expand(-1, -1, 2))
        lead = tp + tv * (dmin / self.bspeed)[..., None] * 0.8
        aim_t = torch.atan2(lead[..., 1] - pos[..., 1], lead[..., 0] - pos[..., 0])
        has = dmin < 98
        goal = self.base_goals[team].expand(n, 3, 2)
        mv = self.toward(pos, goal)
        near_goal = (goal - pos).norm(dim=-1) < 0.4
        mv = torch.where(near_goal[..., None], torch.zeros_like(mv), mv)
        mv_ang = torch.atan2(mv[..., 1], mv[..., 0])
        rest = torch.full_like(mv_ang, 0.0 if team == 0 else math.pi)
        aim = torch.where(has, aim_t, torch.where(near_goal, rest, mv_ang))
        aim_err = angwrap(aim - face).abs()
        fire = has & (aim_err < 0.15) & (dmin < self.brange * 0.95)
        shield = torch.zeros(n, 3, dtype=torch.bool, device=self.dev)
        shield[:, 2] = has[:, 2] & ~(dmin[:, 2] < 3.0)
        fire[:, 2] = fire[:, 2] & ~shield[:, 2]
        reload = (~has) & (S['ammo'][:, sl] < self.mag[None] - 0.01)
        mv = torch.where(S['alive'][:, sl, None], mv, torch.zeros_like(mv))
        return {'move': mv, 'aim': aim, 'fire': fire, 'ability': torch.zeros_like(fire), 'shield': shield,
                'reload': reload, 'dash_dir': mv}


def merge6(a0, a1):
    return {k: torch.cat([a0[k], a1[k]], 1) for k in a0}
