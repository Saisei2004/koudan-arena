"""手書きの達人（master）― 学習なしのルールベース選手。n 試合を GPU のテンソル演算でまとめて考える。

考え方（詳しくは README_JA.md）
  1. 見えない敵の居場所を推測する（最後に見た場所から部屋へ向かって進むと仮定。こちらから見えているはずの
     場所にいなければ確信度を下げる。復活した敵は出現地点から）
  2. 立ち位置: 地図上の候補点（0.5m おき）を全部採点して一番よい点へ道探しで向かう。
     採点 = 役割の目的（盾=部屋の円の中、射手=円を見通せる中距離、突撃=円の近く）
            ＋ 敵に撃てる度合い − 敵から撃たれる危険（射線と距離から）− 移動の手間
  3. 撃つ: 敵ごとに「倒すまでの時間」を見積もり、チームで集中砲火の的を決める。弾速から先読みして狙い、
     旋回後の誤差と射線（壁・箱・相手の防壁）を確かめてから撃つ
  4. 弾避け: 当たりそうな敵弾の進路から横へ逃げる。撃ち合い中は左右に揺れて先読みを外す
  5. 役割の技: 射手は近寄った突撃から転がって離れる、突撃は間合いで突進、盾は狙われたら盾を上げ、
     射手に狙われたら防壁を置く。弾が少なく敵が見えないときにリロード、体力が減ったら回復を取りに行く
"""
import json
import math
import os

import torch

import api
import game as G
import venv as V

HP = [110.0, 145.0, 210.0]
RNG = [13.0, 3.5, 7.0]
BSPD = [24.0, 13.0, 15.0]
TURN = [7.0, 7.0, 3.2]
SPEED = [2.1, 2.6, 2.15]
MAG = [5.0, 3.0, 8.0]
SPAWN_E = [(15.3, 4.3), (15.3, 5.0), (15.3, 5.7)]
DT = G.DT

DEFAULT = dict(
    # 立ち位置の採点
    a_move=0.08,          # 道のり 1m あたりの手間
    hyst=0.6,             # 今の目標を続ける贔屓
    zone_w=6.0,           # 盾（占拠役）: 円の中
    zone_w_other=0.0,     # 占拠役以外: 円の中
    s_zlos=2.5,           # 射手: 円を見通せる
    s_zmin=3.0, s_zmax=9.0,
    b_zone=2.0,           # 突撃: 円の近く
    b_zd=2.0,
    w_danger=[0.035, 0.03, 0.012],   # 危険の重み（射手・突撃・盾）
    w_opp=[0.03, 0.02, 0.01],        # 撃てる度合いの重み
    reload_danger=2.0,    # リロード中は危険を何倍に
    lowhp_danger=1.5,     # 体力が減ると危険を重く
    # 撃つ
    tol_s=0.75, tol_g=1.2, tol_b=0.22,
    b_fire_d=2.3,
    focus=0.6,            # 集中砲火の的への贔屓（秒）
    zone_tgt=0.5,         # 円の中の敵への贔屓（秒）
    lead=1.0,
    # 突撃
    b_chase=7.0, b_dash_lo=1.6, b_dash_hi=3.4,
    b_flank=0.0,          # 盾を上げた盾の背中へ回り込む距離（0=しない）
    b_safe_d=99.0,        # 突撃: こちらを向いて撃てる敵へは、この道のり以内でないと追わない（99=常に追う）
    b_wait_rl=0.0,        # 突撃: 1 なら、追う相手が再装填中・よそ見中は追う距離を伸ばす
    # 射手
    s_roll_d=2.6,
    # 盾
    g_bar_zone=1.0,
    g_shoot_ttk=0.6, g_face_tol=0.5, g_bar_d=3.5,
    # 動き
    dodge=1.6, strafe=0.55,
    # 回復
    pack_hp=0.45, pack_dist=6.0,
    # 終盤
    urgent_gauge=0.7,
    # 人数の差
    zone_adv=1.5,         # 占拠役: 人数で勝っているほど円へ（負けていると下がる）
    zone_push=1.5,        # 占拠役以外: 人数で勝っているとき円へ
    zone_enemy_own=2.0,   # 占拠役以外: 相手が占拠中なら円へ
    # リロードを始める弾数
    rl_s=4.5, rl_b=2.5, rl_g=5.5,
    replan=3,
)
INT_KEYS = ('replan',)


def angwrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class FastNav:
    """api.Nav の距離表をそのまま使い、塞がった格子の寄せ先と隣の格子を前計算して 1 回の表引きで道を引く"""

    def __init__(self, nav):
        import numpy as np
        self.D, self.CELL, self.NX, self.NY = nav.D, nav.CELL, nav.NX, nav.NY
        NX, NY = nav.NX, nav.NY
        occ = nav.occ.cpu().numpy()
        fix = np.arange(NX * NY)
        for x in range(NX):
            for y in range(NY):
                if not occ[x, y]:
                    continue
                best, bd = None, 1e9
                for r in (1, 2, 3):
                    for dx in range(-r, r + 1):
                        for dy in range(-r, r + 1):
                            u, v = x + dx, y + dy
                            if 0 <= u < NX and 0 <= v < NY and not occ[u, v] and dx * dx + dy * dy < bd:
                                best, bd = u * NY + v, dx * dx + dy * dy
                    if best is not None:
                        break
                if best is not None:
                    fix[x * NY + y] = best
        nbr = np.zeros((NX * NY, 9), np.int64)
        off = [(0, 0)] + [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        for x in range(NX):
            for y in range(NY):
                for k, (dx, dy) in enumerate(off):
                    u, v = min(max(x + dx, 0), NX - 1), min(max(y + dy, 0), NY - 1)
                    nbr[x * NY + y, k] = u * NY + v
        dv = nav.D.device
        self.fix = torch.tensor(fix, device=dv)
        self.nbr = torch.tensor(nbr, device=dv)
        ii = torch.arange(NX * NY, device=dv)
        self.ctr = torch.stack([(ii // NY).float() + 0.5, (ii % NY).float() + 0.5], -1) * self.CELL

    def ci(self, p):
        cx = (p[..., 0] / self.CELL).long().clamp(0, self.NX - 1)
        cy = (p[..., 1] / self.CELL).long().clamp(0, self.NY - 1)
        return self.fix[cx * self.NY + cy]

    def dist(self, p, q):
        return self.D[self.ci(p), self.ci(q)].float()

    def direction(self, p, q):
        a, b = self.ci(p), self.ci(q)
        nb = self.nbr[a]
        dd = self.D[nb, b[..., None].expand_as(nb)]
        k = dd.argmin(-1)
        c = nb.gather(-1, k[..., None]).squeeze(-1)
        tgt = torch.where(((a == b) | (c == a))[..., None], q, self.ctr[c])
        d = tgt - p
        return d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)


class Policy:
    name = 'master'

    def __init__(self, n, device='cuda', params=None, param_batch=None):
        """params: 数値の上書き（全試合共通）。param_batch: 数値の組のリスト（試合を等分して別々の値で動かす。調整用）"""
        self.n, self.dev = n, torch.device(device)
        self.P = dict(DEFAULT)
        pj = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')
        if params is None and os.path.exists(pj):          # 自動探索で詰めた数値（同じフォルダ）
            with open(pj, encoding='utf-8') as f:
                self.P.update(json.load(f))
        if params:
            self.P.update(params)
        dv = self.dev
        sets = [dict(self.P, **pb) for pb in param_batch] if param_batch else [self.P]
        assert n % len(sets) == 0
        rep = n // len(sets)
        self.T = {}
        for k, v in self.P.items():
            if k in INT_KEYS:
                continue
            rows = [torch.tensor(ps[k], dtype=torch.float32) for ps in sets]
            self.T[k] = torch.stack(rows).repeat_interleave(rep, 0).to(dv)
        self.anav = api.Nav(device)
        self.nav = FastNav(self.anav)
        self.W = torch.tensor([api.MW, api.MH], device=dv)
        self.walls = torch.tensor(api.WALLS, device=dv)
        cc = torch.tensor(api.CRATES, device=dv)
        self.crate_r = torch.cat([cc - 0.32, cc + 0.32], 1)
        self.packs = torch.tensor(api.PACKS, device=dv)
        self.Z = torch.tensor(api.ZONE, device=dv)
        self.HP = torch.tensor(HP, device=dv)
        self.RNG = torch.tensor(RNG, device=dv)
        self.BSPD = torch.tensor(BSPD, device=dv)
        self.TURN = torch.tensor(TURN, device=dv)
        self.SPEED = torch.tensor(SPEED, device=dv)
        self.MAG = torch.tensor(MAG, device=dv)
        self.SPAWN_E = torch.tensor(SPAWN_E, device=dv)
        # 候補点（0.5m おき、通れる格子）
        nav = self.nav
        ix = torch.arange(1, nav.NX, 2, device=dv)
        iy = torch.arange(1, nav.NY, 2, device=dv)
        gx, gy = torch.meshgrid(ix, iy, indexing='ij')
        gx, gy = gx.reshape(-1), gy.reshape(-1)
        keep = ~self.anav.occ[gx, gy]
        gx, gy = gx[keep], gy[keep]
        self.cand = torch.stack([(gx.float() + 0.5) * nav.CELL, (gy.float() + 0.5) * nav.CELL], -1)   # (K,2)
        self.cand_cell = gx * nav.NY + gy
        K = self.cand.shape[0]
        self.K = K
        dz = (self.cand - self.Z).norm(dim=-1)
        self.cand_dz = dz
        self.cand_inzone = (dz < 0.8).float()
        # 円の中の 13 点のうち何点を見通せるか（壁だけで判定）
        zp = [(0.0, 0.0)] + [(0.5 * math.cos(a), 0.5 * math.sin(a)) for a in torch.arange(4).tolist() for a in [a * math.pi / 2]] + \
             [(0.9 * math.cos(a * math.pi / 4), 0.9 * math.sin(a * math.pi / 4)) for a in range(8)]
        zp = self.Z + torch.tensor(zp, device=dv)                                     # (13,2)
        zl = self.los(self.cand[:, None].expand(K, 13, 2), zp[None].expand(K, 13, 2), self.walls.expand(K, 13, -1, 4))
        self.cand_zlos = zl.float().mean(-1)
        self.reset(torch.ones(n, dtype=torch.bool, device=dv))

    # ---------- 記憶 ----------
    def reset(self, mask):
        n, dv = self.n, self.dev
        if not hasattr(self, 'goal'):
            self.goal = torch.full((n, 3), -1, dtype=torch.long, device=dv)
            self.ehp = torch.ones(n, 3, device=dv)
            self.prev_ealive = torch.ones(n, 3, dtype=torch.bool, device=dv)
            self.bel = self.SPAWN_E.expand(n, 3, 2).clone()
            self.conf = torch.full((n, 3), 0.6, device=dv)
            self.bvel = torch.zeros(n, 3, 2, device=dv)
            self.sside = torch.ones(n, 3, device=dv)
            self.stime = torch.zeros(n, 3, device=dv)
            self.tick = 0
        m = mask
        self.goal[m] = -1
        self.ehp[m] = 1.0
        self.prev_ealive[m] = True
        self.bel[m] = self.SPAWN_E
        self.conf[m] = 0.6
        self.bvel[m] = 0.0
        self.stime[m] = 0.0

    # ---------- 道具 ----------
    @staticmethod
    def los(a, b, rects):
        """a,b (...,2)、rects (...,R,4) → 見通せるか (...)"""
        t = V.seg_aabb(a[..., None, :], b[..., None, :], rects)
        return ~(t < 0.999).any(-1)

    def bar_rects(self, bars):
        """obs の防壁 (n,2,6) → 矩形 (n,2,4)。無いものは遠くへ"""
        on = bars[..., 5] > 0
        c = torch.stack([bars[..., 1] * api.MW, bars[..., 2] * api.MH], -1)
        tall = bars[..., 3] > 0.5
        hw = torch.where(tall, 0.12, 0.7)
        hh = torch.where(tall, 0.7, 0.12)
        r = torch.stack([c[..., 0] - hw, c[..., 1] - hh, c[..., 0] + hw, c[..., 1] + hh], -1)
        far = torch.tensor([-100.0, -100.0, -99.9, -99.9], device=self.dev)
        return torch.where(on[..., None], r, far)

    def dps(self, role, d):
        """役割 role（0..2 テンソルか int）が距離 d で出せる 1 秒あたりの見込みダメージ"""
        s = 87.0 * (0.28 / (0.012 * d + 0.16)).clamp(max=1.0) * (d < 12.5).float()
        b = 73.0 * (0.56 / (0.48 * d + 1e-3)).clamp(max=1.0) * (d < 3.4).float()
        g = 33.0 * (3.1 / d.clamp(min=0.1)).clamp(max=1.0) * (d < 6.9).float()
        if isinstance(role, int):
            return [s, b, g][role]
        return torch.where(role == 0, s, torch.where(role == 1, b, g))

    def intercept(self, src, tp, tv, spd, lead):
        """src から速さ spd の弾で、tp を速度 tv で動く的に当てる点"""
        t = (tp - src).norm(dim=-1) / spd
        for _ in range(3):
            q = tp + tv * (t * lead)[..., None]
            t = (q - src).norm(dim=-1) / spd
        return tp + tv * (t * lead)[..., None]

    # ---------- 本体 ----------
    @torch.no_grad()
    def act(self, obs):
        P, T, dv, W = self.P, self.T, self.dev, self.W
        s, e = obs['self'], obs['enemy']
        n = s.shape[0]
        ar3 = torch.arange(3, device=dv)
        pos = s[..., 0:2] * W
        face = torch.atan2(s[..., 3], s[..., 2])
        vel = s[..., 4:6] * 3
        hp = s[..., 6]
        alive = s[..., 7] > 0.5
        ammo = s[..., 9] * self.MAG
        reloading = s[..., 10] > 0.5
        abil_ready = s[..., 12] <= 1e-4
        shield_f = s[..., 13]
        glob = obs['glob']
        t_now = glob[:, 6] * 120
        g_me, g_en = glob[:, 0], glob[:, 1]
        unlocked = glob[:, 7] > 0.5

        evis = e[..., 0] > 0.5
        ealive = e[..., 1] > 0.5
        epos = e[..., 6:8] * W
        eface = torch.atan2(e[..., 9], e[..., 8])
        evel = e[..., 10:12] * 3
        eshf = e[..., 13]
        eshup = e[..., 14] > 0.5
        erel = e[..., 15] > 0.5
        elast = e[..., 3:5] * W

        # ---- 敵の体力と居場所の推測 ----
        respawned = ealive & ~self.prev_ealive
        self.ehp = torch.where(evis, e[..., 12], torch.where(respawned, torch.ones_like(self.ehp), self.ehp))
        self.prev_ealive = ealive.clone()
        self.bel = torch.where(respawned[..., None], self.SPAWN_E.expand(n, 3, 2), self.bel)
        self.conf = torch.where(respawned, torch.full_like(self.conf, 0.9), self.conf)
        # 見えていない敵は部屋へ向かって進むと仮定
        unseen = ealive & ~evis
        far = (self.bel - self.Z).norm(dim=-1) > 1.4
        stepd = self.nav.direction(self.bel, self.Z.expand(n, 3, 2)) * (self.SPEED * 0.75 * DT)[None, :, None]
        self.bel = torch.where((unseen & far)[..., None], self.bel + stepd, self.bel)
        self.bel = torch.where(evis[..., None], epos, self.bel)
        self.bvel = torch.where(evis[..., None], evel, self.bvel)
        self.conf = torch.where(evis, torch.ones_like(self.conf), self.conf * 0.995)
        # こちらから見えているはずの場所にいない → 確信度を下げる
        rects_v = torch.cat([self.walls.expand(n, -1, 4),
                             torch.where((obs['crates'] > 0)[..., None], self.crate_r.expand(n, -1, 4),
                                         torch.full((n, 10, 4), -100.0, device=dv)),
                             self.bar_rects(obs['barriers'])], 1)                    # (n,R,4)
        dmb = self.bel[:, None] - pos[:, :, None]                                     # (n,3 me,3 en,2)
        dmd = dmb.norm(dim=-1)
        incone = (angwrap(torch.atan2(dmb[..., 1], dmb[..., 0]) - face[..., None]).abs() < math.radians(70)) | (dmd < 2.0)
        lmb = self.los(pos[:, :, None].expand(n, 3, 3, 2), self.bel[:, None].expand(n, 3, 3, 2), rects_v[:, None, None])
        should_see = (incone & lmb & (dmd < 10.5) & alive[..., None]).any(1) & unseen
        self.conf = torch.where(should_see, self.conf * 0.85, self.conf)
        conf = torch.where(ealive, self.conf, torch.zeros_like(self.conf))

        # ---- 撃つ相手 ----
        rects_f = torch.cat([rects_v[:, :-2], self.bar_rects(obs['barriers'])[:, 1:2]], 1)   # 自分の防壁は弾が抜ける
        fv = torch.stack([face.cos(), face.sin()], -1)
        muzzle = pos + vel * DT + 0.35 * fv
        spd = self.BSPD[None, :, None].expand(n, 3, 3)
        lead_pt = self.intercept(muzzle[:, :, None], epos[:, None], evel[:, None], spd, T['lead'][:, None, None])   # (n,3,3,2)
        dvec = epos[:, None] - pos[:, :, None]
        dist = dvec.norm(dim=-1)                                                       # (n,3,3)
        lof = self.los(muzzle[:, :, None].expand(n, 3, 3, 2), lead_pt, rects_f[:, None, None])
        my_role = ar3[None, :, None].expand(n, 3, 3)
        in_rng = dist < self.RNG[None, :, None] * 0.97
        ok_t = evis[:, None] & ealive[:, None] & lof & in_rng & alive[..., None]
        aim_ij = torch.atan2(lead_pt[..., 1] - pos[:, :, None, 1], lead_pt[..., 0] - pos[:, :, None, 0])
        # 盾の正面にいると敵の盾ぶん硬い
        to_me = torch.atan2(-dvec[..., 1], -dvec[..., 0])
        facing_me = angwrap(to_me - eface[:, None]).abs() < 1.0
        sh_on = (ar3 == 2)[None, None] & eshup[:, None] & facing_me
        eff = self.ehp[:, None] * self.HP[None, None] + sh_on.float() * eshf[:, None] * 320 * torch.where(my_role == 1, 0.5, 1.0)
        rate = self.dps(my_role, dist).clamp(min=1.0)
        turn_t = angwrap(aim_ij - face[..., None]).abs() / self.TURN[None, :, None]
        ttk = eff / rate + turn_t
        team_rate = (ok_t.float() * rate).sum(1)                                       # (n,3 en)
        team_ttk = torch.where(team_rate > 1, (self.ehp * self.HP) / team_rate.clamp(min=1), torch.full_like(team_rate, 1e3))
        focus = team_ttk.argmin(-1)                                                    # (n,)
        e_inzone = ((epos - self.Z).norm(dim=-1) < 1.05) & evis
        score = ttk - T['focus'][:, None, None] * (ar3[None, None] == focus[:, None, None]).float() \
            - T['zone_tgt'][:, None, None] * e_inzone[:, None].float()
        score = torch.where(ok_t, score, torch.full_like(score, 1e4))
        best, tgt = score.min(-1)
        has_t = best < 1e3
        g2 = lambda x: x.gather(2, tgt[..., None]).squeeze(-1)
        aim_t = g2(aim_ij)
        tdist = g2(dist)

        # 見る向き: 撃つ相手 → 見えている近い敵 → 推測の近い敵
        dvis = torch.where(evis[:, None] & ealive[:, None], dist, torch.full_like(dist, 99.0))
        dv_min, kv = dvis.min(-1)
        vis_pt = epos.gather(1, kv[..., None].expand(-1, -1, 2))
        dbel = torch.where(conf[:, None] > 0.05, dmd, torch.full_like(dmd, 99.0))
        db_min, kb = dbel.min(-1)
        bel_pt = self.bel.gather(1, kb[..., None].expand(-1, -1, 2))
        look_pt = torch.where((dv_min < 98)[..., None], vis_pt, torch.where((db_min < 98)[..., None], bel_pt, self.Z.expand(n, 3, 2)))
        look_ang = torch.atan2(look_pt[..., 1] - pos[..., 1], look_pt[..., 0] - pos[..., 0])
        aim = torch.where(has_t, aim_t, look_ang)

        # ---- 盾 ----
        e_role = ar3[None, None].expand(n, 3, 3)
        lov = self.los(epos[:, None].expand(n, 3, 3, 2), pos[:, :, None].expand(n, 3, 3, 2), rects_v[:, None, None])
        e_face_me = angwrap(to_me - eface[:, None]).abs() < T['g_face_tol'][:, None, None]
        e_cant = erel | (eshup & (ar3 == 2)[None])                                    # リロード中・盾を上げた盾は撃てない
        thr = evis[:, None] & ealive[:, None] & lov & e_face_me & ~e_cant[:, None] & \
            (dist < torch.tensor([13.0, 3.6, 7.5], device=dv)[None, None])                # (n,3 me,3 en)
        g_thr = thr[:, 2]                                                               # (n,3)
        g_threat = g_thr.any(-1) & alive[:, 2]
        thr_score = torch.where(g_thr, torch.tensor([3.0, 2.0, 1.0], device=dv)[None] - dist[:, 2] * 0.01, torch.full_like(dist[:, 2], -1.0))
        kth = thr_score.argmax(-1)
        thr_ang = to_me[:, 2].gather(1, kth[:, None]).squeeze(1) + math.pi
        g_quick = has_t[:, 2] & (best[:, 2] < T['g_shoot_ttk'])
        shield = torch.zeros(n, 3, dtype=torch.bool, device=dv)
        g_sh = g_threat & ~g_quick & (shield_f[:, 2] > 0.08)
        shield[:, 2] = g_sh
        aim[:, 2] = torch.where(g_sh, thr_ang, aim[:, 2])

        # ---- 撃つ判断 ----
        f1 = face + angwrap(aim - face).clamp(-self.TURN * DT, self.TURN * DT)
        err = angwrap(aim - f1).abs()
        tol = torch.stack([T['tol_s'] * torch.atan2(torch.full_like(tdist[:, 0], 0.28), tdist[:, 0]),
                           T['tol_b'].expand(n).clone(),
                           T['tol_g'] * torch.atan2(torch.full_like(tdist[:, 2], 0.28), tdist[:, 2]).clamp(min=0.05)], -1)
        fire = has_t & (err < tol) & alive & ~reloading
        fire[:, 1] = fire[:, 1] & (tdist[:, 1] < T['b_fire_d'])
        fire[:, 2] = fire[:, 2] & ~shield[:, 2]

        # ---- 立ち位置の採点 ----
        nav = self.nav
        # 占拠役: 盾（いなければ一番近い生きている味方）
        dzone = (pos - self.Z).norm(dim=-1)
        holder = torch.where(alive[:, 2], torch.full((n,), 2, device=dv, dtype=torch.long),
                             torch.where(alive, dzone, torch.full_like(dzone, 99.0)).argmin(-1))
        is_holder = (ar3[None] == holder[:, None])
        urgent = (g_en > T['urgent_gauge']) & (g_en >= g_me)
        adv = (alive.float().sum(1) - ealive.float().sum(1)).clamp(-2, 2)              # 人数の差
        en_own = glob[:, 3] > 0.5
        zw_h = (T['zone_w'] + T['zone_adv'] * adv).clamp(min=0)
        zw_o = T['zone_w_other'] + T['zone_push'] * adv.clamp(min=0) + T['zone_enemy_own'] * en_own.float()
        zw = torch.where(is_holder, zw_h[:, None], zw_o[:, None])
        zw = torch.where(urgent[:, None], torch.maximum(zw, T['zone_w'][:, None]), zw)
        self.tick += 1
        if self.tick % P['replan'] == 1 or P['replan'] == 1:
            acell = nav.ci(pos)                                                             # (n,3)
            dpath = nav.D[acell.reshape(-1)][:, self.cand_cell].float().reshape(n, 3, self.K)
            K = self.K
            cand = self.cand
            dce_v = cand[None, :, None] - self.bel[:, None]                                 # (n,K,3,2)
            dce = dce_v.norm(dim=-1)
            los_ce = self.los(cand[None, :, None].expand(n, K, 3, 2), self.bel[:, None].expand(n, K, 3, 2), rects_v[:, None, None])
            lf = los_ce.float() * conf[:, None]
            dang = torch.stack([self.dps(j, dce[..., j]) for j in range(3)], -1)            # (n,K,3) 敵 j の危険
            danger = (lf * dang).sum(-1)                                                    # (n,K)
            opp = torch.stack([(lf * self.dps(i, dce)).sum(-1) for i in range(3)], 1)       # (n,3,K)
            wd = T['w_danger'][..., None] * \
                (1 + T['reload_danger'][:, None] * reloading.float() + T['lowhp_danger'][:, None] * (1 - hp))[..., None]
            wo = T['w_opp'][..., None]
            dz = self.cand_dz[None]
            role_c = torch.stack([
                T['s_zlos'][:, None] * self.cand_zlos[None] * ((dz > T['s_zmin'][:, None]) & (dz < T['s_zmax'][:, None])).float(),
                T['b_zone'][:, None] * torch.exp(-(dz - T['b_zd'][:, None]).abs()),
                torch.zeros(n, K, device=dv)], 1)                                           # (n,3,K)
            score_c = -T['a_move'][:, None, None] * dpath + role_c + zw[..., None] * self.cand_inzone[None, None] \
                - wd * danger[:, None] + wo * opp
            prev = self.goal.clamp(min=0)
            score_c = score_c.scatter_add(2, prev[..., None], T['hyst'][:, None, None].expand(n, 3, 1) * (self.goal >= 0).float()[..., None])
            gi = score_c.argmax(-1)
            self.goal = gi
        cand = self.cand
        goal = cand[self.goal.clamp(min=0)]                                             # (n,3,2)

        # 突撃: 近くの見えている敵を追う
        bpath = nav.dist(pos[:, 1:2].expand(n, 3, 2), epos)                            # (n,3 en)
        e_look_b = angwrap(to_me[:, 1] - eface).abs() < 0.7
        b_exposed = e_look_b & ~e_cant & lov[:, 1] & (bpath > T['b_safe_d'][:, None])
        b_rng = T['b_chase'][:, None] * (1 + T['b_wait_rl'][:, None] * (~e_look_b | e_cant).float())
        bc = evis & ealive & (bpath < b_rng) & ~b_exposed
        bpri = torch.where(bc, bpath - 1.5 * (ar3 == 0).float()[None] + 1.0 * (eshup & (ar3 == 2)[None]).float(), torch.full_like(bpath, 99.0))
        bmin, bk = bpri.min(-1)
        b_chase = (bmin < 98) & alive[:, 1] & ~(reloading[:, 1] & (ammo[:, 1] < 1))
        bt = epos.gather(1, bk[:, None, None].expand(-1, 1, 2)).squeeze(1)
        btv = evel.gather(1, bk[:, None, None].expand(-1, 1, 2)).squeeze(1)
        # 盾を上げた盾が相手なら、盾の向きの反対側（背中）へ回り込む
        bface = eface.gather(1, bk[:, None]).squeeze(1)
        b_back = (bk == 2) & eshup[:, 2]
        behind = bt - T['b_flank'][:, None] * torch.stack([bface.cos(), bface.sin()], -1)
        bgoal = torch.where(b_back[:, None], behind, bt + btv * 0.3)
        goal[:, 1] = torch.where(b_chase[:, None], bgoal, goal[:, 1])
        # 回復
        pk_ok = obs['packs'] > 0.5                                                      # (n,2)
        dpk = torch.stack([nav.dist(pos, self.packs[k].expand(n, 3, 2)) for k in range(2)], -1)   # (n,3,2)
        dpk = torch.where(pk_ok[:, None], dpk, torch.full_like(dpk, 99.0))
        dpm, pkk = dpk.min(-1)
        go_pk = (hp < T['pack_hp'][:, None]) & (dpm < T['pack_dist'][:, None]) & alive & ~(is_holder & (g_en > 0.5)[:, None])
        go_pk[:, 1] = go_pk[:, 1] & ~b_chase
        goal = torch.where(go_pk[..., None], self.packs[pkk], goal)

        mv = nav.direction(pos, goal)
        arrive = (goal - pos).norm(dim=-1) < 0.18
        mv = torch.where(arrive[..., None], torch.zeros_like(mv), mv)

        # ---- 弾避けと揺れ ----
        b = obs['bullets']
        bp = b[..., 0:2] * W
        bvv = b[..., 2:4] * 24
        benemy = (b[..., 4] > 0.5) & (b[..., 5] > 0.5)
        r = pos[:, :, None] - bp[:, None]                                               # (n,3,24,2)
        v2 = (bvv * bvv).sum(-1).clamp(min=1e-6)[:, None]
        tc = ((r * bvv[:, None]).sum(-1) / v2)
        ahead = tc > 0
        tcc = tc.clamp(0, 0.45)
        close = bp[:, None] + bvv[:, None] * tcc[..., None]
        off = pos[:, :, None] - close
        miss = off.norm(dim=-1)
        thr_b = benemy[:, None] & ahead & (tc < 0.45) & (miss < 0.5)
        perp = torch.stack([-bvv[..., 1], bvv[..., 0]], -1)[:, None] / v2.sqrt()[..., None]
        sgn = torch.sign((off * perp).sum(-1))
        sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
        wgt = thr_b.float() * (0.5 - miss).clamp(min=0) / 0.5 * (1 - tc.clamp(0, 0.45) / 0.45 * 0.5)
        dodge = (perp * (sgn * wgt)[..., None]).sum(2)                                  # (n,3,2)
        # 撃ち合い中は左右に揺れる
        self.stime = self.stime - DT
        flip = self.stime <= 0
        self.sside = torch.where(flip, -self.sside, self.sside)
        self.stime = torch.where(flip, 0.25 + 0.5 * torch.rand(n, 3, device=dv), self.stime)
        engaged = (thr.any(-1) | has_t) & alive
        lv = torch.stack([-torch.sin(look_ang), torch.cos(look_ang)], -1) * self.sside[..., None]
        st = torch.where(engaged[..., None], lv * T['strafe'][:, None, None], torch.zeros_like(lv))
        st[:, 1] = torch.where(b_chase[:, None], st[:, 1] * 0.3, st[:, 1])
        mv = mv + st + T['dodge'][:, None, None] * dodge
        mn = mv.norm(dim=-1, keepdim=True)
        mv = torch.where(mn > 1, mv / mn.clamp(min=1e-6), mv)

        # ---- 特技 ----
        ability = torch.zeros(n, 3, dtype=torch.bool, device=dv)
        dash_dir = mv.clone()
        # 射手: 近い突撃から転がって離れる
        dB = dist[:, 0, 1]
        s_roll = alive[:, 0] & abil_ready[:, 0] & evis[:, 1] & ealive[:, 1] & (dB < T['s_roll_d'])
        away = pos[:, 0] - epos[:, 1]
        away = away / away.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ability[:, 0] = s_roll
        dash_dir[:, 0] = torch.where(s_roll[:, None], away + 0.5 * mv[:, 0], dash_dir[:, 0])
        # 突撃: 間合いで突進
        bd = (bt - pos[:, 1]).norm(dim=-1)
        blos = self.los(pos[:, 1], bt, rects_v)
        b_dash = b_chase & abil_ready[:, 1] & (bd > T['b_dash_lo']) & (bd < T['b_dash_hi']) & blos & (ammo[:, 1] >= 1) & ~reloading[:, 1]
        ability[:, 1] = b_dash
        tv = bt + btv * 0.25 - pos[:, 1]
        dash_dir[:, 1] = torch.where(b_dash[:, None], tv, dash_dir[:, 1])
        # 盾: 射手に狙われたら防壁
        s_thr = g_thr[:, 0] & (dist[:, 2, 0] > T['g_bar_d']) & (angwrap(face[:, 2] - thr_ang).abs() < 0.35)
        ability[:, 2] = s_thr & abil_ready[:, 2] & alive[:, 2] & (dzone[:, 2] < T['g_bar_zone'])
        aim[:, 1] = torch.where(b_dash, torch.atan2(tv[:, 1], tv[:, 0]), aim[:, 1])

        # ---- リロード ----
        vis_near = (evis[:, None] & ealive[:, None] & (dist < self.RNG[None, :, None] + 1.5) & lov).any(-1)
        need = ammo < torch.stack([T['rl_s'], T['rl_b'], T['rl_g']], -1)
        reload = need & ~vis_near & ~has_t & alive & ~reloading
        return {'move': mv, 'aim': aim, 'fire': fire, 'ability': ability, 'shield': shield, 'reload': reload,
                'dash_dir': dash_dir}
