"""光弾アリーナ 出場手法「search」: 手書き＋先読み。

判断の流れ（毎手）
  1. obs から「今の盤面の推定」を作る（見えない敵は、最後に見た場所／出現地点から部屋へ向かったと推定し、
     こちらから見えない所まで戻して置く）
  2. 数手に 1 回、候補の作戦（1 人ずつ 目的地×構え）を C 通り用意し、推定した盤面から H 手先まで
     GPU のシミュレーター（core と同じ決まり、CUDA グラフで丸ごと記録）で両チームを動かして比べる
  3. 一番点の高い作戦で、手書きの作戦係（brain.py）が今の 1 手を決める
詳しくは README_JA.md。
"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import sim as SIM  # noqa: E402
from sim import G  # noqa: E402
import brain as BR  # noqa: E402

MW, MH = G.MW, G.MH
W = BR.WP_INDEX
HPMAX = [110.0, 145.0, 210.0]
MAG = [5.0, 3.0, 8.0]

# 役割ごとに選んでよい目的地
ROLE_GOALS = [
    [W['perch_mid'], W['perch_n'], W['door_w'], W['in_w'], W['n_door'], W['zone'], W['box_cover'], W['retreat'], W['in_n']],
    [W['zone'], W['s_door'], W['in_s'], W['e_flank_s'], W['in_w'], W['n_door'], W['in_e'], W['retreat'], W['door_w']],
    [W['zone'], W['in_w'], W['door_w'], W['in_n'], W['in_s'], W['retreat'], W['in_e'], W['n_door'], W['s_door']],
]
# 決め打ちの作戦の一覧（射手, 突撃, 盾 の 目的地名, 構え）
LIBRARY = [
    (('in_w', 1), ('zone', 1), ('zone', 1)),
    (('perch_mid', 0), ('zone', 1), ('zone', 1)),
    (('door_w', 1), ('in_w', 1), ('zone', 1)),
    (('perch_n', 0), ('s_door', 1), ('zone', 1)),
    (('n_door', 1), ('in_s', 1), ('in_w', 1)),
    (('in_w', 1), ('zone', 1), ('in_w', 0)),
    (('zone', 1), ('zone', 1), ('zone', 1)),
    (('door_w', 0), ('door_w', 0), ('door_w', 0)),
    (('perch_mid', 0), ('in_w', 0), ('in_w', 0)),
    (('retreat', 0), ('retreat', 0), ('retreat', 0)),
    (('in_n', 1), ('in_s', 1), ('zone', 1)),
    (('perch_n', 1), ('e_flank_s', 1), ('zone', 1)),
    (('box_cover', 0), ('zone', 1), ('in_w', 1)),
    (('in_w', 1), ('in_e', 1), ('zone', 1)),
    (('door_w', 1), ('zone', 1), ('in_w', 1)),
    (('zone', 1), ('zone', 1), ('zone', 0)),        # 15
    (('zone', 0), ('zone', 1), ('zone', 1)),        # 16
    (('in_n', 1), ('zone', 1), ('zone', 1)),        # 17
    (('zone', 0), ('zone', 0), ('zone', 0)),        # 18
    (('in_s', 1), ('zone', 1), ('zone', 1)),        # 19
    (('zone', 1), ('in_s', 1), ('zone', 1)),        # 20
]
# 部屋の周りだけで作る候補（ZONE_ONLY のとき）
ZONE_GOALS = [
    [W['zone'], W['in_w'], W['in_n'], W['in_s'], W['door_w']],
    [W['zone'], W['in_s'], W['in_w'], W['in_e'], W['in_n']],
    [W['zone'], W['in_w'], W['in_n'], W['in_s'], W['zone']],
]
ZONE_LIB = [6, 16, 17, 18, 0, 10, 15, 19, 20]
ENEMY_PLANS = [
    (('in_w', 1), ('zone', 1), ('zone', 1)),          # 基準ボットに近い（全員で部屋へ）
    (('perch_mid', 0), ('s_door', 1), ('in_w', 1)),   # 射手は後ろ、突撃は南から回り込み
    (('door_w', 1), ('zone', 1), ('zone', 0)),        # 盾が部屋に居座る
    (('perch_n', 0), ('e_flank_s', 1), ('door_w', 0)),  # 待ち伏せ
    (('zone', 1), ('zone', 1), ('zone', 1)),          # 全員で部屋へ攻める
]


def _plan_tensor(lib, dev):
    g = torch.tensor([[W[a[0]] for a in p] for p in lib], device=dev)
    s = torch.tensor([[float(a[1]) for a in p] for p in lib], device=dev)
    return g, s


class Policy:
    # 調整できる値
    C = 64            # 候補の数
    H = 36            # 先読みの手数（0.05 秒単位）
    REPLAN = 4        # 何手に 1 回 先読みするか
    STICK = 6.0       # 今の作戦を続けるときのおまけ
    SEARCH = True
    GRAPH = True      # CUDA グラフで記録して速くする
    NB = 32           # 先読みで扱う弾の数
    FAST = True       # 先読みの壁を見通し表で近似
    W_GAUGE = 1.0
    W_HP = 1.0
    W_ZONE = 20.0
    W_IN = 4.0
    W_OWN = 30.0
    oracle = None
    MODELS = ['base', 0, 1, 4]   # 相手役の候補（'base' か ENEMY_PLANS の番号）
    ENEMY = 'auto'    # 先読みの中の相手役: 'brain'（作戦係）か 'base'（基準ボットと同じ動き）
    ZONE_ONLY = True  # 候補を部屋の周りの作戦だけにする
    PLAN0 = 6         # 既定の作戦（LIBRARY の番号）
    FIX_G = False     # 候補で盾を部屋に固定する
    DRY = False       # 確認用: 先読みはするが結果を使わない
    NE = 1            # 相手の動きの想定の数（ENEMY_PLANS の先頭から）
    PESS = 0.5        # 想定どうしの合わせ方（0=平均、1=一番悪い場合）

    def __init__(self, n, device='cuda'):
        self.n, self.dev = n, torch.device(device)
        import api
        self.nav = api.Nav(device)
        self.K = SIM.Consts(self.dev)
        self.K.load_los_table()
        self.brain = BR.Brain(self.nav, self.dev)
        dv = self.dev
        self.lib_g, self.lib_s = _plan_tensor(LIBRARY, dv)
        self.en_g, self.en_s = _plan_tensor(ENEMY_PLANS, dv)
        if self.ZONE_ONLY:
            keep = torch.tensor(ZONE_LIB, device=dv)
            self.lib_g, self.lib_s = self.lib_g[keep], self.lib_s[keep]
            self.role_goals = torch.tensor(ZONE_GOALS, device=dv)
        else:
            self.role_goals = torch.tensor(ROLE_GOALS, device=dv)          # (3,M)
        self.plan0_g, self.plan0_s = _plan_tensor([LIBRARY[self.PLAN0]], dv)
        self.plan0_g, self.plan0_s = self.plan0_g[0], self.plan0_s[0]
        self.cur_g = self.plan0_g.expand(n, 3).clone()
        self.cur_s = self.plan0_s.expand(n, 3).clone()
        self.hpmax = torch.tensor(HPMAX, device=dv)
        self.mag = torch.tensor(MAG, device=dv)
        self.spawn_e = self.K.spawn_pos[3:6]
        self.k = 0
        self.graph = None
        self.g_step = None
        self.sc = torch.tensor([MW, MH], device=dv)
        self.rl = torch.tensor([1.7, 2.0, 1.6], device=dv)
        self.itv = torch.tensor([0.55, 0.9, 0.33], device=dv)
        self.g_only = torch.tensor([0, 0, 1.0], device=dv)
        self.bdmg = torch.tensor([48.0, 11.0, 11.0], device=dv)
        self.brng = torch.tensor([13.0, 3.5, 7.0], device=dv)
        self.spd = torch.tensor([2.1, 2.6, 2.15], device=dv)
        self.goal_zone = torch.full((n, 3), W['zone'], device=dv, dtype=torch.long)
        self.idx17 = torch.arange(17, device=dv).float()
        self.ar_n = torch.arange(n, device=dv)
        # 記憶
        self.m_pos = torch.zeros(n, 3, 2, device=dv)
        self.m_seen_t = torch.full((n, 3), -1.0, device=dv)
        self.m_alive_t = torch.zeros(n, 3, device=dv)
        self.m_hp = self.hpmax.expand(n, 3).clone()
        self.m_prev_alive = torch.ones(n, 3, dtype=torch.bool, device=dv)
        self.m_deaths = torch.zeros(n, 3, device=dv)
        self.M = len(self.MODELS)
        self.m_err = torch.zeros(n, self.M, device=dv)       # 相手役ごとの、実際の敵の動きとのずれ（移動平均）
        self.m_sel = torch.zeros(n, dtype=torch.long, device=dv)
        self.p_mv = torch.zeros(n, self.M, 3, 2, device=dv)
        self.p_face = torch.zeros(n, self.M, 3, device=dv)
        self.p_vis = torch.zeros(n, 3, dtype=torch.bool, device=dv)
        mi = [0 if m == 'base' else m for m in self.MODELS]
        self.model_g = self.en_g[mi]                         # (M,3)  'base' の行は使わない
        self.model_s = self.en_s[mi]
        self.espeed = torch.tensor([2.1, 2.6, 2.15], device=dv)

    def reset(self, mask):
        m = mask.to(self.dev)
        self.m_pos[m] = 0
        self.m_seen_t[m] = -1.0
        self.m_alive_t[m] = 0
        self.m_hp[m] = self.hpmax
        self.m_prev_alive[m] = True
        self.m_deaths[m] = 0
        self.m_err[m] = 0
        self.p_vis[m] = False
        self.cur_g[m] = self.plan0_g
        self.cur_s[m] = self.plan0_s

    # ---------- obs → 推定した盤面 ----------
    def build(self, obs):
        dv, n, K = self.dev, self.n, self.K
        s, e = obs['self'].float(), obs['enemy'].float()
        sc = self.sc
        now = obs['glob'][:, 6] * 120.0
        S = {}
        # 自分
        pos = s[..., 0:2] * sc
        face = torch.atan2(s[..., 3], s[..., 2])
        vel = s[..., 4:6] * 3
        hp = s[..., 6] * self.hpmax
        alive = s[..., 7] > 0.5
        respawn = s[..., 8] * 12
        ammo = (s[..., 9] * self.mag).round()
        rl, itv = self.rl, self.itv
        reload_t = s[..., 10] * rl * 0.5
        fire_t = (1 - s[..., 11]) * itv * 0.5
        ability_t = s[..., 12] * 13
        shield = s[..., 13] * 320
        shield_up = s[..., 14] > 0.5
        dash_t = s[..., 15] * 0.15
        deaths = (s[..., 16] * 5).round()
        # 敵
        vis = (e[..., 0] > 0.5) & (e[..., 1] > 0.5)
        ealive = e[..., 1] > 0.5
        erespawn = e[..., 2] * 12
        vpos = e[..., 6:8] * sc
        # 記憶の更新
        died = self.m_prev_alive & ~ealive
        self.m_deaths.add_(died.float())
        revived = ~self.m_prev_alive & ealive
        self.m_alive_t.copy_(torch.where(revived, now[:, None].expand(n, 3), self.m_alive_t))
        self.m_prev_alive.copy_(ealive)
        self.m_pos.copy_(torch.where(vis[..., None], vpos, self.m_pos))
        self.m_seen_t.copy_(torch.where(vis, now[:, None].expand(n, 3), self.m_seen_t))
        mh = torch.where(vis, e[..., 12] * self.hpmax, self.m_hp)
        self.m_hp.copy_(torch.where(revived, self.hpmax.expand(n, 3), mh))
        # 見えない敵の推定位置
        guess = self.guess(pos, face, alive, now, obs)
        if self.oracle is not None:      # 診断専用（大会では使わない）: 本当の位置（青側のときだけ正しい）
            guess = self.oracle.pos[:, 3:6].clone()
        epos = torch.where(vis[..., None], vpos, guess)
        efacev = torch.where(vis[..., None], e[..., 8:10], torch.zeros_like(e[..., 8:10]))
        dz = self.brain.zone - epos
        eface = torch.where(vis, torch.atan2(efacev[..., 1], efacev[..., 0]), torch.atan2(dz[..., 1], dz[..., 0]))
        evel = torch.where(vis[..., None], e[..., 10:12] * 3, torch.zeros_like(pos))
        ehp = torch.where(vis, e[..., 12] * self.hpmax, self.m_hp)
        eshield = torch.where(vis, e[..., 13] * 320, torch.full_like(ehp, 320.0)) * self.g_only
        eshield_up = vis & (e[..., 14] > 0.5)
        ereload = torch.where(vis & (e[..., 15] > 0.5), torch.full_like(ehp, 0.8), torch.zeros_like(ehp))
        cat = lambda a, b: torch.cat([a, b], 1)
        S['pos'] = cat(pos, epos)
        S['vel'] = cat(vel, evel)
        S['dash_dir'] = torch.zeros(n, 6, 2, device=dv)
        S['face'] = cat(face, eface)
        S['hp'] = cat(hp, torch.where(ealive, ehp, torch.zeros_like(ehp)))
        S['respawn'] = cat(respawn, erespawn)
        S['alive'] = cat(alive, ealive)
        S['deaths'] = cat(deaths, self.m_deaths)
        S['ammo'] = cat(ammo, self.mag.expand(n, 3))
        S['reload_t'] = cat(reload_t, ereload)
        S['fire_t'] = cat(fire_t, torch.zeros_like(ehp))
        S['ability_t'] = cat(ability_t, torch.zeros_like(ehp))
        S['shield'] = cat(shield, eshield)
        S['shield_idle'] = torch.full((n, 6), 1.0, device=dv)
        S['dash_t'] = cat(dash_t, torch.zeros_like(ehp))
        S['shield_up'] = cat(shield_up, eshield_up)
        S['crate_hp'] = obs['crates'].float() * G.CRATE_HP
        b = obs['barriers'].float()
        on = b[..., 4] > 0
        cx, cy = b[..., 1] * MW, b[..., 2] * MH
        tall = b[..., 3] > 0.5
        hw = torch.where(tall, 0.12, 0.7)
        hh = torch.where(tall, 0.7, 0.12)
        rect = torch.stack([cx - hw, cy - hh, cx + hw, cy + hh], -1)
        S['bar_rect'] = torch.where(on[..., None], rect, K.far4.expand(n, 2, 4))
        S['bar_hp'] = b[..., 4] * G.BARRIER_HP
        S['bar_t'] = b[..., 5] * G.BARRIER_TIME
        S['pack_t'] = (1 - obs['packs'].float()) * 7.5
        # 弾
        B = self.NB
        bl = obs['bullets'].float()
        nb = bl.shape[1]
        bon = bl[..., 5] > 0.5
        bp = bl[..., 0:2] * sc
        bv = bl[..., 2:4] * 24
        spd = bv.norm(dim=-1)
        role = torch.where(spd > 19, 0, torch.where(spd < 14, 1, 2))
        dmg = self.bdmg[role]
        rng = self.brng[role]
        pad = lambda x, v=0: torch.cat([x, torch.full((n, B - nb) + x.shape[2:], v, dtype=x.dtype, device=dv)], 1)
        S['b_pos'] = pad(bp)
        S['b_vel'] = pad(bv)
        S['b_alive'] = pad(bon, False)
        S['b_team'] = pad((bl[..., 4] > 0.5).long())
        S['b_dmg'] = pad(dmg)
        S['b_left'] = pad(rng * 0.6)
        S['b_brawl'] = pad(role == 1, False)
        gl = obs['glob'].float()
        S['gauge'] = gl[:, 0:2] * 100
        S['owner'] = torch.where(gl[:, 2] > 0.5, 0, torch.where(gl[:, 3] > 0.5, 1, torch.where(gl[:, 4] > 0.5, 2, -1)))
        S['t'] = (gl[:, 6] * 120 / G.DT).round()
        S['done'] = torch.zeros(n, dtype=torch.bool, device=dv)
        S['winner'] = torch.full((n,), -2, dtype=torch.long, device=dv)
        SIM.vision(K, S)
        # 自分たちから見えている敵は obs のとおりに
        v = S['vis'].clone()
        v[:, 0, 3:] = vis
        S['vis'] = v
        return S

    def guess(self, pos, face, alive, now, obs):
        """見えない敵の推定位置 (n,3,2)"""
        n, dv = self.n, self.dev
        seen_after = self.m_seen_t >= self.m_alive_t
        base = torch.where(seen_after[..., None], self.m_pos, self.spawn_e.expand(n, 3, 2))
        t0 = torch.where(seen_after, self.m_seen_t, self.m_alive_t)
        el = (now[:, None] - t0).clamp(min=0)
        L = el * self.spd * 0.75
        # 部屋の中心へ（相手から見た目的地 = チーム 1 の流れ場）
        p = base
        path = [p]
        goal = self.goal_zone
        for i in range(16):
            stepl = (L - 0.5 * i).clamp(0, 0.5)
            v, dg = self.brain.to_goal(p, 1, goal)
            stepl = torch.where(dg < 1.3, torch.zeros_like(stepl), stepl)
            p = p + v * stepl[..., None]
            path.append(p)
        P = torch.stack(path, 2)                                       # (n,3,17,2)
        # こちらから見える点は使わない（後ろの点から順に、最初に見えない点）
        K = self.K
        rects = torch.cat([K.walls.expand(n, -1, 4),
                           torch.where((obs['crates'] > 0)[..., None], K.crate_r.expand(n, -1, 4), K.far4.expand(n, K.C, 4))], 1)
        a = pos[:, None, None, :, None]                                # (n,1,1,3,1,2)
        q = P[:, :, :, None, None]                                     # (n,3,17,1,1,2)
        t = SIM.seg_aabb(a.expand(n, 3, 17, 3, 1, 2), q.expand(n, 3, 17, 3, 1, 2), rects[:, None, None, None])
        los = ~(t < 0.999).any(-1)                                     # (n,3,17,3)
        d = P[:, :, :, None] - pos[:, None, None]
        dist = d.norm(dim=-1)
        th = torch.atan2(d[..., 1], d[..., 0])
        cone = (SIM.angwrap(th - face[:, None, None]).abs() < math.radians(75)) | (dist < 2.2)
        seen = (los & cone & (dist < 11.0) & alive[:, None, None]).any(-1)   # (n,3,17)
        idx = self.idx17
        score = torch.where(seen, torch.full_like(idx.expand(n, 3, 17), -1.0), idx.expand(n, 3, 17))
        best = score.argmax(-1)
        allseen = seen.all(-1)
        out = P.gather(2, best[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        return torch.where(allseen[..., None], self.spawn_e.expand(n, 3, 2), out)

    # ---------- 先読み ----------
    def candidates(self):
        """(n,C,3) の目的地と構え。0 番 = 今の作戦、続いて一覧、残りは今の作戦を 1 人だけ変えたもの"""
        n, C, dv = self.n, self.C, self.dev
        L = self.lib_g.shape[0]
        g = torch.empty(n, C, 3, dtype=torch.long, device=dv)
        s = torch.empty(n, C, 3, device=dv)
        g[:, 0], s[:, 0] = self.cur_g, self.cur_s
        g[:, 1:1 + L] = self.lib_g
        s[:, 1:1 + L] = self.lib_s
        R = C - 1 - L
        gm = self.cur_g[:, None].expand(n, R, 3).clone()
        sm = self.cur_s[:, None].expand(n, R, 3).clone()
        who = torch.randint(0, 3, (n, R), device=dv)
        M = self.role_goals.shape[1]
        newg = self.role_goals[who, torch.randint(0, M, (n, R), device=dv)]
        news = (torch.rand(n, R, device=dv) < 0.6).float()
        oh = torch.nn.functional.one_hot(who, 3).bool()
        gm = torch.where(oh, newg[..., None].expand(-1, -1, 3), gm)
        sm = torch.where(oh, news[..., None].expand(-1, -1, 3), sm)
        g[:, 1 + L:] = gm
        s[:, 1 + L:] = sm
        if self.FIX_G:
            g[:, :, 2] = W['zone']
            s[:, :, 2] = 1.0
        return g, s

    def value(self, S):
        K = self.K
        hpf = S['hp'].clamp(min=0) / K.p['hp']
        a = S['alive'].float()
        per = a * (10 + 10 * hpf) - (1 - a) * (5 + 2 * S['respawn'])
        v = self.W_GAUGE * (S['gauge'][:, 0] - S['gauge'][:, 1]) + self.W_HP * (per[:, :3].sum(1) - per[:, 3:].sum(1))
        # 部屋をどちらが押さえそうか: 生きている一番近い人の道のり（倒されていれば 復活までの時間ぶん遠い）
        dz = self.brain.dist_to[0, W['zone']][self.brain.cell_of(S['pos'])]
        dz = torch.where(S['alive'], dz, 6.0 + 2.2 * S['respawn'])
        near0, near1 = dz[:, :3].amin(1), dz[:, 3:].amin(1)
        v = v + self.W_ZONE * torch.tanh((near1 - near0) / 2.5)
        inz = (S['alive'] & ((S['pos'] - K.zone).norm(dim=-1) < G.ZONE_R)).float()
        v = v + self.W_IN * (inz[:, :3].sum(1) - inz[:, 3:].sum(1))
        # 先読みの最後に部屋を単独で押さえている側は、この先もしばらくゲージが進む
        v = v + self.W_OWN * ((S['owner'] == 0).float() - (S['owner'] == 1).float())
        fin = S['done']
        v = v + fin.float() * ((S['winner'] == 0).float() - (S['winner'] == 1).float()) * 100
        return v

    def _build_body(self):
        self.S_root = self.build(self.obs_buf)
        self.update_model(self.S_root, self.obs_buf)

    def enemy_actions(self, S, idx):
        """相手役 MODELS の手（チーム 1）。idx (N,) で行ごとに選ぶ。
        作戦係の相手役は作戦が違うだけなので 1 回の計算にまとめる"""
        ab = self.brain.act(S, 1, self.model_g[idx], self.model_s[idx])
        if 'base' not in self.MODELS:
            return ab
        a0 = self.brain.base_act(S, 1)
        sel = idx == self.MODELS.index('base')
        return {k: torch.where(sel.view(-1, *([1] * (v.dim() - 1))), a0[k], v) for k, v in ab.items()}

    def update_model(self, S, obs):
        """相手役ごとに「1 手前の盤面での予測」と「今の実際の動き・向き」を比べ、ずれの小さい相手役を試合ごとに選ぶ"""
        e = obs['enemy'].float()
        vis = (e[..., 0] > 0.5) & (e[..., 1] > 0.5)
        vobs = S['vel'][:, 3:6] / self.espeed[None, :, None]
        fobs = S['face'][:, 3:6]
        both = vis & self.p_vis                                          # 前も今も見えている敵
        err = (self.p_mv - vobs[:, None]).norm(dim=-1) + 0.5 * SIM.angwrap(self.p_face - fobs[:, None]).abs()
        E = (err * both[:, None]).sum(-1) / both.sum(-1, keepdim=True).clamp(min=1)    # (n,M)
        anyv = both.any(1, keepdim=True)
        self.m_err.copy_(torch.where(anyv, 0.97 * self.m_err + 0.03 * E, self.m_err))
        self.m_sel.copy_(self.m_err.argmin(1))
        # 次の手のための予測
        mvs, fcs = [], []
        face = S['face'][:, 3:6]
        turn = self.K.p['turn'][3:6] * G.DT
        for spec in self.MODELS:
            if spec == 'base':
                a = self.brain.base_act(S, 1)
            else:
                a = self.brain.act(S, 1, self.en_g[spec].expand(self.n, 3), self.en_s[spec].expand(self.n, 3))
            mv = a['move']
            mvs.append(mv / mv.norm(dim=-1, keepdim=True).clamp(min=1.0))
            fcs.append(SIM.angwrap(face + SIM.angwrap(a['aim'] - face).clamp(-turn, turn)))
        self.p_mv.copy_(torch.stack(mvs, 1))
        self.p_face.copy_(torch.stack(fcs, 1))
        self.p_vis.copy_(vis)

    def _act_body(self):
        self.a_out = self.brain.act(self.S_root, 0, self.cur_g, self.cur_s)

    def _search_body(self):
        n, C, E = self.n, self.C, self.NE
        g, s = self.candidates()
        # 並び: 試合 → 候補 → 相手の想定
        S = {k: v.repeat_interleave(C * E, 0) for k, v in self.S_root.items()}
        pg = g.repeat_interleave(E, 1).reshape(-1, 3)
        ps = s.repeat_interleave(E, 1).reshape(-1, 3)
        eg = self.en_g[:E].repeat(n * C, 1)
        es = self.en_s[:E].repeat(n * C, 1)
        msel = self.m_sel.repeat_interleave(C * E, 0)
        for _ in range(self.H):
            a0 = self.brain.act(S, 0, pg, ps)
            if self.ENEMY == 'base':
                a1 = self.brain.base_act(S, 1)
            elif self.ENEMY == 'auto':
                a1 = self.enemy_actions(S, msel)
            else:
                a1 = self.brain.act(S, 1, eg, es)
            S = SIM.step(self.K, S, BR.merge6(a0, a1), fast=self.FAST)
        ve = self.value(S).reshape(n, C, E)
        v = (1 - self.PESS) * ve.mean(-1) + self.PESS * ve.amin(-1)
        v = v + self.stick_vec
        best = v.argmax(1)
        if not self.DRY:
            self.cur_g.copy_(g[self.ar_n, best])
            self.cur_s.copy_(s[self.ar_n, best])
        self.last_v = v

    def _capture(self, fn):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        saved = [t.clone() for t in self._mem()]
        with torch.cuda.stream(st):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        for t, s in zip(self._mem(), saved):
            t.copy_(s)
        return g

    def _mem(self):
        return [self.m_pos, self.m_seen_t, self.m_alive_t, self.m_hp, self.m_prev_alive, self.m_deaths, self.cur_g, self.cur_s,
                self.m_err, self.m_sel, self.p_mv, self.p_face, self.p_vis]

    @torch.no_grad()
    def act(self, obs):
        replan = self.SEARCH and self.k % self.REPLAN == 0
        if self.g_step is None:
            self.obs_buf = {k: v.clone() for k, v in obs.items() if torch.is_tensor(v)}
            self.stick_vec = torch.zeros(1, self.C, device=self.dev)
            self.stick_vec[0, 0] = self.STICK
            if self.dev.type == 'cuda' and self.GRAPH:
                self.g_step = self._capture(self._build_body)
                self.g_search = self._capture(self._search_body) if self.SEARCH else None
                self.g_act = self._capture(self._act_body)
            else:
                self.g_step = 'eager'
        for k, v in self.obs_buf.items():
            v.copy_(obs[k])
        if self.g_step == 'eager':
            self._build_body()
            if replan:
                self._search_body()
            self._act_body()
        else:
            self.g_step.replay()
            if replan:
                self.g_search.replay()
            self.g_act.replay()
        self.k += 1
        return {k: v.clone() for k, v in self.a_out.items()}
