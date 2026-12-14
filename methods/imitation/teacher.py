"""手本（ルールベース）。観測だけから、common の「選択肢」を出す。記憶を持たない（真似しやすいように）。

作戦（青から見て）
  盾    部屋の中心に居座る。射線の通る敵に盾を向け、近寄られたら盾を下ろして撃つ。遠い射手には防壁
  射手  決めた陣地から先読みで撃つ。近寄られたら離れて転がる。弾が来たら横へ避ける。弾が切れたら下がる
  突撃  射手を優先して寄り、間合いで突進して撃つ。盾の正面は避けて横へ回る
  共通  体力が減ったら回復へ。相手が部屋を占拠しているときは全員で部屋へ
"""
import math

import torch

import api
import venv as V
from common import (Ctx, decode, NMOVE, M_STOP, M_RAW, M_GOAL, M_CHASE, M_STRL, M_STRR, M_AWAY, M_DODGE,
                    TURN, RNG, DT)

DEFAULT = dict(s_still=1, b_hunt=False, s_post=10, s_post_late=10, b_route='zone', g_goal=0, s_heal=0.45, b_heal=0.4, g_heal=0.3,
               s_tol=0.25, g_dist_shield=3.0, b_engage=0.0, all_in=True, s_dodge=True, b_dodge=True, g_barrier=4.0)


class Teacher:
    name = 'teacher'

    def __init__(self, n, device='cuda', nav=None, cfg=None):
        self.n, self.dev = n, torch.device(device)
        self.nav = nav or api.Nav(device)
        self.cfg = dict(DEFAULT, **(cfg or {}))

    def reset(self, mask):
        pass

    @torch.no_grad()
    def act(self, obs):
        ctx = Ctx(obs, self.nav)
        return decode(ctx, self.options(ctx))

    def options(self, c):
        cfg = self.cfg
        n, dv = c.n, c.dev
        L = lambda v: torch.full((n,), v, dtype=torch.long, device=dv)
        role = torch.arange(3, device=dv)
        # 狙える敵
        shoot = c.los                                                     # (n,i,j)
        d = c.dist
        # 盾の正面に自分がいる
        to_me = torch.atan2(-c.dvec[..., 1], -c.dvec[..., 0])               # 敵 j から自分 i への向き
        g_front = c.eshield_up[:, None, :] & (V.angwrap(to_me - c.eface[:, None, :]).abs() < 1.1)
        isS = (role == 0)[None, None, :]
        isB = (role == 1)[None, None, :]
        score = torch.zeros_like(d)
        score[:, 0] = d[:, 0] + 4 * c.ehp - 4 * (isB[:, 0] & (d[:, 0] < 5)).float() + 6 * g_front[:, 0].float()
        score[:, 1] = d[:, 1] - 2.5 * isS[:, 0].float() + 5 * g_front[:, 1].float()
        score[:, 2] = d[:, 2] - 2.0 * (isB[:, 0] & (d[:, 2] < 4)).float()
        score = torch.where(shoot, score, torch.full_like(score, 1e3))
        tj = score.argmin(-1)                                             # (n,3)
        has = shoot.any(-1)
        td = d.gather(2, tj[..., None])[..., 0]
        tdef = lambda x: x.gather(1, tj) if x.dim() == 2 else None
        # 分かっている一番近い敵
        dk = torch.where(c.eknown[:, None], d, torch.full_like(d, 99.0))
        kd, kj = dk.min(-1)
        fresh = c.eage.gather(1, kj) < 3.0
        # 共通
        g = c.glob
        enemy_zone = (g[:, 3] > 0.5) | (g[:, 4] > 0.5)
        behind = g[:, 1] > g[:, 0] + 0.05
        crisis = (enemy_zone & (g[:, 1] > 0.3)) | (g[:, 1] > 0.6)
        tsec = c.t
        zone = torch.tensor([8.0, 5.0], device=dv)
        dz = (c.pos - zone).norm(dim=-1)
        packs = c.obs['packs'] > 0.5                                       # (n,2)
        pk = torch.tensor([[8.0, 9.25], [8.0, 0.65]], device=dv)
        dp = (c.pos[:, :, None] - pk[None, None]).norm(dim=-1)
        dp = torch.where(packs[:, None], dp, torch.full_like(dp, 99.0))
        pmin, pj = dp.min(-1)
        pack_goal = M_GOAL + 6 + pj                                        # 6=北, 7=南
        nearest_close = torch.where(c.ealive[:, None] & c.evis[:, None], d, torch.full_like(d, 99.0)).min(-1)[0]
        dodge_dir, dodge_has = c.bullet_threat()

        move = torch.zeros(n, 3, dtype=torch.long, device=dv)
        aim = torch.zeros(n, 3, dtype=torch.long, device=dv)
        fire = torch.zeros(n, 3, dtype=torch.bool, device=dv)
        abil = torch.zeros_like(fire)
        shield = torch.zeros_like(fire)
        reload = torch.zeros_like(fire)

        # 狙い（共通）: 撃てる敵 > 新しい情報の敵 > 進む向き
        aim = torch.where(has, tj + 1, torch.where(fresh & (kd < 9), kj + 1, torch.zeros_like(aim)))
        # 撃つか
        face_next = c.face + V.angwrap(self._aim_angle(c, tj) - c.face).clamp(
            -torch.tensor(TURN, device=dv) * DT, torch.tensor(TURN, device=dv) * DT)
        err = V.angwrap(self._aim_angle(c, tj) - face_next).abs()
        tol = torch.stack([torch.maximum(torch.full_like(td, 0.02), torch.atan(cfg['s_tol'] / td.clamp(min=0.3)))[:, 0],
                           torch.full_like(td[:, 1], 0.25),
                           torch.maximum(torch.full_like(td, 0.06), torch.atan(0.3 / td.clamp(min=0.3)))[:, 2]], 1)
        rng = torch.tensor(RNG, device=dv)
        ready = c.can_fire & (c.ammo > 0) & ~c.reloading & c.alive
        fire = has & (err < tol) & (td < rng * torch.tensor([0.95, 0.92, 0.95], device=dv)) & ready
        reload = ~has & (c.ammo < 0.999) & ~c.reloading

        # ---------- 射手 ----------
        i = 0
        hS = has[:, i]
        post = torch.where(tsec > 8, L(M_GOAL + cfg['s_post_late']), L(M_GOAL + cfg['s_post']))
        post = torch.where(crisis, L(M_GOAL + cfg.get('s_crisis', 10)), post)
        if cfg.get('s_stage'):
            post = torch.where(c.pos[:, i, 0] < 5.2, L(M_GOAL + 1), post)
        low = (c.hp[:, i] < cfg['s_heal']) & (pmin[:, i] < 8)
        mS = torch.where(low, pack_goal[:, i], post)
        strafe = torch.where(torch.sin(tsec * 1.7) > 0, L(M_STRL), L(M_STRR))
        engage = torch.where(c.reloading[:, i] | (c.ammo[:, i] <= 0), L(M_AWAY), strafe)
        engage = torch.where(low & ~c.reloading[:, i], engage, engage)
        close = nearest_close[:, i] < 4.0
        engage = torch.where(close, L(M_AWAY), engage)
        if cfg['s_dodge']:
            engage = torch.where(dodge_has[:, i] & ~close, L(M_DODGE), engage)
        if cfg.get('s_still'):
            engage = torch.where(close | (dodge_has[:, i] & bool(cfg['s_dodge'])), engage, mS)
        mS = torch.where(hS, engage, mS)
        move[:, i] = mS
        abil[:, i] = hS & close & (nearest_close[:, i] < 3.0) & (c.abil[:, i] <= 0)

        # ---------- 突撃 ----------
        i = 1
        hB = has[:, i] & ((td[:, i] < cfg['b_engage']) | (tj[:, i] == 0))
        gf = g_front[:, i].gather(1, tj[:, i:i + 1])[:, 0]
        mB = torch.where(gf & (td[:, i] < 4.5), torch.where(torch.sin(tsec * 0.9) > 0, L(M_STRL), L(M_STRR)), L(M_CHASE))
        mB = torch.where(c.reloading[:, i] & (td[:, i] < 3.0), L(M_AWAY), mB)
        if cfg['b_dodge']:
            mB = torch.where(dodge_has[:, i] & (td[:, i] > 4.0), L(M_DODGE), mB)
        lowB = (c.hp[:, i] < cfg['b_heal']) & (pmin[:, i] < 8)
        if cfg['b_route'] == 'south':
            x = c.pos[:, i, 0]
            route = torch.where(x < 4.5, L(M_GOAL + 9), torch.where(x < 7.0, L(M_GOAL + 3), L(M_GOAL + 0)))
        else:
            route = L(M_GOAL + cfg.get('b_goal', 0))
            if cfg.get('b_stage'):
                route = torch.where(c.pos[:, i, 0] < 5.2, L(M_GOAL + 1), route)
        if cfg.get('b_hunt', True):
            route = torch.where(fresh[:, i] & (kd[:, i] < 6), L(M_CHASE), route)
        route = torch.where(crisis, L(M_GOAL + 0), route)
        route = torch.where(lowB, pack_goal[:, i], route)
        move[:, i] = torch.where(hB, mB, route)
        abil[:, i] = hB & (td[:, i] > 2.3) & (td[:, i] < 5.0) & ~gf & (c.abil[:, i] <= 0) & \
            (V.angwrap(self._aim_angle(c, tj)[:, i] - c.face[:, i]).abs() < 0.5)
        # 突撃の撃つ: 近いときだけ
        fire[:, i] = fire[:, i] & (td[:, i] < 3.3)

        # ---------- 盾 ----------
        i = 2
        hG = has[:, i]
        lowG = (c.hp[:, i] < cfg['g_heal']) & (pmin[:, i] < 6) & ~crisis
        gg = L(M_GOAL + cfg['g_goal'])
        if cfg.get('g_stage'):
            gg = torch.where(c.pos[:, i, 0] < 5.2, L(M_GOAL + 1), gg)
        mG = torch.where(lowG, pack_goal[:, i], gg)
        close_threat = nearest_close[:, i] < cfg['g_dist_shield']
        sh = hG & ~close_threat & (c.shield[:, i] > 0.12)
        shield[:, i] = sh
        fire[:, i] = fire[:, i] & ~sh
        move[:, i] = mG
        tS = tj[:, i] == 0
        abil[:, i] = hG & tS & (td[:, i] > cfg['g_barrier']) & (dz[:, i] < 1.5) & (c.abil[:, i] <= 0)

        # 生きていないときは止まる
        move = torch.where(c.alive, move, L(M_STOP)[:, None].expand(-1, 3))
        return {'move': move, 'aim': aim, 'fire': fire, 'ability': abil, 'shield': shield, 'reload': reload}

    @staticmethod
    def _aim_angle(c, tj):
        lead = c.lead_ang.gather(2, tj[..., None])[..., 0]
        return lead
