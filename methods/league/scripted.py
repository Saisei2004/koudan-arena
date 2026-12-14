"""リーグの最初の顔ぶれ用の手書き作戦（選択の形で出す。下回りは league_core.Core.low_level）。
学習の練習相手としてだけ使う（大会の選手ではない）。"""
import torch

import league_core as LC

# WPS の番号
ZONE, DOOR_W, PERCH_MID, PERCH_N, N_DOOR, S_DOOR, S_MID, PACK_N, PACK_S, RETREAT, E_DOOR, N_LANE = range(12)
PLANS = {   # 射手, 突撃, 盾 の最初の行き先（着いたら部屋の中心へ。射手は陣取ったまま）
    'front': (PERCH_MID, DOOR_W, DOOR_W),
    'split': (PERCH_N, S_DOOR, ZONE),
    'north': (PERCH_N, S_DOOR, N_DOOR),
    'rush': (ZONE, ZONE, ZONE),
    'south': (PERCH_MID, S_DOOR, S_DOOR),
    'hold': (DOOR_W, ZONE, ZONE),
}
PLAN_NAMES = list(PLANS)
PLAN_TABLE = torch.tensor([PLANS[k] for k in PLAN_NAMES])
ENGAGE = torch.tensor([10.0, 5.0, 6.5])


class Scripted:
    def __init__(self, plan, device, core, careful=True):
        self.plan = plan
        self.core = core
        self.dev = torch.device(device)
        self.first = torch.tensor(PLANS[plan], device=self.dev)
        self.engage = ENGAGE.to(self.dev)
        self.careful = careful
        self.table = PLAN_TABLE.to(self.dev)

    @torch.no_grad()
    def choose(self, obs, plan_idx=None):
        s = obs['self']
        n = s.shape[0]
        pos, face, vis, known, epos, evel = self.core.parse(obs)
        d = (epos[:, None] - pos[:, :, None]).norm(dim=-1)                 # (n,3,3)
        dv = torch.where(vis[:, None], d, torch.full_like(d, 99.0))
        dk = torch.where(known[:, None], d, torch.full_like(d, 99.0))
        # 射手を優先して狙う（距離に少し上乗せして比べる）
        prio = torch.tensor([0.0, 1.0, 2.5], device=self.dev)
        dmin_v, tv = (dv + prio).min(-1)
        dmin_k, tk = (dk + prio).min(-1)
        has_v = dmin_v < 90
        tgt = torch.where(has_v, tv, torch.where(dmin_k < 90, tk, torch.full_like(tk, 3)))
        dist_t = d.gather(-1, tgt.clamp(max=2)[..., None]).squeeze(-1)
        t = obs['glob'][:, 6:7] * 120
        wp = self.first.expand(n, 3) if plan_idx is None else self.table[plan_idx]
        hold = (plan_idx == PLAN_NAMES.index('hold'))[:, None] if plan_idx is not None else torch.full((n, 1), self.plan == 'hold', device=self.dev)
        wpos = self.core.wps[wp]
        arrived = (wpos - pos).norm(dim=-1) < 0.8
        threat = (obs['glob'][:, 3:4] > 0.5) | (obs['glob'][:, 1:2] > obs['glob'][:, 0:1] + 0.05)
        go_zone = (arrived | (t > 14) | threat) & (torch.arange(3, device=self.dev) != 0)
        go_zone = go_zone | (threat & ~has_v[:, 0:1] & (torch.arange(3, device=self.dev) == 0))
        mv = torch.where(go_zone, torch.full_like(wp, 9 + ZONE), 9 + wp)
        engaged = has_v & (dist_t < self.engage)
        # 交戦中: 射手は止まって撃つ、突撃は近づく、盾は部屋へ向かい続ける
        mv = torch.where(engaged & (torch.arange(3, device=self.dev) == 0), torch.zeros_like(mv), mv)
        mv = torch.where(engaged & (torch.arange(3, device=self.dev) == 1) & ~hold, torch.full_like(mv, 21), mv)
        hp = s[..., 6]
        if self.careful and self.plan != 'hold':
            low = hp < 0.35
            pack_ok = obs['packs']
            near_n = pos[..., 1] > 5
            pk = torch.where(near_n, torch.full_like(mv, 9 + PACK_N), torch.full_like(mv, 9 + PACK_S))
            avail = torch.where(near_n, pack_ok[:, 0:1].expand(-1, 3), pack_ok[:, 1:2].expand(-1, 3)) > 0.5
            mv = torch.where(low & avail, pk, mv)
            mv = torch.where(low & ~avail & engaged & (dist_t < 3), torch.full_like(mv, 22), mv)
        fire = torch.ones_like(mv)
        ammo = s[..., 9]
        reload = (~has_v & (ammo < 0.99)).long()
        shield = torch.zeros_like(mv)
        shield[:, 2] = (has_v[:, 2] & (dist_t[:, 2] > 3.0)).long()
        abil = torch.zeros_like(mv)
        abil[:, 1] = (engaged[:, 1] & (dist_t[:, 1] > 2.5) & (dist_t[:, 1] < 5)).long()
        abil[:, 0] = (has_v[:, 0] & (dist_t[:, 0] < 3)).long()
        # 盾の防壁は自分の進路もふさぐので使わない
        # 射手が近寄られたら離れる
        flee_s = has_v[:, 0] & (dist_t[:, 0] < 3)
        mv[:, 0] = torch.where(flee_s, torch.full_like(mv[:, 0], 22), mv[:, 0])
        off = torch.full_like(mv, 2)
        return torch.stack([mv, tgt, off, fire, abil, shield, reload], -1)


class ScriptedPolicy:
    """api.play で使える形（確認用）"""

    def __init__(self, n, device, plan='front'):
        self.core = LC.Core(device)
        self.s = Scripted(plan, device, self.core)

    def reset(self, mask):
        pass

    def act(self, obs):
        return self.core.low_level(obs, self.s.choose(obs))
