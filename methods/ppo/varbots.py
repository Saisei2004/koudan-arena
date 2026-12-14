"""学習用の練習相手：基準ボットの作戦違い（学習時だけ使う。大会の選手には入らない）。

style 0 = 基準ボットそのまま
style 1 = 回り込み（射手は北の通路の陣地、突撃は南の細道から南の扉、盾は部屋）
style 2 = 突撃型（見えている敵へ全員で寄る。いなければ部屋）
style 3 = 北集中（盾と射手が北の扉から、突撃は南）
2・3 は特技も使う（突撃は間合い 2.5〜5m で突進、射手は近寄られたら転がる、盾は敵が見えたら防壁）
"""
import math

import torch

import api
import venv as V

MW, MH = api.MW, api.MH


class VarBot(api.BaselineBot):
    def __init__(self, n, device='cuda', nav=None):
        super().__init__(n, device, nav)
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=self.dev)  # noqa: E731
        z = t(api.ZONE)
        base = self.goals
        flank = torch.stack([t([5.4, 8.45]), t([7.6, 2.6]), z])
        north = torch.stack([t([7.0, 7.55]), t([7.6, 2.6]), t([8.0, 7.1])])
        self.G = torch.stack([base, flank, base, north])                       # (4,3,2)

    def act(self, obs, style):
        s, e = obs['self'], obs['enemy']
        n = s.shape[0]
        sc = torch.tensor([MW, MH], device=self.dev)
        pos = s[..., :2] * sc
        face = torch.atan2(s[..., 3], s[..., 2])
        vis = e[..., 0] > 0.5
        epos = e[..., 6:8] * sc
        evel = e[..., 10:12] * 3
        d = (epos[:, None] - pos[:, :, None]).norm(dim=-1)
        d = torch.where(vis[:, None], d, torch.full_like(d, 99.0))
        dmin, k = d.min(-1)
        tp = epos.gather(1, k[..., None].expand(-1, -1, 2))
        tv = evel.gather(1, k[..., None].expand(-1, -1, 2))
        spd = torch.tensor([api.ROLE[r]['bullet_speed'] for r in api.ROLES], device=self.dev)
        rng = torch.tensor([api.ROLE[r]['bullet_range'] for r in api.ROLES], device=self.dev)
        lead = tp + tv * (dmin / spd)[..., None] * 0.8
        aim_t = torch.atan2(lead[..., 1] - pos[..., 1], lead[..., 0] - pos[..., 0])
        has = dmin < 98
        goal = self.G[style]                                                   # (n,3,2)
        # 北集中・回り込みの突撃は、南の扉に着いたら部屋へ。占拠が始まって 25 秒たったら全員部屋へ
        tsec = obs['glob'][:, 6] * 120
        zone = torch.tensor(api.ZONE, device=self.dev)
        late = (tsec > 30)[:, None].expand(n, 3)
        near_wp = (goal - pos).norm(dim=-1) < 0.6
        goal = torch.where((late | near_wp)[..., None] & (style > 0)[:, None, None], zone.expand(n, 3, 2), goal)
        chase = (style == 2)[:, None] & has
        goal = torch.where(chase[..., None], tp, goal)
        mv = self.nav.direction(pos, goal)
        near_goal = (goal - pos).norm(dim=-1) < 0.4
        mv = torch.where((near_goal & ~chase)[..., None], torch.zeros_like(mv), mv)
        mv_ang = torch.atan2(mv[..., 1], mv[..., 0])
        aim = torch.where(has, aim_t, torch.where(near_goal, torch.zeros_like(mv_ang), mv_ang))
        aim_err = V.angwrap(aim - face).abs()
        fire = has & (aim_err < 0.15) & (dmin < rng * 0.95)
        guard_close = has[:, 2] & (dmin[:, 2] < 3.0)
        shield = torch.zeros(n, 3, dtype=torch.bool, device=self.dev)
        shield[:, 2] = has[:, 2] & ~guard_close
        fire[:, 2] = fire[:, 2] & ~shield[:, 2]
        reload = (~has) & (s[..., 9] < 0.99)
        ab_ok = (style >= 2)[:, None].expand(n, 3)
        ability = torch.zeros(n, 3, dtype=torch.bool, device=self.dev)
        ability[:, 1] = has[:, 1] & (dmin[:, 1] > 2.5) & (dmin[:, 1] < 5.0)
        ability[:, 0] = has[:, 0] & (dmin[:, 0] < 3.0)
        ability[:, 2] = has[:, 2] & (dmin[:, 2] < 6.0) & (dmin[:, 2] > 3.0)
        ability = ability & ab_ok
        to_t = tp - pos
        to_t = to_t / to_t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        side = torch.stack([-to_t[..., 1], to_t[..., 0]], -1)
        dash = torch.where(torch.arange(3, device=self.dev).view(1, 3, 1) == 0, side, to_t)
        dash = torch.where(has[..., None], dash, mv)
        return {'move': mv, 'aim': aim, 'fire': fire, 'ability': ability, 'shield': shield, 'reload': reload,
                'dash_dir': dash}
