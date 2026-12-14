# codeevo の提出物。元の候補: g070（コード g051 ＋ 数の調整 17 個）。build.py で自動生成。
"""g051: g040 に防壁の置き方（射手の射線・東の扉）と盾の向き・回復待ち・射手の盾裏をスイッチで追加（既定は全部切で g040 と同じ動き）。"""
PARENT = 'g040'
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codeevo_common import (BRANGE, BSPEED, Geo, angwrap, dodge_vec, get_mynav, heading, lead, unit, unpack)  # noqa: E402

PARAMS = dict(
    hold_S=(6.6, 3.7), hold_B=(7.4, 5.6), hold_G=(7.8, 5.0),
    chase_B=5.0,          # 突撃が持ち場から離れて追う距離
    heal_thr=0.35,        # これ以下で回復へ
    fire_tol=0.10,        # 撃つ角度の許容（rad、遠距離はさらに狭める）
    shield_close=2.6,     # この距離より近い敵には盾を下ろして撃つ
    dodge_w=1.0,
    dash_lo=2.2, dash_hi=5.0,
    strafe=0.5,
    g_bul_h=0.45,         # 盾: この秒数以内に当たる弾があれば上げる
    g_aim_w=0.7,          # 盾: 敵の狙いの許容（m、敵の向きの線と自分の距離）
    g_hold=4,             # 盾: 一度上げたら最低この手数は上げ続ける
    g_min=0.12,           # 盾の耐久がこれ以下なら上げない
    g_b_close=3.2,        # 突撃がこれより近いなら盾を下ろして撃つ（散弾は盾に 2 倍）
)
PARAMS.update({'heal_thr': 0.199, 'strafe': 0.566, 'hold_G': [7.94, 5.5], 'dash_lo': 1.818, 'hold_S': [6.65, 3.39], 'chase_B': 4.197, 'fire_tol': 0.172, 'dodge_w': 0.758, 'hold_B': [7.82, 5.38], 'dash_hi': 5.178})
PARAMS.update(dict(
    heal_mid=0.55,        # 円を他の味方が押さえていて、これ以下なら回復へ
    heal_far=4.5,         # その回復がこの距離以内のときだけ
    heal_enemy=3.5,       # これより近くに狙える敵がいるなら行かない
    bul_look=4.0,         # 敵の弾がこの距離以内なら来た方向を見る
    bul_back=0.4,         # 弾の位置からこの秒数ぶん戻った点を見る
    s_watch_pack=1.0,     # 射手は暇なとき回復の道（南／北の扉）を見る（1=する）
    look_S_door=(8.0, 2.7), look_N_door=(8.0, 7.3),
))
PARAMS.update({'hold_B': [8.13, 5.47], 'heal_thr': 0.277, 'dodge_w': 1.032, 'dash_lo': 2.114, 'dash_hi': 7.11, 'strafe': 1.413, 'g_bul_h': 0.479, 'chase_B': 2.345, 'shield_close': 3.095, 'hold_G': [8.27, 5.37], 'fire_tol': 0.325, 'g_min': 0.134, 'g_b_close': 4.7, 'hold_S': [7.08, 3.69], 'g_aim_w': 0.652})
# ---- 移植した動き（スイッチ: 0.0 なら切、0 より大きければ入。既定は全部切＝g033 と同じ） ----
# 1. 押し引き（g021）
PARAMS.update(dict(
    use_push=0.0,           # 人数で勝っている間は押す（射手を前へ、突撃は遠くまで追う）
    push_S=(7.2, 3.8), push_chase_B=6.5,
    use_retake=0.0,         # 相手が円を持つ・取り合いのときは射手と突撃も円へ
    retake_S=(7.3, 4.0), retake_B=(8.0, 5.0),
    use_wait=0.0,           # 人数で負けていて円が空き・自分のものなら突撃は遠くまで追わない
    wait_chase=2.0,         # そのときの突撃の追う距離
    wait_nodash=0.0,        # 0 より大きければそのとき突進もしない
    wait_any=0.0,           # 0 より大きければ円の状態によらず人数負けで待つ
    wait_hp=0.0,            # 待つ間はこの体力以下で回復へ（0 で無効）
    even_chase=-1.0,        # 0 以上なら同数のときの突撃の追う距離
    use_anchor=0.0,         # 円にいる味方が 1 人だけで占拠中・空きなら、その人は円を離れない（追わない・回復に行かない）
    anchor_r=1.6,           # 円の唯一の守り手の突撃は、円の中心からこの距離までの敵だけ追う
    anchor_zr=0.95,         # 「円にいる」とみなす距離
    closer_g=80.0,          # 自分のゲージがこれ以上なら円にいる全員が離れない
))
# 2. 突撃の狩り（g013）
PARAMS.update(dict(
    use_hunt=0.0,           # 自分から撃てないとき、チームが最近見た敵（射手を優先）を狩りに行く
    b_hunt_age=2.0,         # 何秒前までに見た敵か
    b_hunt_zone=4.0,        # 円の中心からこの距離までの敵だけ
    b_hunt_s=-2.0,          # 狩る相手の選び方: 射手への加点（負ほど優先）
    b_s_bonus=-1.0,         # 撃つ相手の選び方: 射手への追加の優先（use_hunt のとき）
    use_b_close=0.0,        # 詰めてから撃つ（散弾は近いほど当たる）
    b_fire_d=2.3,           # この距離まで詰めてから撃つ
    b_fire_far=3.2,         # 弱った敵ならここからでも撃つ
    b_weak=0.35,            # 「弱った敵」の体力割合
    use_b_dash=0.0,         # 突進を g013 式に（弾が十分なときだけ、先読みの点へ、間合い b_dash_lo..hi）
    b_dash_lo=2.4, b_dash_hi=4.2,
    use_b_back=0.0,         # 弾切れ・リロード中で敵が近い、または瀕死で敵が見えている → 下がる（近ければ突進で離れる）
    b_back_d=3.2,           # 弾切れ時にこの距離より近い敵から離れる
    b_low_hp=0.3,           # これ以下で敵が見えていたら下がる
    b_retreat=(6.4, 5.0),   # 下がる先
    b_back_close=1.6,       # 敵がこれより近いと真っすぐ離れる
    b_back_dash=2.0,        # 敵がこれより近いと突進で離れる
))
# 3. 射手の隠れ（g031）
PARAMS.update(dict(
    use_peek=0.0,           # 射手がリロード中・弾切れ・弱って撃てない間は、知っている敵から見えない近くの点へ下がる
    s_low=0.5,              # 体力がこれ以下なら撃てない間は陰に下がる
    s_cover_r=1.6,          # 陰を探す半径（m）
    s_hold_pull=0.3,        # 陰の点を持ち場に近い方へ寄せる重み
    use_s_kill=0.0,         # 射手はあと 1 発で倒せる相手を優先
    s_kill_w=3.0,
    use_s_broll=0.0,        # 射手は見えている突撃が近ければ転がって離れる
    s_b_roll=3.2,
))
# 4. 防壁の置き方と盾の向き（g051 で追加、g023 の防壁を移植・拡張）
PARAMS.update(dict(
    use_bar_s=0.0,          # 防壁を敵の射手の射線に置く（射手の方向を向いてから置く。0.9m 先に置かれる）
    bar_min=3.5,            # 敵の射手がこれより遠いときだけ
    bar_tol=0.25,           # 射手の方向とのずれの許容（rad）
    bar_age=1.5,            # 何秒前までに見た射手か（見えていれば 0）
    bar_b_near=2.5,         # 突撃がこれより近いときは置かない（向きを変えない）
    bar_zone=1.5,           # 盾が円の中心からこの距離以内のときだけ
    bar_old=1.0,            # 防壁のスイッチが入っているとき、親の置き方（遠くの敵を撃てるとき）も残す（1=残す）
    use_bar_door=0.0,       # 東の扉の外に敵がいて近づいているとき、扉の前に立って東を向き、扉を防壁で塞ぐ
    bar_door_stand=(9.4, 5.0),  # 立つ点（東向きで 0.9m 先＝扉の口）
    bar_door_go=1.8,        # 盾が立つ点からこの距離以内のときだけ行く
    bar_door_r=4.5,         # 扉 (10,5) からこの距離以内の敵（扉の外 x>10.1）
    bar_door_age=1.0,       # 何秒前までに見た敵か
    use_g_face=0.0,         # 盾: 一番危ない敵（遠くの射手を優先、突撃は除く）へ盾を向け続け、撃つ相手がいない間もそちらを見る
    g_face_s=3.0,           # 危なさ: 射手への加点
    g_face_far=0.3,         # 危なさ: 遠いほど加点（m あたり）
    g_face_age=1.5,         # 何秒前までに見た敵か
    use_g_regen=0.0,        # 盾の耐久が少ないときは、知っている敵から見えない近くの点（柱の陰）で回復を待つ
    g_regen_lo=0.25,        # これ以下で陰へ
    g_regen_hi=0.7,         # これ以上に戻ったら持ち場へ
    g_cover_r=1.4,          # 陰を探す半径（m）
    g_cover_pull=0.4,       # 陰の点を持ち場に近い方へ寄せる重み
    use_s_behind=0.0,       # 射手は盾の後ろ（危ない敵から見て盾の陰）に立つ
    s_behind_d=1.0,         # 盾からこの距離後ろ
    s_behind_max=3.0,       # その点が射手の持ち場からこの距離以内のときだけ
    s_behind_g=0.3,         # 盾の耐久がこれ以上のときだけ
))


class Policy:
    def __init__(self, n, device='cuda', params=None):
        self.n, self.dev = n, torch.device(device)
        self.P = dict(PARAMS)
        if params:
            self.P.update(params)
        self.geo = Geo(self.dev)
        self.nav = get_mynav(self.dev)
        P = self.P
        self.hold = torch.tensor([P['hold_S'], P['hold_B'], P['hold_G']], device=self.dev)
        self.bspeed = torch.tensor(BSPEED, device=self.dev)
        self.brange = torch.tensor(BRANGE, device=self.dev)
        self.strafe_sign = torch.ones(n, 3, device=self.dev)
        self.g_up = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.t = 0
        # 射手の陰探しの候補（自分からの相対位置、g031）
        ang = torch.arange(8, device=self.dev) * (2 * math.pi / 8) + math.pi / 8
        rr = torch.tensor([0.5, 1.0], device=self.dev) * P['s_cover_r']
        self.c_off = torch.stack([torch.cos(ang)[None] * rr[:, None], torch.sin(ang)[None] * rr[:, None]], -1).reshape(-1, 2)
        self.ehpmax = torch.tensor([110.0, 145.0, 210.0], device=self.dev)
        # 盾の陰探しの候補（g051）
        rg = torch.tensor([0.5, 1.0], device=self.dev) * P['g_cover_r']
        self.g_off = torch.stack([torch.cos(ang)[None] * rg[:, None], torch.sin(ang)[None] * rg[:, None]], -1).reshape(-1, 2)
        self.g_rest = torch.zeros(n, dtype=torch.bool, device=self.dev)

    def reset(self, mask):
        self.g_up[mask] = 0
        self.g_rest[mask] = False

    def act(self, obs):
        P, dv, geo = self.P, self.dev, self.geo
        o = unpack(obs, geo)
        n = o['pos'].shape[0]
        pos, face = o['pos'], o['face']
        self.t += 1
        if self.t % 30 == 0:
            self.strafe_sign = torch.where(torch.rand(n, 3, device=dv) < 0.3, -self.strafe_sign, self.strafe_sign)

        # 見通し（自分の防壁は自分の弾を通す）
        rects = geo.rects(obs, own_barrier=False, enemy_barrier=True)
        epos = o['epos']
        los = geo.los(pos, epos, rects)                                        # (n,3,3)
        shootable = o['evis'][:, None] & o['ealive'][:, None] & los & o['alive'][..., None]
        d = (epos[:, None] - pos[:, :, None]).norm(dim=-1)                    # (n,3,3)

        # 狙う相手: 距離 + 役割の重み + 弱っている敵 + チームで集中
        role_bonus = torch.tensor([[0.0, 1.0, 2.5],    # 射手から: 射手を優先、盾は後回し
                                   [-1.5, 0.0, 2.0],   # 突撃から
                                   [-1.0, -0.5, 1.0]], device=dv)
        if P['use_hunt'] > 0:
            role_bonus[1, 0] = role_bonus[1, 0] + P['b_s_bonus']
        score = d + role_bonus[None] + 3.0 * o['ehp'][:, None]
        score = score + 3.0 * (o['eshield_up'][:, None] & (role_bonus[None] > 1.5)).float()
        team_tgt = torch.where(shootable.any(1), (o['ehp'] * 2 + d.mean(1) * 0.1), torch.full_like(o['ehp'], 99)).argmin(-1)
        score = score - 1.5 * torch.nn.functional.one_hot(team_tgt, 3)[:, None].float()
        if P['use_s_kill'] > 0:
            # 射手: あと 1 発（48）で倒せる相手を優先（g031）
            one_shot = (o['ehp'] * self.ehpmax[None]) <= 48.0
            score[:, 0] = score[:, 0] - P['s_kill_w'] * one_shot.float()
        score = torch.where(shootable, score, torch.full_like(score, 1e4))
        best, k = score.min(-1)
        has = best < 1e3
        tp = epos.gather(1, k[..., None].expand(-1, -1, 2))
        tv = o['evel'].gather(1, k[..., None].expand(-1, -1, 2))
        td = d.gather(2, k[..., None]).squeeze(-1)
        aimp = lead(pos, tp, tv, self.bspeed[None])
        aim_t = heading(aimp - pos)
        err = angwrap(aim_t - face).abs()
        tol = torch.minimum(torch.full_like(td, P['fire_tol']), torch.atan2(torch.full_like(td, 0.45), td.clamp(min=0.3)))
        tol[:, 1] = 0.3
        inrange = td < self.brange[None] * 0.92
        fire = has & (err < tol) & inrange & o['canfire'] & ~o['reloading']
        if P['use_b_close'] > 0:
            # 突撃は詰めてから撃つ。弱った敵は少し遠くても撃つ（g013）
            k_hp = o['ehp'].gather(1, k[:, 1:2]).squeeze(1)
            b_ok = (td[:, 1] < P['b_fire_d']) | ((td[:, 1] < P['b_fire_far']) & (k_hp < P['b_weak']))
            fire[:, 1] = fire[:, 1] & b_ok

        # 移動の目標
        goal = self.hold[None].expand(n, 3, 2).clone()
        # 戦況による押し引き（g021）
        nme = o['alive'].sum(1)
        nth = o['ealive'].sum(1)
        unlocked = o['time'] >= 5.0
        zero_b = torch.zeros(n, dtype=torch.bool, device=dv)
        push = (nme > nth) if P['use_push'] > 0 else zero_b
        retake = (unlocked & (o['they_own'] | o['contest'])) if P['use_retake'] > 0 else zero_b
        if P['use_wait'] > 0:
            wait = (nme < nth) & ((o['empty'] | o['i_own']) | (P['wait_any'] > 0))
        else:
            wait = zero_b
        chase_d = torch.full((n,), P['chase_B'], device=dv)
        if P['even_chase'] >= 0:
            chase_d = torch.where(nme == nth, torch.full_like(chase_d, P['even_chase']), chase_d)
        if P['use_push'] > 0:
            chase_d = torch.where(push, torch.full_like(chase_d, P['push_chase_B']), chase_d)
            goal[:, 0] = torch.where(push[:, None], torch.tensor(P['push_S'], device=dv), goal[:, 0])
        if P['use_wait'] > 0:
            chase_d = torch.where(wait, torch.full_like(chase_d, P['wait_chase']), chase_d)
        if P['use_retake'] > 0:
            goal[:, 0] = torch.where(retake[:, None], torch.tensor(P['retake_S'], device=dv), goal[:, 0])
            goal[:, 1] = torch.where(retake[:, None], torch.tensor(P['retake_B'], device=dv), goal[:, 1])
        # 突撃は近い敵を追う
        chase = has[:, 1] & ((tp[:, 1] - self.hold[1]).norm(dim=-1) < chase_d)
        anchor = torch.zeros(n, 3, dtype=torch.bool, device=dv)
        if P['use_anchor'] > 0:
            zd = (pos - geo.zone).norm(dim=-1)
            inz_a = o['alive'] & (zd < P['anchor_zr'])
            sole = inz_a & (inz_a.sum(1, keepdim=True) == 1) & ((o['i_own'] | o['empty']) & unlocked)[:, None]
            closer = (o['my_gauge'] >= P['closer_g'])[:, None] & o['alive']
            anchor = sole | (closer & (zd < 1.2))
            far_t = (tp[:, 1] - geo.zone).norm(dim=-1) > P['anchor_r']
            chase = chase & ~(anchor[:, 1] & far_t)
        goal[:, 1] = torch.where(chase[:, None], tp[:, 1], goal[:, 1])
        if P['use_hunt'] > 0:
            # 突撃: 自分から撃てない時は、チームが見た敵（射手を優先）を回り込んで狩る（g013）
            ok_h = o['eknown'] & o['ealive'] & (o['eage'] < P['b_hunt_age']) & \
                ((epos - geo.zone).norm(dim=-1) < P['b_hunt_zone'])
            if P['use_anchor'] > 0:
                ok_h = ok_h & ~(anchor[:, 1:2] & ((epos - geo.zone).norm(dim=-1) > P['anchor_r']))
            hsc = d[:, 1] + torch.tensor([P['b_hunt_s'], 0.0, 2.0], device=dv)[None] + 3.0 * o['ehp']
            hsc = torch.where(ok_h, hsc, torch.full_like(hsc, 1e4))
            hb, hk = hsc.min(-1)
            hunt = (hb < 1e3) & ~has[:, 1] & o['alive'][:, 1]
            if P['use_wait'] > 0:
                hdist = d[:, 1].gather(1, hk[:, None]).squeeze(1)
                hunt = hunt & ~(wait & (hdist > P['wait_chase']))   # 人数負けで待つ間は遠くへ狩りに出ない
            hp_ = epos.gather(1, hk[:, None, None].expand(-1, 1, 2)).squeeze(1)
            goal[:, 1] = torch.where(hunt[:, None], hp_, goal[:, 1])
        # 回復
        pk = geo.packs[None, None].expand(n, 3, 2, 2)
        pd = (pk - pos[:, :, None]).norm(dim=-1)
        pd = torch.where(o['packs'][:, None], pd, torch.full_like(pd, 99))
        pdm, pki = pd.min(-1)
        go_heal = (o['hp'] < P['heal_thr']) & (pdm < 6.0) & ~((o['they_own'] | o['contest'])[:, None])
        # 円を他の味方が押さえている間に、弱った者が近い回復を取る
        inz = o['alive'] & ((pos - geo.zone).norm(dim=-1) < 1.0)              # (n,3)
        others = inz.sum(1, keepdim=True) - inz.long()                        # 自分以外で円にいる数
        en_close = has & (td < P['heal_enemy'])
        heal2 = o['alive'] & (o['hp'] < P['heal_mid']) & (others > 0) & (pdm < P['heal_far']) & ~en_close
        heal2 = heal2 & ~(o['they_own'] | o['contest'])[:, None]
        go_heal = go_heal | heal2
        if P['use_wait'] > 0 and P['wait_hp'] > 0:
            go_heal = go_heal | (wait[:, None] & (o['hp'] < P['wait_hp']) & (pdm < 6.0))
        if P['use_anchor'] > 0:
            go_heal = go_heal & ~anchor
        goal = torch.where(go_heal[..., None], geo.packs[pki], goal)
        # 突撃: 弾切れ・リロード中で敵が近い、または瀕死で敵が見えている → 下がる（g013）
        b_back = zero_b
        if P['use_b_back'] > 0:
            b_empty = o['reloading'][:, 1] | (o['ammo'][:, 1] < 0.01)
            b_back = has[:, 1] & ((b_empty & (td[:, 1] < P['b_back_d'])) | (o['hp'][:, 1] < P['b_low_hp']))
            if P['use_anchor'] > 0:
                b_back = b_back & ~anchor[:, 1]
            rt = torch.tensor(P['b_retreat'], device=dv).expand(n, 2)
            b_goal = torch.where(go_heal[:, 1:2], goal[:, 1], rt)
            goal[:, 1] = torch.where(b_back[:, None], b_goal, goal[:, 1])
        # 射手の隠れ: リロード中・弾切れ・弱って撃てない間は、知っている敵から見えない近くの点へ下がる（g031）
        s_hide = zero_b
        if P['use_peek'] > 0:
            known_s = o['eknown'] & o['ealive'] & (o['eage'] < 3.0)
            sp0 = pos[:, 0]
            cand = sp0[:, None] + self.c_off[None]                             # (n,K,2)
            cand = torch.stack([cand[..., 0].clamp(0.3, 15.7), cand[..., 1].clamp(0.3, 9.7)], -1)
            cx, cy = self.nav.cell(cand)
            c_free = ~self.nav.occ[cx, cy]
            c_reach = geo.los(sp0[:, None], cand, rects)[:, 0]                # (n,K)
            c_vis = geo.los(cand, epos, rects)                                # (n,K,3)
            exposed = (c_vis & known_s[:, None]).any(-1)
            c_cost = self.c_off.norm(dim=-1)[None] + P['s_hold_pull'] * (cand - self.hold[0]).norm(dim=-1)
            c_cost = c_cost + 50.0 * exposed.float() + 99.0 * (~(c_free & c_reach)).float()
            cbest, ci = c_cost.min(-1)
            cover_ok = cbest < 40.0
            cover_p = cand.gather(1, ci[:, None, None].expand(-1, 1, 2)).squeeze(1)
            s_exposed = (los[:, 0] & known_s).any(-1)
            s_need = o['reloading'][:, 0] | (o['ammo'][:, 0] < 0.01) | ((o['hp'][:, 0] < P['s_low']) & ~o['canfire'][:, 0])
            s_hide = o['alive'][:, 0] & s_exposed & s_need & cover_ok & ~go_heal[:, 0] & ~anchor[:, 0]
            goal[:, 0] = torch.where(s_hide[:, None], cover_p, goal[:, 0])
        # ---- g051: 盾まわり ----
        gp = pos[:, 2]
        to_g = gp[:, None] - epos                                              # (n,3,2)
        dg = to_g.norm(dim=-1)
        known_e = o['eknown'] & o['ealive']
        # 一番危ない敵（突撃は除く。遠くの射手を優先）
        thr2_ok = known_e & (o['evis'] | (o['eage'] < P['g_face_age']))
        thr2_ok[:, 1] = False
        thr2_sc = -P['g_face_s'] * (torch.arange(3, device=dv) == 0).float()[None] - P['g_face_far'] * dg
        thr2_sc = torch.where(thr2_ok, thr2_sc, torch.full_like(thr2_sc, 1e4))
        t2b, t2k = thr2_sc.min(-1)
        thr2 = (t2b < 1e3) & o['alive'][:, 2]
        thr2_p = epos.gather(1, t2k[:, None, None].expand(-1, 1, 2)).squeeze(1)
        # 盾の耐久が少ないときは陰で回復を待つ
        g_rest = zero_b
        if P['use_g_regen'] > 0:
            gs = o['shield'][:, 2]
            self.g_rest = o['alive'][:, 2] & torch.where(self.g_rest, gs < P['g_regen_hi'], gs < P['g_regen_lo'])
            known_g = known_e & (o['eage'] < 3.0)
            gc = gp[:, None] + self.g_off[None]
            gc = torch.stack([gc[..., 0].clamp(0.3, 15.7), gc[..., 1].clamp(0.3, 9.7)], -1)
            gcx, gcy = self.nav.cell(gc)
            gc_free = ~self.nav.occ[gcx, gcy]
            gc_reach = geo.los(gp[:, None], gc, rects)[:, 0]
            gc_exp = (geo.los(gc, epos, rects) & known_g[:, None]).any(-1)
            gc_cost = self.g_off.norm(dim=-1)[None] + P['g_cover_pull'] * (gc - self.hold[2]).norm(dim=-1)
            gc_cost = gc_cost + 50.0 * gc_exp.float() + 99.0 * (~(gc_free & gc_reach)).float()
            gcb, gci = gc_cost.min(-1)
            g_cov = gc.gather(1, gci[:, None, None].expand(-1, 1, 2)).squeeze(1)
            g_rest = self.g_rest & (gcb < 40.0) & ~go_heal[:, 2] & ~anchor[:, 2]
            goal[:, 2] = torch.where(g_rest[:, None], g_cov, goal[:, 2])
        # 東の扉を防壁で塞ぐ: 扉の外に敵がいるとき、扉の前に立つ
        door_go = zero_b
        if P['use_bar_door'] > 0:
            dpt = torch.tensor([10.0, 5.0], device=dv)
            stand = torch.tensor(P['bar_door_stand'], device=dv)
            e_out = known_e & (o['eage'] < P['bar_door_age']) & (epos[..., 0] > 10.1) & \
                ((epos - dpt).norm(dim=-1) < P['bar_door_r'])
            door_go = e_out.any(1) & o['alive'][:, 2] & o['abil_ready'][:, 2] & \
                ((gp - stand).norm(dim=-1) < P['bar_door_go']) & ~go_heal[:, 2] & ~g_rest
            goal[:, 2] = torch.where(door_go[:, None], stand.expand(n, 2), goal[:, 2])
        # 射手は盾の後ろ（危ない敵から見て盾の陰）に立つ
        if P['use_s_behind'] > 0:
            sb_p = gp + unit(gp - thr2_p) * P['s_behind_d']
            sbx, sby = self.nav.cell(torch.stack([sb_p[:, 0].clamp(0.3, 15.7), sb_p[:, 1].clamp(0.3, 9.7)], -1))
            sb_ok = thr2 & ~self.nav.occ[sbx, sby] & ((sb_p - self.hold[0]).norm(dim=-1) < P['s_behind_max']) & \
                (o['shield'][:, 2] > P['s_behind_g']) & ~g_rest & o['alive'][:, 0] & \
                ~go_heal[:, 0] & ~s_hide & ~anchor[:, 0]
            goal[:, 0] = torch.where(sb_ok[:, None], sb_p, goal[:, 0])
        mv = self.nav.direction(pos, goal)
        near = (goal - pos).norm(dim=-1) < 0.3
        if P['use_b_back'] > 0:
            # 下がる先に着いた・近すぎる時は敵から真っすぐ離れる
            away_b = unit(pos[:, 1] - tp[:, 1])
            b_cl = b_back & ((td[:, 1] < P['b_back_close']) | near[:, 1])
            mv[:, 1] = torch.where(b_cl[:, None], unit(mv[:, 1] * 0.5 + away_b), mv[:, 1])
            near[:, 1] = near[:, 1] & ~b_back
        mv = torch.where(near[..., None], torch.zeros_like(mv), mv)
        # 撃ち合い中は横に動く
        to_t = unit(tp - pos)
        perp = torch.stack([-to_t[..., 1], to_t[..., 0]], -1) * self.strafe_sign[..., None]
        strafe = has & near
        if P['use_peek'] > 0:
            strafe[:, 0] = strafe[:, 0] & ~s_hide
        if P['use_g_regen'] > 0 or P['use_bar_door'] > 0:
            strafe[:, 2] = strafe[:, 2] & ~g_rest & ~door_go   # 陰・扉の前では横に動かない
        mv = torch.where(strafe[..., None], perp * P['strafe'], mv)
        # 弾避け
        dvec, danger = dodge_vec(pos, obs['bullets'])
        dodge = danger > 0
        mv = torch.where(dodge[..., None], unit(mv + dvec * 2.0 * P['dodge_w']), mv)

        # 向き: 撃つ相手、いなければ最後に見た敵、なければ進む方向／部屋の東
        known = o['eknown'] & o['ealive'] & (o['eage'] < 3.0)
        kd = torch.where(known[:, None], d, torch.full_like(d, 99)).min(-1)
        kp = epos.gather(1, kd.indices[..., None].expand(-1, -1, 2))
        look_def = torch.tensor([10.2, 5.0], device=dv).expand(n, 3, 2)
        if P['s_watch_pack'] > 0.5:
            # 射手: 暇なら敵が取りに来る回復の道（取れる回復の扉、両方あれば自分に近い方）を見る
            sp = pos[:, 0]
            dS = torch.tensor(P['look_S_door'], device=dv)
            dN = torch.tensor(P['look_N_door'], device=dv)
            doors = torch.stack([dS if geo.packs[i, 1] < 5.0 else dN for i in range(2)])  # 回復ごとの扉 (2,2)
            dpk = (sp[:, None] - geo.packs[None]).norm(dim=-1)                # (n,2)
            dpk = torch.where(o['packs'], dpk, torch.full_like(dpk, 99))
            dmin, di = dpk.min(-1)
            ls = torch.where((dmin < 50)[:, None], doors[di], look_def[:, 0])
            look_def = look_def.clone()
            look_def[:, 0] = ls
        look = torch.where((kd.values < 50)[..., None], kp, look_def)
        # 敵の弾が近くにある → 弾が来た方向を見る
        b = obs['bullets']
        bp = b[..., 0:2] * geo.scale
        bvv = b[..., 2:4] * 24
        ben = (b[..., 4] > 0.5) & (b[..., 5] > 0.5)
        bsrc_all = bp - bvv * P['bul_back']
        bdist = (bp[:, None] - pos[:, :, None]).norm(dim=-1)
        bdist = torch.where(ben[:, None], bdist, torch.full_like(bdist, 99))
        bdm, bi = bdist.min(-1)
        bsrc = bsrc_all.gather(1, bi[..., None].expand(-1, -1, 2))
        look = torch.where((bdm < P['bul_look'])[..., None], bsrc, look)
        mvn = mv.norm(dim=-1)
        look = torch.where(((mvn > 0.5) & ~near & (kd.values > 50))[..., None], pos + mv, look)
        aim = torch.where(has, aim_t, heading(look - pos))

        # 盾: 撃たれそうなときだけ上げる
        shield = torch.zeros(n, 3, dtype=torch.bool, device=dv)
        gp = pos[:, 2]
        _, g_danger = dodge_vec(pos, obs['bullets'], horizon=P['g_bul_h'], radius=0.55)
        bul_thr = g_danger[:, 2] > 0
        # 敵が自分を狙っている（見えている・生きている・射程内・見通しあり・リロード中でない）
        evis = o['evis'] & o['ealive']
        to_g = gp[:, None] - epos                                              # (n,3,2)
        dg = to_g.norm(dim=-1)
        eaim = torch.stack([torch.cos(o['eface']), torch.sin(o['eface'])], -1)
        along = (to_g * eaim).sum(-1)
        off = (to_g[..., 0] * eaim[..., 1] - to_g[..., 1] * eaim[..., 0]).abs()
        rng = torch.tensor([13.0, 3.8, 7.0], device=dv)
        g_los = los[:, 2]                                                      # (n,3)
        aimed = evis & g_los & (along > 0) & (off < P['g_aim_w']) & (dg < rng[None]) & ~o['ereload']
        aimed[:, 1] = False                                                    # 突撃には上げない
        g_shield_ok = (o['shield'][:, 2] > P['g_min']) & o['alive'][:, 2]
        b_close = evis[:, 1] & (dg[:, 1] < P['g_b_close'])
        want = (bul_thr | aimed.any(1)) & g_shield_ok & ~b_close
        self.g_up = torch.where(want, torch.full_like(self.g_up, P['g_hold']), (self.g_up - 1).clamp(min=0))
        shield[:, 2] = (self.g_up > 0) & g_shield_ok & ~b_close
        fire[:, 2] = fire[:, 2] & ~shield[:, 2]
        # 盾を上げているときは一番危ない（狙ってきている射手、なければ狙う相手）に向ける
        thr_score = torch.where(aimed, dg - 3.0 * (torch.arange(3, device=dv) == 0).float()[None], torch.full_like(dg, 99))
        tb, tk = thr_score.min(-1)
        thr_p = epos.gather(1, tk[:, None, None].expand(-1, 1, 2)).squeeze(1)
        use_thr = shield[:, 2] & (tb < 50)
        aim[:, 2] = torch.where(use_thr, heading(thr_p - gp), aim[:, 2])
        if P['use_g_face'] > 0:
            # 上げている間は一番危ない敵（遠くの射手）へ向け続ける。撃つ相手がいない間もそちらを見る
            g_face = thr2 & (shield[:, 2] | ~has[:, 2])
            aim[:, 2] = torch.where(g_face, heading(thr2_p - gp), aim[:, 2])
        # 防壁: 盾が円の近くで、遠くの敵が見えたら
        ability = torch.zeros(n, 3, dtype=torch.bool, device=dv)
        gz = (pos[:, 2] - geo.zone).norm(dim=-1) < 1.5
        if P['use_bar_s'] > 0 or P['use_bar_door'] > 0:
            bar_on = zero_b
            b_near_g = evis[:, 1] & (dg[:, 1] < P['bar_b_near'])
            if P['use_bar_s'] > 0:
                # 敵の射手（見えている、または少し前に見た）が遠いなら、その方向を向いて射線に防壁を置く（g023）
                s_known = o['ealive'][:, 0] & (o['evis'][:, 0] | (o['eknown'][:, 0] & (o['eage'][:, 0] < P['bar_age'])))
                gz_b = (gp - geo.zone).norm(dim=-1) < P['bar_zone']
                s_dir = heading(epos[:, 0] - gp)
                turn = s_known & (dg[:, 0] > P['bar_min']) & gz_b & o['alive'][:, 2] & o['abil_ready'][:, 2] & ~b_near_g
                aim[:, 2] = torch.where(turn, s_dir, aim[:, 2])
                bar_on = turn & (angwrap(s_dir - face[:, 2]).abs() < P['bar_tol'])
            else:
                turn = zero_b
            if P['use_bar_door'] > 0:
                # 扉の前に着いたら東を向いて置く
                stand = torch.tensor(P['bar_door_stand'], device=dv)
                at_door = door_go & ~turn & ((gp - stand).norm(dim=-1) < 0.35) & ~b_near_g
                aim[:, 2] = torch.where(at_door, torch.zeros_like(aim[:, 2]), aim[:, 2])
                bar_on = bar_on | (at_door & (angwrap(face[:, 2]).abs() < P['bar_tol']))
            old = has[:, 2] & gz & (td[:, 2] > 4.0) & o['abil_ready'][:, 2] & (err[:, 2] < 0.3)
            ability[:, 2] = bar_on | (old & ~turn & ~door_go & (P['bar_old'] > 0))
        else:
            ability[:, 2] = has[:, 2] & gz & (td[:, 2] > 4.0) & o['abil_ready'][:, 2] & (err[:, 2] < 0.3)
        # 突撃の突進
        dash_dir = mv.clone()
        k_shield = o['eshield_up'].gather(1, k[:, 1:2]).squeeze(1)
        if P['use_b_dash'] > 0:
            # g013 式: 弾が十分なときだけ、先読みの点へ
            b_full = (o['ammo'][:, 1] > 0.6) & ~o['reloading'][:, 1]
            bd_in = has[:, 1] & ~b_back & b_full & (td[:, 1] > P['b_dash_lo']) & (td[:, 1] < P['b_dash_hi']) & ~k_shield
            in_dir = unit(aimp[:, 1] - pos[:, 1])
        else:
            bd_in = has[:, 1] & (td[:, 1] > P['dash_lo']) & (td[:, 1] < P['dash_hi']) & ~k_shield
            in_dir = to_t[:, 1]
        if P['use_wait'] > 0 and P['wait_nodash'] > 0:
            bd_in = bd_in & ~wait
        bd_in = bd_in & o['abil_ready'][:, 1]
        bd = bd_in
        dash_dir[:, 1] = torch.where(bd_in[:, None], in_dir, dash_dir[:, 1])
        if P['use_b_back'] > 0:
            # 下がるとき敵が近ければ突進で離れる
            bd_out = b_back & (td[:, 1] < P['b_back_dash']) & ~bd_in & o['abil_ready'][:, 1]
            bd = bd | bd_out
            dash_dir[:, 1] = torch.where(bd_out[:, None], mv[:, 1], dash_dir[:, 1])
        ability[:, 1] = bd
        # 射手の転がり: 突撃が近い、または弾が来る
        if P['use_s_broll'] > 0:
            # 見えている突撃が近ければ、狙う相手によらず転がって離れる（g031）
            b_near = o['evis'][:, 1] & o['ealive'][:, 1] & (d[:, 0, 1] < P['s_b_roll'])
            s_thr = (has[:, 0] & (td[:, 0] < 3.0)) | b_near
            s_roll = (s_thr | (danger[:, 0] > 3.0)) & o['abil_ready'][:, 0] & o['alive'][:, 0]
            thr_pt = torch.where(b_near[:, None], epos[:, 1], tp[:, 0])
            away = unit(pos[:, 0] - thr_pt)
        else:
            s_thr = has[:, 0] & (td[:, 0] < 3.0)
            s_roll = (s_thr | (danger[:, 0] > 3.0)) & o['abil_ready'][:, 0]
            away = unit(pos[:, 0] - tp[:, 0])
        ability[:, 0] = s_roll
        dash_dir[:, 0] = torch.where(s_thr[:, None], unit(away + perp[:, 0]), dvec[:, 0])

        # リロード: 敵が見えず弾が減っている
        reload = ~has & (o['ammo'] < 0.99) & ~o['reloading']
        return {'move': mv, 'aim': aim, 'fire': fire, 'ability': ability, 'shield': shield, 'reload': reload,
                'dash_dir': dash_dir}


# ---- 進化で決まった数 ----
PARAMS.update({"hold_B": [8.11, 5.12], "heal_thr": 0.276, "dodge_w": 2.766, "dash_lo": 2.211, "dash_hi": 9.125, "strafe": 1.044, "g_bul_h": 0.632, "chase_B": 2.38, "shield_close": 1.002, "hold_G": [8.19, 5.52], "fire_tol": 0.324, "g_min": 0.181, "g_b_close": 8.236, "hold_S": [7.12, 3.95], "g_aim_w": 0.275, "g_hold": 2, "use_bar_s": 1.0})
