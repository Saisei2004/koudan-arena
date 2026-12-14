"""自分の試合だけを数える診断: python diag.py 相手X games [Policy.X=v ...]
（相手は黒箱として対戦にだけ使う。数えるのは盤面の結果だけ）"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, '..', '..'), os.path.join(HERE, '..', '..', 'core')):
    if os.path.exists(os.path.join(p, 'api.py')):
        sys.path.insert(0, p); break
import torch, api, venv as V, game as G
sys.path.insert(0, HERE)
import policy as P, brain as BR
oname, n = sys.argv[1], int(sys.argv[2])
for kv in sys.argv[3:]:
    k, v = kv.split('=')
    cls, attr = k.split('.')
    obj = {'Policy': P.Policy, 'Brain': BR.Brain}[cls]
    cur = getattr(obj, attr)
    setattr(obj, attr, eval(v) if cur is None else type(cur)(eval(v)))
me = P.Policy(n)
if oname == 'base':
    bb = api.BaselineBot(n, nav=me.nav)
else:
    sys.path.insert(0, os.path.join(HERE, '..', '..', 'sparring'))
    import load_opponent as LO
    bb = LO.load_opponent(os.path.join(HERE, '..', '..', 'sparring', 'search', oname), n, 'cuda')
Z = torch.tensor(G.ZONE, device='cuda', dtype=torch.float32)
R = ['射手', '突撃', '盾']
agg = dict(dmg_me=torch.zeros(3), dmg_op=torch.zeros(3), km=torch.zeros(3, 3), dist_me=[], dist_op=[], t_me=[], t_op=[],
           enter_me=[], enter_op=[], first_death_me=[], first_death_op=[], fired_me=torch.zeros(3), fired_op=torch.zeros(3), first_ev=[])
W = 0
for side in (0, 1):
    env = V.VecArena(n, 'cuda', seed=500 + side)
    me.reset(torch.ones(n, dtype=torch.bool, device='cuda')); me.k = 0
    bb.reset(torch.ones(n, dtype=torch.bool, device='cuda'))
    ms = list(range(3)) if side == 0 else list(range(3, 6)); os_ = list(range(3, 6)) if side == 0 else list(range(3))
    fin = torch.zeros(n, dtype=torch.bool, device='cuda'); res = torch.full((n,), -2, device='cuda', dtype=torch.long)
    enter = torch.full((n, 2), -1.0, device='cuda'); fd = torch.full((n, 2), -1.0, device='cuda')
    while not fin.all():
        o = [api.observe(env, 0), api.observe(env, 1)]
        am = me.act(o[side]); ab = bb.act(o[1 - side])
        acts = [None, None]
        acts[side] = api.to_env_actions(am, side, n, env.dev); acts[1 - side] = api.to_env_actions(ab, 1 - side, n, env.dev)
        merged = api.merge(acts[0], acts[1], env)
        live = ~fin
        am0 = env.ammo.clone()
        info = env.step(merged, auto_reset=False)
        t = env.t.float() * G.DT
        d = (env.pos - Z).norm(dim=-1)
        inz = (d < G.ZONE_R) & env.alive
        for k, sl in ((0, ms), (1, os_)):
            e = inz[:, sl].any(1) & (enter[:, k] < 0) & live
            enter[:, k] = torch.where(e, t, enter[:, k])
        died = info['d_deaths'] > 0
        shot = ((am0 - env.ammo) > 0) & live[:, None]
        for j in range(3):
            agg['fired_me'][j] += float(shot[:, ms[j]].sum()); agg['fired_op'][j] += float(shot[:, os_[j]].sum())
        dmg = info['dmg']
        for j in range(3):
            agg['dmg_me'][j] += float(dmg[live][:, ms[j]].sum()); agg['dmg_op'][j] += float(dmg[live][:, os_[j]].sum())
        for j in range(6):
            m = died[:, j] & live
            if m.any():
                mine = j in ms
                ts = t[m].tolist(); ds = d[m, j].tolist()
                (agg['t_me'] if mine else agg['t_op']).extend(ts); (agg['dist_me'] if mine else agg['dist_op']).extend(ds)
                kk = 0 if mine else 1
                if mine:
                    for gi in (m & (fd[:, 0] < 0)).nonzero().flatten().tolist():
                        agg['first_ev'].append((j % 3, int(env.last_hit[gi, j]) % 3, round(float(t[gi]), 1), [round(float(v), 1) for v in env.pos[gi, j]]))
                fd[:, kk] = torch.where(m & (fd[:, kk] < 0), t, fd[:, kk])
                if mine:
                    killer = env.last_hit[m, j]
                    for kl in killer.tolist():
                        if kl >= 0: agg['km'][(kl % 3), j % 3] += 1
        new = info['newly_done'] & ~fin
        res = torch.where(new, info['winner'], res); fin |= new
    W += int((res == side).sum())
    agg['enter_me'] += enter[:, 0].tolist(); agg['enter_op'] += enter[:, 1].tolist()
    agg['first_death_me'] += fd[:, 0].tolist(); agg['first_death_op'] += fd[:, 1].tolist()
import statistics as S
def q(x):
    x = [v for v in x if v >= 0]
    if not x: return 'なし'
    x = sorted(x); return f'中央 {S.median(x):.1f} 四分位 {x[len(x)//4]:.1f}〜{x[3*len(x)//4]:.1f} (n={len(x)})'
g = 2 * n
print(f'相手 {oname} 勝 {W}/{g}')
print('部屋に最初に入った秒 自分', q(agg['enter_me']), '| 相手', q(agg['enter_op']))
print('最初に倒された秒   自分', q(agg['first_death_me']), '| 相手', q(agg['first_death_op']))
print('倒された秒         自分', q(agg['t_me']), '| 相手', q(agg['t_op']))
print('倒された場所の部屋からの距離 自分', q(agg['dist_me']), '| 相手', q(agg['dist_op']))
print('与えた損害/試合 自分', [f'{R[j]} {agg["dmg_me"][j]/g:.0f}' for j in range(3)], '| 相手', [f'{R[j]} {agg["dmg_op"][j]/g:.0f}' for j in range(3)])
print('撃った回数/試合 自分', [f'{R[j]} {agg["fired_me"][j]/g:.1f}' for j in range(3)], '| 相手', [f'{R[j]} {agg["fired_op"][j]/g:.1f}' for j in range(3)])
print('自分を倒した相手の兵種→倒された自分の兵種 (行=相手 列=自分)/試合')
for a in range(3):
    print('  ', R[a], [f'{agg["km"][a, b]/g:.2f}' for b in range(3)])

import collections
c = collections.Counter((a, b) for a, b, _, _ in agg['first_ev'])
print('最初に倒された自分の兵種と倒した相手の兵種', {(R[a], R[b]): v for (a, b), v in c.items()})
print('例', agg['first_ev'][:8])
