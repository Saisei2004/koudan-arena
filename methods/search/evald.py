"""基準ボット（または別の相手）との対戦を、撃破・占拠の内訳つきで見る。
python evald.py games [Policy.X=v | Brain.X=v ...]"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, '..', '..'), os.path.join(HERE, '..', '..', 'core'), os.path.join(HERE, '_core')):
    if os.path.exists(os.path.join(p, 'api.py')):
        sys.path.insert(0, p); break
import torch, api, venv as V
sys.path.insert(0, HERE)
import policy as P, brain as BR
n = int(sys.argv[1])
ORIG = {}
for kv in sys.argv[2:]:
    k, v = kv.split('=')
    cls, attr = k.split('.')
    obj = {'Policy': P.Policy, 'Brain': BR.Brain}[cls]
    cur = getattr(obj, attr)
    ORIG[(cls, attr)] = cur
    setattr(obj, attr, eval(v) if cur is None else type(cur)(eval(v)))
me = P.Policy(n)
OPP = os.environ.get('OPP', 'base')
if OPP == 'base':
    bb = api.BaselineBot(n, nav=me.nav)
elif OPP.startswith('相手'):   # 配られた練習相手（黒箱として対戦にだけ使う）
    sys.path.insert(0, os.path.join(HERE, '..', '..', 'sparring'))
    import load_opponent as LO
    bb = LO.load_opponent(os.path.join(HERE, '..', '..', 'sparring', 'search', OPP), n, 'cuda')
elif OPP == 'ns':      # 自分の先読みなし版（全員で部屋へ）
    bb = P.Policy.__new__(P.Policy)
    saved = (P.Policy.SEARCH,)
    P.Policy.SEARCH = False
    bb.__init__(n)
    bb.SEARCH = False
    op = os.environ.get('OPP_PLAN')
    if op is not None:          # 相手の既定の作戦（LIBRARY の番号）
        g, s = P._plan_tensor([P.LIBRARY[int(op)]], bb.dev)
        bb.plan0_g, bb.plan0_s = g[0], s[0]
    bb.oracle = None
    for (cls, attr), v in ORIG.items():      # 相手は元の設定のまま
        if cls == 'Brain':
            setattr(bb.brain, attr, v)
        elif attr not in ('SEARCH', 'oracle'):
            setattr(bb, attr, v)
    P.Policy.SEARCH = saved[0]
W = L = D = 0
st = torch.zeros(6, device='cuda')
t0 = time.time(); tm = 0.0; steps = 0
SIDES = (0,) if P.Policy.oracle == 'on' else (0, 1)
for side in SIDES:
    env = V.VecArena(n, 'cuda', seed=200 + side + 10 * int(os.environ.get('SEED', '0')))
    me.reset(torch.ones(n, dtype=torch.bool, device='cuda')); me.k = 0
    bb.reset(torch.ones(n, dtype=torch.bool, device='cuda'))
    if P.Policy.oracle == 'on': me.oracle = env
    fin = torch.zeros(n, dtype=torch.bool, device='cuda'); res = torch.full((n,), -2, device='cuda', dtype=torch.long)
    while not fin.all():
        o = [api.observe(env, 0), api.observe(env, 1)]
        torch.cuda.synchronize(); a = time.perf_counter()
        am = me.act(o[side])
        torch.cuda.synchronize(); tm += time.perf_counter() - a; steps += 1
        ab = bb.act(o[1 - side])
        acts = [None, None]
        acts[side] = api.to_env_actions(am, side, n, env.dev); acts[1 - side] = api.to_env_actions(ab, 1 - side, n, env.dev)
        info = env.step(api.merge(acts[0], acts[1], env), auto_reset=False)
        new = info['newly_done'] & ~fin
        res = torch.where(new, info['winner'], res); fin |= new
    if hasattr(me, 'm_sel'): print('相手役の選択', torch.bincount(me.m_sel, minlength=me.M).tolist(), flush=True)
    W += int((res == side).sum()); L += int((res == 1 - side).sum()); D += int((res == -1).sum())
    ms = slice(0, 3) if side == 0 else slice(3, 6); ts = slice(3, 6) if side == 0 else slice(0, 3)
    st += torch.stack([env.kills[:, ms].sum(1).float().mean(), env.kills[:, ts].sum(1).float().mean(),
                       env.gauge[:, side].mean(), env.gauge[:, 1 - side].mean(), env.deaths[:, ms].float().mean(0).max(), env.t.float().mean() * 0.05])
st = (st / len(SIDES)).tolist()
print(f'勝 {W} 負 {L} 分 {D} 勝率 {W/(len(SIDES)*n):.3f} | 撃破 {st[0]:.2f} 被撃破 {st[1]:.2f} ゲージ {st[2]:.0f}-{st[3]:.0f} 試合 {st[5]:.0f}s | {1000*tm/steps:.1f}ms {time.time()-t0:.0f}s | {" ".join(sys.argv[2:])} 相手={OPP}{os.environ.get("OPP_PLAN", "")}', flush=True)
