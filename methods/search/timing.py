"""先読みありの act() の時間だけを測る（64 試合、基準ボット相手に short 手）"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, '..', '..'), os.path.join(HERE, '..', '..', 'core'), os.path.join(HERE, '_core')):
    if os.path.exists(os.path.join(p, 'api.py')):
        sys.path.insert(0, p); break
import torch, api
sys.path.insert(0, HERE)
import policy as P
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
for kv in sys.argv[2:]:
    k, v = kv.split('=')
    setattr(P.Policy, k, type(getattr(P.Policy, k))(eval(v)))
n = 64
me = P.Policy(n)
bb = api.BaselineBot(n, nav=me.nav)
t0 = time.time()
r = api.play(me, bb, n, seed=5, timing=True, max_steps=20)
print('準備', f'{time.time()-t0:.1f}s')
r = api.play(me, bb, n, seed=6, timing=True, max_steps=steps)
print(f"act 平均 {r['ms_a']:.1f}ms  基準 {r['ms_b']:.1f}ms  C={P.Policy.C} H={P.Policy.H} REPLAN={P.Policy.REPLAN}")
