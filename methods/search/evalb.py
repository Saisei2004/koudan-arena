"""基準ボットとの対戦（左右入れ替え込み）。python evalb.py [games] [key=value ...]"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, '..', '..'), os.path.join(HERE, '..', '..', 'core'), os.path.join(HERE, '_core')):
    if os.path.exists(os.path.join(p, 'api.py')):
        sys.path.insert(0, p); break
import torch, api
sys.path.insert(0, HERE)
import policy as P
n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
for kv in sys.argv[2:]:
    k, v = kv.split('=')
    setattr(P.Policy, k, type(getattr(P.Policy, k))(eval(v)))
nav = api.Nav('cuda')
me = P.Policy(n)
bb = api.BaselineBot(n, nav=nav)
tot = [0, 0, 0]; ms = []
t0 = time.time()
for i, swap in enumerate([False, True]):
    r = api.play(me, bb, n, seed=100 + i, swap=swap, timing=True)
    tot[0] += r['a_win']; tot[1] += r['b_win']; tot[2] += r['draw']; ms.append(r['ms_a'])
    print(('オレンジ' if swap else '青'), r['a_win'], r['b_win'], r['draw'], f"{r['ms_a']:.1f}ms", flush=True)
print('勝', tot[0], '負', tot[1], '分', tot[2], f'勝率 {tot[0]/(2*n):.3f}', f'考える時間 {sum(ms)/2:.1f}ms', f'{time.time()-t0:.0f}s')
