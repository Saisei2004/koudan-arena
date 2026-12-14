"""配られた練習相手（相手A〜G、黒箱）と自分の重みを戦わせる。評価だけ。
  python vs_sparring.py w1.pt [w2.pt ...] --n 64
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.environ.get('ARENA_CORE', os.path.join(HERE, '..', '..'))
SPAR = os.environ.get('ARENA_SPARRING', os.path.join(CORE, '..', 'sparring'))
sys.path.insert(0, CORE)
sys.path.insert(0, HERE)
sys.path.insert(0, SPAR)

import torch  # noqa: E402

import api  # noqa: E402
from policy import Policy  # noqa: E402
from load_opponent import list_opponents, load_opponent  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('ckpts', nargs='+')
p.add_argument('--n', type=int, default=64)
p.add_argument('--seed', type=int, default=500)
a = p.parse_args()
torch.cuda.set_per_process_memory_fraction(0.2)

opps = [(os.path.basename(x), load_opponent(x, a.n, 'cuda')) for x in list_opponents('ppo')]
for ck in a.ckpts:
    me = Policy(a.n, 'cuda', weights=ck)
    tot_w = tot = 0
    row = []
    for name, opp in opps:
        w = l = d = 0
        for sw in (False, True):
            r = api.play(me, opp, a.n, seed=a.seed + int(sw), swap=sw)
            w += r['a_win']
            l += r['b_win']
            d += r['draw']
        s = (w + d / 2) / (w + l + d)
        row.append(f'{name} {s:.2f}')
        tot_w += w + d / 2
        tot += w + l + d
    print(f'{ck}: 平均 {tot_w / tot:.3f}  ' + '  '.join(row), flush=True)
