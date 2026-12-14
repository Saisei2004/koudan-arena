"""練習相手（相手A〜G）との対戦で強さを測る。相手は黒箱として api.play に渡すだけ。
  python evalspar.py --core ~/arena/core --spar ~/arena/sparring --w a.pt [b.pt ...] --n 128
"""
import argparse
import os
import sys
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument('--core', required=True)
ap.add_argument('--spar', required=True)
ap.add_argument('--w', nargs='+', required=True)
ap.add_argument('--n', type=int, default=128)
ap.add_argument('--seed', type=int, default=300)
ap.add_argument('--greedy', type=int, default=0)
ap.add_argument('--mem', type=float, default=0.29)
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.core))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(args.spar))
import api  # noqa
import policy as P  # noqa
from load_opponent import list_opponents, load_opponent  # noqa

if args.mem < 1:
    torch.cuda.set_per_process_memory_fraction(args.mem)


def mk(path, n):
    pol = P.Policy.__new__(P.Policy)
    pol.n, pol.dev = n, torch.device('cuda')
    ck = torch.load(path, map_location='cuda')
    pol.p = {k: v.cuda().float() for k, v in ck['params'].items()}
    pol.greedy = bool(args.greedy)
    pol.feat = P.PF.Feat('cuda')
    pol.hold = torch.zeros(n, 3, 7, dtype=torch.long, device='cuda')
    pol.cnt = torch.zeros(n, dtype=torch.long, device='cuda')
    return pol


h = args.n // 2
mine = [(os.path.basename(os.path.dirname(w)) + '/' + os.path.basename(w), mk(w, h)) for w in args.w]
opps = [(os.path.basename(p), p) for p in list_opponents('pbt')]
opps.append(('基準', None))
tot = {nm: [0, 0] for nm, _ in mine}
for on, op in opps:
    b = api.BaselineBot(h) if op is None else load_opponent(op, h, 'cuda')
    for nm, a in mine:
        t0 = time.time()
        r1 = api.play(a, b, h, seed=args.seed)
        r2 = api.play(a, b, h, seed=args.seed + 1, swap=True)
        w = r1['a_win'] + r2['a_win']
        l = r1['b_win'] + r2['b_win']
        d = r1['draw'] + r2['draw']
        s = (w + 0.5 * d) / (w + l + d)
        tot[nm][0] += s
        tot[nm][1] += 1
        print(f'{nm} 対 {on}: 勝ち {w} 負け {l} 引き分け {d} 勝率 {s:.3f} {time.time() - t0:.0f}s', flush=True)
    del b
    torch.cuda.empty_cache()
for nm in tot:
    print(f'平均 {nm}: {tot[nm][0] / tot[nm][1]:.3f}')
