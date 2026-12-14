"""個体どうし・基準ボットとの対戦で強さを測る。
  python evalpbt.py --core ~/arena/core --w runs/r1/member3.pt --n 256      # 基準ボットとの勝率（左右入れ替え込み）
  python evalpbt.py --core ... --w a.pt --w2 b.pt                          # 2 つの重みの対戦
"""
import argparse
import os
import sys
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument('--core', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
ap.add_argument('--w', required=True)
ap.add_argument('--w2', default='')
ap.add_argument('--n', type=int, default=256)
ap.add_argument('--seed', type=int, default=100)
ap.add_argument('--greedy', type=int, default=0)
ap.add_argument('--mem', type=float, default=0.29)
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.core))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import api  # noqa
import policy as P  # noqa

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
a = mk(args.w, h)
b = mk(args.w2, h) if args.w2 else api.BaselineBot(h)
t0 = time.time()
r1 = api.play(a, b, h, seed=args.seed, timing=True)
r2 = api.play(a, b, h, seed=args.seed + 1, swap=True, timing=True)
w = r1['a_win'] + r2['a_win']
l = r1['b_win'] + r2['b_win']
d = r1['draw'] + r2['draw']
print(f'{os.path.basename(args.w)} 対 {os.path.basename(args.w2) or "基準"}: 勝ち {w} 負け {l} 引き分け {d}  勝率 {(w + 0.5 * d) / (w + l + d):.3f}  '
      f"考える時間 {(r1['ms_a'] + r2['ms_a']) / 2:.1f}ms  {time.time() - t0:.0f}s")
