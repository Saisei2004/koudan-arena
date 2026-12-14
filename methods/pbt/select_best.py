"""最終選抜: 候補の重みどうしの総当たり＋基準ボット戦で、一番強い個体を決める。
  python select_best.py --core ~/arena/core --cands runs/main/member*.pt runs/bc.pt --n 128
点数 = 候補どうしの平均勝率（引き分けは 0.5）。基準ボットへの勝率も並べる。
"""
import argparse
import itertools
import os
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument('--core', required=True)
ap.add_argument('--cands', nargs='+', required=True)
ap.add_argument('--n', type=int, default=128, help='1 組あたりの試合数（左右半分ずつ）')
ap.add_argument('--greedy', type=int, default=0)
ap.add_argument('--mem', type=float, default=0.29)
ap.add_argument('--out', default='')
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.core))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import api  # noqa
import policy as P  # noqa

if args.mem < 1:
    torch.cuda.set_per_process_memory_fraction(args.mem)
h = args.n // 2
feat = P.PF.Feat('cuda')


def mk(path):
    pol = P.Policy.__new__(P.Policy)
    pol.n, pol.dev = h, torch.device('cuda')
    ck = torch.load(path, map_location='cuda')
    pol.p = {k: v.cuda().float() for k, v in ck['params'].items()}
    pol.greedy = bool(args.greedy)
    pol.feat = feat
    pol.hold = torch.zeros(h, 3, 7, dtype=torch.long, device='cuda')
    pol.cnt = torch.zeros(h, dtype=torch.long, device='cuda')
    return pol


def match(a, b, seed):
    r1 = api.play(a, b, h, seed=seed)
    r2 = api.play(a, b, h, seed=seed + 1, swap=True)
    w = r1['a_win'] + r2['a_win']
    d = r1['draw'] + r2['draw']
    return (w + 0.5 * d) / (2 * h)


C = args.cands
pols = [mk(c) for c in C]
base = api.BaselineBot(h, 'cuda')
M = [[0.5] * len(C) for _ in C]
for i, j in itertools.combinations(range(len(C)), 2):
    s = match(pols[i], pols[j], 1000 + 17 * i + j)
    M[i][j], M[j][i] = s, 1 - s
wb = [match(p, base, 5000 + i) for i, p in enumerate(pols)]
score = [sum(M[i][j] for j in range(len(C)) if j != i) / max(1, len(C) - 1) for i in range(len(C))]
order = sorted(range(len(C)), key=lambda i: -score[i])
lines = []
for i in order:
    lines.append(f'{os.path.basename(os.path.dirname(C[i]))}/{os.path.basename(C[i]):<14s} 総当たり {score[i]:.3f}  対基準 {wb[i]:.3f}')
print('\n'.join(lines))
if args.out:
    open(args.out, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
