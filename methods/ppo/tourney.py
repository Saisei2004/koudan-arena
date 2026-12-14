"""途中の重み同士の総当たり（左右入れ替え込み）。 python tourney.py a.pt b.pt c.pt ... --n 64"""
import argparse
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('ARENA_CORE', os.path.join(HERE, '..', '..')))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import api  # noqa: E402
from policy import Policy  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('ckpts', nargs='+')
p.add_argument('--n', type=int, default=64)
p.add_argument('--sample', type=int, default=-1, help='この番号の重みだけ確率で操作を選ぶ（ほかは最も確からしい操作）')
a = p.parse_args()
torch.cuda.set_per_process_memory_fraction(0.15)
K = len(a.ckpts)
pol = [Policy(a.n, 'cuda', weights=c, greedy=(i != a.sample)) for i, c in enumerate(a.ckpts)]
score = torch.zeros(K, K)
for i, j in itertools.combinations(range(K), 2):
    w = l = 0
    for sw in (False, True):
        r = api.play(pol[i], pol[j], a.n, seed=200 + int(sw), swap=sw)
        w += r['a_win'] + r['draw'] / 2
        l += r['b_win'] + r['draw'] / 2
    score[i, j] = w / (w + l)
    score[j, i] = l / (w + l)
    print(f'{os.path.basename(a.ckpts[i])} 対 {os.path.basename(a.ckpts[j])}: {score[i, j]:.3f}', flush=True)
avg = score.sum(1) / (K - 1)
for i in avg.argsort(descending=True).tolist():
    print(f'{a.ckpts[i]}  平均勝率 {avg[i]:.3f}')
