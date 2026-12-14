"""最終版の選び方: 候補の重みどうしの総当たり＋基準ボット・手本との対戦（左右入れ替え、各 2n 試合）
  python final_pick.py n 候補1.pt 候補2.pt ..."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalw  # noqa（core の場所の設定もここで済む）
import api  # noqa
import torch  # noqa
from teacher import Teacher  # noqa

n = int(sys.argv[1])
cands = sys.argv[2:]
torch.cuda.set_per_process_memory_fraction(0.15)
nav = api.Nav('cuda')
pols = {os.path.basename(p): evalw.NetPol(p, n, nav) for p in cands}
opp = {'基準': api.BaselineBot(n, nav=nav), '手本': Teacher(n, nav=nav)}
names = list(pols)
score = {k: [] for k in names}
seed = 500
for i, a in enumerate(names):
    for o, b in opp.items():
        w = evalw.wr(pols[a], b, n, seed)
        score[a].append(w)
        print(f'{a} 対 {o} {w:.3f}', flush=True)
    for b in names[i + 1:]:
        w = evalw.wr(pols[a], pols[b], n, seed + 7)
        score[a].append(w)
        score[b].append(1 - w)
        print(f'{a} 対 {b} {w:.3f}', flush=True)
print('平均（基準・手本・他の候補すべて）')
for k in sorted(names, key=lambda k: -sum(score[k]) / len(score[k])):
    print(f'  {k} {sum(score[k]) / len(score[k]):.3f}')
