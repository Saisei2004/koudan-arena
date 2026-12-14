"""配られた練習相手（相手A〜G、黒箱）と自分の候補を戦わせ、最終版を選ぶ。
  python spar.py runs/main1/ck_004109.pt runs/main2/latest.pt ...
"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import api  # noqa: E402
import qcore as Q  # noqa: E402

sys.path.insert(0, os.path.expanduser('~/arena/sparring'))
from load_opponent import list_opponents, load_opponent  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.28)
dev = torch.device('cuda')
n = 64
geo = Q.Geo(dev)
cands = sys.argv[1:]
nets = {}
for c in cands:
    net = Q.QNet(Q.FEAT_DIM, 512, 3).to(dev)
    sd = torch.load(os.path.join(HERE, c), map_location=dev)
    net.load_state_dict(sd['net'] if 'net' in sd else sd)
    net.eval()
    nets[c] = net
res = {c: {} for c in cands}
t0 = time.time()
for op in list_opponents('qlearn'):
    name = os.path.basename(op)
    pol = load_opponent(op, n, 'cuda')
    for c in cands:
        s = 0.0
        for sw in (False, True):
            r = api.play(Q.Agent(n, dev, nets[c], geo), pol, n, dev, seed=900 + sw, swap=sw)
            s += r['a_win'] + 0.5 * r['draw']
        res[c][name] = s / (2 * n)
        print(f'{c} 対 {name}: {res[c][name]:.3f}  ({time.time() - t0:.0f}s)', flush=True)
    del pol
    torch.cuda.empty_cache()
print('平均勝率（相手A〜G）')
for c in sorted(cands, key=lambda c: -sum(res[c].values())):
    print(f'  {c}: {sum(res[c].values()) / len(res[c]):.3f}  ' + ' '.join(f'{k}:{v:.2f}' for k, v in res[c].items()))
