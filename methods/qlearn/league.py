"""保存した重みどうしの総当たり（左右入れ替え込み）。一番強いものを選ぶため。
  python league.py runs/main1 ck_002540.pt ck_002942.pt latest.pt ...
"""
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import api  # noqa: E402
import qcore as Q  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.28)
dev = torch.device('cuda')
run = sys.argv[1]
names = sys.argv[2:]
n = 128
args = {}
for line in open(os.path.join(HERE, run, 'log.txt')):
    if ' args ' in line:
        args = json.loads(line.split(' args ', 1)[1])
geo = Q.Geo(dev)
nets = {}
for nm in names:
    net = Q.QNet(Q.FEAT_DIM, args.get('hidden', 512), args.get('depth', 3)).to(dev)
    sd = torch.load(os.path.join(HERE, run, nm), map_location=dev)
    net.load_state_dict(sd['net'] if 'net' in sd else sd)
    net.eval()
    nets[nm] = net
score = {nm: [0.0, 0] for nm in names}
table = {}
t0 = time.time()
for i, a in enumerate(names):
    for b in names[i + 1:]:
        s = 0.0
        for sw in (False, True):
            r = api.play(Q.Agent(n, dev, nets[a], geo), Q.Agent(n, dev, nets[b], geo), n, dev, seed=500 + i + sw, swap=sw)
            s += r['a_win'] + 0.5 * r['draw']
        p = s / (2 * n)
        table[f'{a} 対 {b}'] = p
        score[a][0] += p
        score[a][1] += 1
        score[b][0] += 1 - p
        score[b][1] += 1
        print(f'{a} 対 {b}: {p:.3f}  ({time.time() - t0:.0f}s)', flush=True)
print('平均勝率')
for nm, (s, k) in sorted(score.items(), key=lambda x: -x[1][0] / max(1, x[1][1])):
    print(f'  {nm}: {s / k:.3f}')
