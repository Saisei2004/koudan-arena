"""最後の選手選び: リーグの最近の本命・つぶし係・基準ボットで総当たりし、「一番苦手な相手への勝率」が高いものを選ぶ。
  python pick_final.py --core ~/arena/core --ckpt runs/L2/ckpt.pt --n 128
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--core', default=os.path.join(HERE, '..', '..'))
ap.add_argument('--ckpt', required=True)
ap.add_argument('--n', type=int, default=128)
ap.add_argument('--last_m', type=int, default=5)
ap.add_argument('--stride', type=int, default=1)
ap.add_argument('--m_from', type=int, default=-1)
ap.add_argument('--greedy', type=int, default=1)
ap.add_argument('--mem', type=float, default=0.29)
ap.add_argument('--out', default='')
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.core))
sys.path.insert(0, HERE)
import api  # noqa: E402
import league_core as LC  # noqa: E402
import scripted as SC  # noqa: E402

dev = torch.device('cuda')
torch.cuda.set_per_process_memory_fraction(args.mem)
core = LC.Core(dev)
ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
league = ck['league']


class NetPol:
    def __init__(self, sd, n, greedy=False):
        self.net = LC.Net().to(dev)
        self.net.load_state_dict(sd)
        self.net.eval()
        self.n, self.greedy, self.k, self.ch = n, greedy, 0, None

    def reset(self, m):
        self.k = 0

    @torch.no_grad()
    def act(self, obs):
        if self.k % 2 == 0:
            lg, _ = self.net(core.features(obs))
            self.ch, _ = LC.sample(lg, self.greedy)
        self.k += 1
        return core.low_level(obs, self.ch)


cands = {}
allm = sorted(k for k in league if league[k]['owner'] == 'M')
ms = [k for k in allm if int(k.split('_')[1]) >= args.m_from][::-1][::args.stride][::-1] if args.m_from >= 0 else allm[-args.last_m:]
for k in ms:
    cands[k] = ('net', league[k]['sd'], False)
    if args.greedy:
        cands[k + 'g'] = ('net', league[k]['sd'], True)
cands['M_now'] = ('net', ck['learners']['M']['net'], False)
cands['M_now_g'] = ('net', ck['learners']['M']['net'], True)
opps = {}
for k in sorted(k for k in league if league[k]['owner'] in ('ME', 'LE'))[-6:]:
    opps[k] = ('net', league[k]['sd'], False)
opps['ME_now'] = ('net', ck['learners']['ME']['net'], False)
opps['LE_now'] = ('net', ck['learners']['LE']['net'], False)
for k in (allm[-3:] + ms[::3]):
    opps[k] = ('net', league[k]['sd'], False)
opps['M_now'] = cands['M_now']
opps['baseline'] = ('baseline', None, False)
opps['script_hold'] = ('script', 'hold', False)


def make(spec, n):
    kind, x, g = spec
    if kind == 'net':
        return NetPol(x, n, g)
    if kind == 'baseline':
        return api.BaselineBot(n, dev)
    return SC.ScriptedPolicy(n, dev, x)


n = args.n
table = {}
for cn, cs in cands.items():
    row = {}
    for on, os_ in opps.items():
        if on == cn:
            continue
        a, b = make(cs, n), make(os_, n)
        r1 = api.play(a, b, n, seed=sum(map(ord, on)) % 1000)
        r2 = api.play(a, b, n, seed=sum(map(ord, on)) % 1000 + 1, swap=True)
        row[on] = round((r1['a_win'] + r2['a_win'] + 0.5 * (r1['draw'] + r2['draw'])) / (2 * n), 3)
    table[cn] = row
    worst = min(row.values())
    mean = sum(row.values()) / len(row)
    print(cn, f'最低 {worst:.3f} 平均 {mean:.3f}', json.dumps(row, ensure_ascii=False), flush=True)
if args.out:
    json.dump(table, open(args.out, 'w'), ensure_ascii=False, indent=1)
