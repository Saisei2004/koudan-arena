"""練習相手A〜Gとの対戦で最終候補を比べる（相手は黒箱として api.play で使うだけ）。
  python spar_eval.py --core ~/arena/core --spar ~/arena/sparring --ckpt runs/L2/ckpt.pt --n 64
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--core', required=True)
ap.add_argument('--spar', required=True)
ap.add_argument('--ckpt', default='')
ap.add_argument('--opps', default='')
ap.add_argument('--n', type=int, default=64)
ap.add_argument('--cands', default='M_034,M_034g,M_now,M_now_g,M_033')
ap.add_argument('--out', default='')
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.core))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(args.spar))
import api  # noqa: E402
import league_core as LC  # noqa: E402
from load_opponent import list_opponents, load_opponent  # noqa: E402

dev = torch.device('cuda')
torch.cuda.set_per_process_memory_fraction(0.29)
core = LC.Core(dev)
ck = torch.load(args.ckpt, map_location='cpu', weights_only=False) if args.ckpt else None


class NetPol:
    def __init__(self, sd, greedy):
        self.net = LC.Net().to(dev)
        self.net.load_state_dict(sd)
        self.net.eval()
        self.greedy, self.k, self.ch = greedy, 0, None

    def reset(self, m):
        self.k = 0

    @torch.no_grad()
    def act(self, obs):
        if self.k % 2 == 0:
            lg, _ = self.net(core.features(obs))
            self.ch, _ = LC.sample(lg, self.greedy)
        self.k += 1
        return core.low_level(obs, self.ch)


def sd_of(name):
    if '=' in name:      # 名前=重みファイル（末尾 g で貪欲）
        return torch.load(name.split('=', 1)[1].rstrip('g').rstrip('@'), map_location='cpu')['net']
    base = name.rstrip('g').rstrip('_')
    if base == 'M_now':
        return ck['learners']['M']['net']
    return ck['league'][base]['sd']


n = args.n
opps = [p for p in list_opponents('league') if not args.opps or os.path.basename(p)[-1] in args.opps]
table = {}
for cn in [c for c in args.cands.split(',') if '=' in c or c.rstrip('g').rstrip('_') in ck['league'] or c.startswith('M_now')]:
    g = cn.endswith('g')
    row = {}
    for p in opps:
        on = os.path.basename(p)
        t0 = time.time()
        try:
            a, b = NetPol(sd_of(cn), g), load_opponent(p, n, dev)
            r1 = api.play(a, b, n, seed=11)
            b = load_opponent(p, n, dev)
            r2 = api.play(a, b, n, seed=12, swap=True)
            row[on] = round((r1['a_win'] + r2['a_win'] + 0.5 * (r1['draw'] + r2['draw'])) / (2 * n), 3)
        except Exception as e:  # noqa: BLE001
            row[on] = f'err {type(e).__name__}: {e}'[:120]
        print(cn, on, row[on], f'{time.time() - t0:.0f}s', flush=True)
    vals = [v for v in row.values() if isinstance(v, float)]
    table[cn] = row
    print(cn, f'最低 {min(vals):.3f} 平均 {sum(vals) / len(vals):.3f}', flush=True)
if args.out:
    json.dump(table, open(args.out, 'w'), ensure_ascii=False, indent=1)
