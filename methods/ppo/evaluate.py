"""途中の重みを基準ボット（または別の重み）と戦わせる。

  python evaluate.py run1/ckpt/u00500.pt [...] --n 128 [--vs run1/ckpt/u00100.pt] [--sample]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.environ.get('ARENA_CORE', os.path.join(HERE, '..', '..'))
sys.path.insert(0, CORE)
sys.path.insert(0, HERE)

import torch  # noqa: E402

import api  # noqa: E402
from policy import Policy  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('ckpts', nargs='+')
p.add_argument('--n', type=int, default=128)
p.add_argument('--vs', default='')
p.add_argument("--sample", action="store_true")
p.add_argument('--seed', type=int, default=100)
p.add_argument('--mem', type=float, default=0.15)
p.add_argument('--style', type=int, default=-1)
a = p.parse_args()
torch.cuda.set_per_process_memory_fraction(a.mem)

for ck in a.ckpts:
    me = Policy(a.n, 'cuda', weights=ck, greedy=not a.sample)
    if a.vs:
        opp = Policy(a.n, 'cuda', weights=a.vs)
    elif a.style >= 0:
        from varbots import VarBot

        class _S(VarBot):
            def act(self, obs):
                return VarBot.act(self, obs, torch.full((self.n,), a.style, dtype=torch.long, device=self.dev))
        opp = _S(a.n, 'cuda', nav=me.g.nav)
    else:
        opp = api.BaselineBot(a.n, 'cuda', nav=me.g.nav)
    w = l = d = 0
    ms = []
    for sw in (False, True):
        r = api.play(me, opp, a.n, seed=a.seed + int(sw), swap=sw, timing=True)
        w += r['a_win']
        l += r['b_win']
        d += r['draw']
        ms.append(r['ms_a'])
    tot = w + l + d
    print(f'{ck}: 勝 {w} 負 {l} 分 {d}  勝率 {w / tot:.3f}（分は半分で {(w + d / 2) / tot:.3f}）  考える時間 {sum(ms) / 2:.1f}ms', flush=True)
