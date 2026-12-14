"""練習相手（黒箱）ごとの act の時間を測る。学習で何試合ぶん混ぜられるかを決めるため。"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import api  # noqa: E402
import venv as V  # noqa: E402
sys.path.insert(0, os.path.expanduser('~/arena/sparring'))
from load_opponent import list_opponents, load_opponent  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.28)
dev = torch.device('cuda')
for n in (int(x) for x in sys.argv[1:] or ['1024']):
    env = V.VecArena(n, dev, seed=0)
    for op in list_opponents('qlearn'):
        pol = load_opponent(op, n, 'cuda')
        pol.reset(torch.ones(n, dtype=torch.bool, device=dev))
        with torch.no_grad():
            for i in range(25):
                if i == 5:
                    torch.cuda.synchronize()
                    t0 = time.time()
                o = api.observe(env, 1)
                pol.act(o)
            torch.cuda.synchronize()
        m = torch.cuda.max_memory_allocated() / 1e9
        print(f'n={n} {os.path.basename(op)}: {(time.time() - t0) / 20 * 1000:.1f} ms/act  mem累計 {m:.2f}GB', flush=True)
        del pol
        torch.cuda.empty_cache()
