"""手本の評価: python evalt.py [cfg の json] [n]  基準ボット・手本どうしと左右入れ替えで"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for c in (os.path.join(HERE, '..', '..', 'core'), os.path.join(HERE, '..', '..')):
    if os.path.exists(os.path.join(c, 'api.py')):
        sys.path.insert(0, os.path.abspath(c))
        break
sys.path.insert(0, HERE)
import torch  # noqa

import api  # noqa
from teacher import Teacher  # noqa


def match(a, b, n, seed=0):
    r1 = api.play(a, b, n, seed=seed)
    r2 = api.play(a, b, n, seed=seed + 1, swap=True)
    w = r1['a_win'] + r2['a_win']
    l = r1['b_win'] + r2['b_win']
    dr = r1['draw'] + r2['draw']
    return w, l, dr


if __name__ == '__main__':
    cfgs = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [{}]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    opp = sys.argv[3] if len(sys.argv) > 3 else 'base'
    nav = api.Nav('cuda')
    for cfg in cfgs:
        t0 = time.time()
        T = Teacher(n, nav=nav, cfg=cfg)
        B = api.BaselineBot(n, nav=nav) if opp == 'base' else Teacher(n, nav=nav, cfg=json.loads(opp))
        w, l, dr = match(T, B, n)
        print(json.dumps(cfg, ensure_ascii=False), f'勝 {w} 負 {l} 分 {dr}  勝率 {(w + dr / 2) / (2 * n):.3f}  {time.time() - t0:.0f}s',
              flush=True)
