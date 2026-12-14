"""基準ボットと 256 試合（左右入れ替え込み）と考える時間。結果を selfcheck.txt に書く。
  python selfcheck.py            （core を PYTHONPATH に入れて）
"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
import api  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
dev = 'cuda'
sys.path.insert(0, HERE)
import policy as P  # noqa: E402
pol = P.Policy(n, dev)
w = l = d = 0
ms = []
t0 = time.time()
for sw in (False, True):
    r = api.play(pol, api.BaselineBot(n, dev), n, dev, seed=7 + sw, swap=sw, timing=True)
    w, l, d = w + r['a_win'], l + r['b_win'], d + r['draw']
    ms.append(r['ms_a'])
# 64 試合ぶんの考える時間
p64 = P.Policy(64, dev)
r = api.play(p64, api.BaselineBot(64, dev), 64, dev, seed=99, timing=True, max_steps=400)
gpu = torch.cuda.get_device_name(0)
txt = (f'qlearn 対 基準ボット {w + l + d} 試合（青 {n}・オレンジ {n}）\n'
       f'勝ち {w}  負け {l}  引き分け {d}  勝率 {w / (w + l + d):.3f}（引き分けを半分と数えると {(w + 0.5 * d) / (w + l + d):.3f}）\n'
       f'考える時間（64 試合ぶんの act 1 回の平均）: {r["ms_a"]:.1f} ms  [{gpu}]\n'
       f'（参考: {n} 試合ぶん {sum(ms) / 2:.1f} ms）  測定 {time.strftime("%Y-%m-%d %H:%M")}  所要 {time.time() - t0:.0f}s\n')
print(txt)
with open(os.path.join(HERE, 'selfcheck.txt'), 'w', encoding='utf-8') as f:
    f.write(txt)
