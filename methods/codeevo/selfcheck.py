"""selfcheck.txt を作る: 提出物（entries/codeevo/policy.py）対 基準ボット 256 試合（左右 128 ずつ）と考える時間。"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
import api  # noqa: E402

n = 128
p = api.load_entry('codeevo', n)
b = api.BaselineBot(n)
r1 = api.play(p, b, n, seed=20261214, timing=True)
p = api.load_entry('codeevo', n)
r2 = api.play(p, api.BaselineBot(n), n, seed=20261215, swap=True, timing=True)
w, l, d = r1['a_win'] + r2['a_win'], r1['b_win'] + r2['b_win'], r1['draw'] + r2['draw']
p64 = api.load_entry('codeevo', 64)
rt = api.play(p64, api.BaselineBot(64), 64, seed=7, timing=True, max_steps=400)
cand = open(os.path.join(HERE, 'CANDIDATE.txt'), encoding='utf-8').read().strip() if os.path.exists(os.path.join(HERE, 'CANDIDATE.txt')) else '?'
txt = (f"codeevo 自己検査 {time.strftime('%Y-%m-%d %H:%M')}（元の候補 {cand}）\n"
       f"基準ボットとの 256 試合（左右 128 ずつ）: {w} 勝 {l} 敗 {d} 分  勝率 {(w + 0.5 * d) / (w + l + d):.1%}\n"
       f"  青（左）: {r1['a_win']} 勝 {r1['b_win']} 敗 {r1['draw']} 分 / オレンジ（右）: {r2['a_win']} 勝 {r2['b_win']} 敗 {r2['draw']} 分\n"
       f"考える時間（64 試合ぶんの act() 1 回の平均、400 手）: {rt['ms_a']:.1f} ms  ※測った GPU: {torch.cuda.get_device_name(0)}\n")
print(txt)
open(os.path.join(HERE, 'selfcheck.txt'), 'w', encoding='utf-8').write(txt)
