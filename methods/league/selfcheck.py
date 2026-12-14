"""提出前の確認: 基準ボットと 256 試合（左右 128 ずつ）と、64 試合ぶんの act() の時間。
  python selfcheck.py [--core ../..]  → selfcheck.txt"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--core', default=os.path.join(HERE, '..', '..'))
ap.add_argument('--n', type=int, default=128)
ap.add_argument('--out', default=os.path.join(HERE, 'selfcheck.txt'))
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.core))
import torch  # noqa: E402
import api  # noqa: E402

n = args.n
me = api.load_entry('league', n)
bb = api.BaselineBot(n)
r1 = api.play(me, bb, n, seed=101)
r2 = api.play(me, bb, n, seed=202, swap=True)
w = r1['a_win'] + r2['a_win']
l = r1['b_win'] + r2['b_win']
d = r1['draw'] + r2['draw']
me64 = api.load_entry('league', 64)
bb64 = api.BaselineBot(64)
rt = api.play(me64, bb64, 64, seed=303, timing=True)
lines = [f'日時: {time.strftime("%Y-%m-%d %H:%M")}  GPU: {torch.cuda.get_device_name(0)}',
         f'基準ボットとの {2 * n} 試合（青 {n}・オレンジ {n}）: 勝ち {w} 負け {l} 引き分け {d}  勝率 {w / (2 * n):.3f}',
         f'  青側: {r1["a_win"]}-{r1["b_win"]}-{r1["draw"]}  オレンジ側: {r2["a_win"]}-{r2["b_win"]}-{r2["draw"]}',
         f'考える時間（64 試合ぶんの act() 1 回の平均）: {rt["ms_a"]:.2f} ms（{rt["steps"]} 手で計測）']
open(args.out, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
