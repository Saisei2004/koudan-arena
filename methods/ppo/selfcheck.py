"""selfcheck.txt を作る。api.load_entry('ppo', 64) で読み込み、基準ボットと 64 試合×4 回（陣営入れ替え込み）= 256 試合。
  python selfcheck.py > selfcheck.txt
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.environ.get('ARENA_CORE', os.path.join(HERE, '..', '..'))
sys.path.insert(0, CORE)

import torch  # noqa: E402

import api  # noqa: E402

N = 64
torch.cuda.set_per_process_memory_fraction(0.15)
me = api.load_entry('ppo', N)
opp = api.BaselineBot(N, 'cuda')
w = l = d = 0
rows = []
for i, (seed, sw) in enumerate([(1000, False), (1001, True), (1002, False), (1003, True)]):
    r = api.play(me, opp, N, seed=seed, swap=sw, timing=True)
    w += r['a_win']
    l += r['b_win']
    d += r['draw']
    rows.append((seed, 'オレンジ' if sw else '青', r['a_win'], r['b_win'], r['draw'], r['ms_a']))
tot = w + l + d
print('ppo 対 基準ボット（BaselineBot）  api.load_entry("ppo", 64)、64 試合同時 × 4 回、陣営入れ替え込み')
print(f'GPU: {torch.cuda.get_device_name(0)}')
for s, side, a, b, dd, ms in rows:
    print(f'  seed {s}  ppo={side}  勝 {a} 負 {b} 分 {dd}  考える時間 {ms:.1f}ms')
print(f'合計 {tot} 試合: 勝 {w} 負 {l} 分 {d}  勝率 {w / tot:.3f}')
print(f'考える時間（act 1 回の平均、64 試合ぶん）: {sum(r[5] for r in rows) / len(rows):.1f}ms（上限 50ms）')
print(f'GPU メモリ最大: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB')
