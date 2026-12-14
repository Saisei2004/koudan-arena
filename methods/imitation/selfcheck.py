"""selfcheck.txt を作る: 基準ボットと 256 試合（左右入れ替え込み）と、64 試合ぶんの act() の時間
  python selfcheck.py [entry のフォルダ]"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for c in (os.path.join(HERE, '..', '..', 'core'), os.path.join(HERE, '..', '..')):
    if os.path.exists(os.path.join(c, 'api.py')):
        sys.path.insert(0, os.path.abspath(c))
        break
import torch  # noqa
import api  # noqa

d = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else HERE)
spec = importlib.util.spec_from_file_location('entry_imitation', os.path.join(d, 'policy.py'))
mod = importlib.util.module_from_spec(spec)
sys.path.insert(0, d)
spec.loader.exec_module(mod)
n = 128
P = mod.Policy(n, 'cuda')
B = api.BaselineBot(n)
r1 = api.play(P, B, n, seed=7)
r2 = api.play(P, B, n, seed=8, swap=True)
w, l, dr = r1['a_win'] + r2['a_win'], r1['b_win'] + r2['b_win'], r1['draw'] + r2['draw']
P64 = mod.Policy(64, 'cuda')
rt = api.play(P64, api.BaselineBot(64), 64, seed=9, timing=True, max_steps=600)
gpu = torch.cuda.get_device_name(0)
txt = (f"基準ボットとの 256 試合（青 128・オレンジ 128）: 勝 {w} 負 {l} 引き分け {dr}  勝率 {(w + dr / 2) / 256:.3f}\n"
       f"  青側 {r1['a_win']}-{r1['b_win']}-{r1['draw']} ／ オレンジ側 {r2['a_win']}-{r2['b_win']}-{r2['draw']}\n"
       f"考える時間: 64 試合ぶんの act() 1 回 平均 {rt['ms_a']:.1f} ms（{gpu}、600 手の平均）\n")
print(txt)
open(os.path.join(HERE, 'selfcheck.txt'), 'w', encoding='utf-8').write(txt)
