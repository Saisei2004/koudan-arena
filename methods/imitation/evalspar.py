"""練習相手 A〜G（黒箱）との勝率。python evalspar.py 重み.pt [n]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalw, api, torch  # noqa
for c in (os.path.join(HERE, '..', '..', 'sparring'), os.path.join(HERE, '..', '..', '..', 'sparring'), os.path.expanduser('~/arena/sparring')):
    if os.path.exists(os.path.join(c, 'load_opponent.py')):
        sys.path.insert(0, os.path.abspath(c)); SP = os.path.abspath(c); break
from load_opponent import load_opponent, list_opponents  # noqa
torch.cuda.set_per_process_memory_fraction(0.15)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
nav = api.Nav('cuda')
me = evalw.NetPol(sys.argv[1], n, nav)
tot = []
for p in list_opponents('imitation'):
    o = load_opponent(p, n, 'cuda')
    w = evalw.wr(me, o, n, 900)
    tot.append(w)
    print(os.path.basename(p), f'{w:.3f}', flush=True)
print('平均', sum(tot) / len(tot))
