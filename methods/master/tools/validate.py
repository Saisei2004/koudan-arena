"""数値の組を、練習相手の全員と同じ条件で比べる。python validate.py G 組1.json 組2.json ...  （--opps 相手A,相手B で相手を絞る）"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tune import batch_vs, load_file, torch  # noqa
from ev import make  # noqa
import argparse
ap = argparse.ArgumentParser()
ap.add_argument('G', type=int)
ap.add_argument('files', nargs='+')
ap.add_argument('--opps', default='相手A,相手B,相手D,相手E,相手F,相手G')
ap.add_argument('--policy', default=os.path.join(HERE, '..', 'policy.py'))
a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(0.29)
base = load_file(a.policy, 8, 'cuda')
sets = []
for f in a.files:
    P = dict(base.P)
    if f != 'default':
        P.update(json.load(open(f)))
    sets.append(P)
tot = [0.0] * len(sets)
for o in a.opps.split(','):
    sc, gd = batch_vs(type(base), sets, lambda n, o=o: make(o, n, 'cuda'), a.G, 4242, 'cuda')
    print(o, ' '.join(f'{s:.3f}' for s in sc), flush=True)
    for i, s in enumerate(sc):
        tot[i] += s / len(a.opps.split(','))
print('平均', ' '.join(f'{t:.3f}' for t in tot))
