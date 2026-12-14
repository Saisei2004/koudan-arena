"""練習相手 A〜G と左右入れ替えで対戦（相手は黒箱）。
  ARENA_CORE=~/arena/core python spar.py --n 128 [--pa JSON] [--only 相手A,相手B]
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ev import load_file, series, torch  # noqa
SP = os.environ.get('ARENA_SPAR', os.path.expanduser('~/arena/sparring'))
sys.path.insert(0, SP)
from load_opponent import load_opponent, list_opponents  # noqa

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', default=os.path.join(HERE, '..', 'policy.py'))
    ap.add_argument('--pa', default=None)
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.29)
    only = [x for x in a.only.split(',') if x]
    tot = []
    for path in list_opponents('master'):
        name = os.path.basename(path)
        if only and name not in only:
            continue
        t0 = time.time()
        pa = load_file(a.a, a.n, 'cuda', json.loads(a.pa) if a.pa else None)
        pb = load_opponent(path, a.n, 'cuda')
        r = series(pa, pb, a.n, 'cuda', seed=a.seed, timing=True)
        tot.append(r['score'])
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                                if k in ('w', 'l', 'd', 'score', 'gd', 'ka', 'kb', 'own_a', 'own_b', 'blue', 'orange', 'ms')},
                               ensure_ascii=False), f'{time.time() - t0:.0f}s', flush=True)
        del pb
        torch.cuda.empty_cache()
    print('mean score', round(sum(tot) / max(1, len(tot)), 3))
