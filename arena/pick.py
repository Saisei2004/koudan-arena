"""見応えのある試合（接戦・撃破が多い・占拠が入れ替わる）を探す。 python pick.py --n 36"""
import argparse
import multiprocessing as mp

import bots


def f(s):
    g, fr = bots.play(s, record=True)
    own = [x['owner'] for x in fr]
    ch = sum(1 for a, b in zip(own, own[1:]) if a != b)
    return s, g.winner, round(g.t * 0.05), [round(x) for x in g.gauge], sum(a.kills for a in g.agents), ch


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=36)
    a = ap.parse_args()
    with mp.Pool(12) as p:
        R = p.map(f, range(a.n))
    R = [r for r in R if min(r[3]) > 45]
    R.sort(key=lambda r: -(r[4] + r[5] / 4))
    for r in R[:8]:
        print(r)
