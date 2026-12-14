"""手書き作戦どうしで多数の試合を回し、勝敗の偏り・役割ごとの活躍・試合の長さを見る。
  python stats.py --n 64
"""
import argparse
import multiprocessing as mp

import numpy as np

import bots
import game as G


def one(seed):
    g, fr = bots.play(seed, record=True)
    P = np.array([[a['pos'] for a in f['agents']] for f in fr])
    A = np.array([[a['alive'] for a in f['agents']] for f in fr])
    lane = np.zeros((6, 3))
    for i in range(6):
        y = P[:, i, 1][A[:, i]]
        lane[i] = [(y > 7.5).mean(), ((y >= 2.5) & (y <= 7.5)).mean(), (y < 2.5).mean()]
    flips = sum(1 for a, b in zip(fr, fr[1:]) if a['owner'] in (0, 1) and b['owner'] in (0, 1) and a['owner'] != b['owner'])
    dmg_role = {}
    return dict(winner=g.winner, T=g.t * G.DT, kills=[a.kills for a in g.agents], deaths=[a.deaths for a in g.agents],
                gauge=list(g.gauge), lane=lane.tolist(), crates=sum(c['hp'] <= 0 for c in g.crates), flips=flips)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=64)
    a = ap.parse_args()
    with mp.Pool(12) as p:
        R = p.map(one, range(a.n))
    w = [r['winner'] for r in R]
    print(f"青 {w.count(0)}  オレンジ {w.count(1)}  引き分け {w.count(-1)}   平均 {np.mean([r['T'] for r in R]):.0f} 秒")
    K = np.array([r['kills'] for r in R]).reshape(-1, 2, 3).mean((0, 1))
    D = np.array([r['deaths'] for r in R]).reshape(-1, 2, 3).mean((0, 1))
    for k, rl in enumerate(G.ROLES):
        print(f"  {G.NAME[rl]}: 撃破 {K[k]:.2f}  倒され {D[k]:.2f}")
    L = np.array([r['lane'] for r in R]).reshape(-1, 2, 3, 3).mean((0, 1))
    for k, rl in enumerate(G.ROLES):
        print(f"  {G.NAME[rl]} の居場所: 北 {L[k, 0]:.0%} 中 {L[k, 1]:.0%} 南 {L[k, 2]:.0%}")
    print(f"  壊れた箱 {np.mean([r['crates'] for r in R]):.1f}/10  占拠の奪い合い（持ち主の交代） {np.mean([r['flips'] for r in R]):.1f} 回")
    close = np.mean([min(r['gauge']) > 50 for r in R])
    print(f"  接戦（負けた側もゲージ 50 超） {close:.0%}")


if __name__ == '__main__':
    main()
