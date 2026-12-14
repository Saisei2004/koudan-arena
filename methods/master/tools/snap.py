"""1 試合の様子を 16 コマの図にする（青=a 側）。python snap.py --b baseline --seed 3 --out snap.png"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, HERE)
import matplotlib  # noqa
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa
import numpy as np  # noqa
import torch  # noqa

import api  # noqa
import venv as V  # noqa
from ev import make  # noqa

ap = argparse.ArgumentParser()
ap.add_argument('--a', default=os.path.join(HERE, '..', 'policy.py'))
ap.add_argument('--b', default='baseline')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--game', type=int, default=0)
ap.add_argument('--n', type=int, default=8)
ap.add_argument('--out', default=os.path.join(HERE, 'snap.png'))
a = ap.parse_args()
n = a.n
pa, pb = make(a.a, n, 'cuda'), make(a.b, n, 'cuda')
env = V.VecArena(n, 'cuda', seed=a.seed)
pa.reset(torch.ones(n, dtype=torch.bool, device=env.dev))
pb.reset(torch.ones(n, dtype=torch.bool, device=env.dev))
g = a.game
P, A, O, GA, B = [], [], [], [], []
with torch.no_grad():
    while not bool(env.done[g]):
        o0, o1 = api.observe(env, 0), api.observe(env, 1)
        a0 = api.to_env_actions(pa.act(o0), 0, n, env.dev)
        a1 = api.to_env_actions(pb.act(o1), 1, n, env.dev)
        env.step(api.merge(a0, a1, env), auto_reset=False)
        P.append(env.pos[g].cpu().numpy().copy())
        A.append(env.alive[g].cpu().numpy().copy())
        O.append(int(env.owner[g]))
        GA.append(env.gauge[g].cpu().numpy().copy())
        B.append((env.bar_rect[g].cpu().numpy().copy(), (env.bar_t[g] > 0).cpu().numpy().copy()))
P, A, GA = np.array(P), np.array(A), np.array(GA)
T = len(P)
print('steps', T, 'gauge', GA[-1], 'kills', env.kills[g].tolist())
fig, axs = plt.subplots(4, 4, figsize=(24, 15))
cols = ['#1f4fff', '#4fa0ff', '#002080', '#ff6000', '#ffa040', '#a03000']
for k, ax in enumerate(axs.flat):
    t = min(T - 1, int((k + 1) * T / 16))
    for r in api.WALLS:
        ax.add_patch(plt.Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], color='#444'))
    for c in api.CRATES:
        ax.add_patch(plt.Rectangle((c[0] - .32, c[1] - .32), .64, .64, color='#a87', alpha=.5))
    ax.add_patch(plt.Circle(api.ZONE, 1.0, color='#ddd', alpha=.6))
    rect, on = B[t]
    for j in range(2):
        if on[j]:
            r = rect[j]
            ax.add_patch(plt.Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], color=['#00f', '#f80'][j], alpha=.4))
    for i in range(6):
        t0 = max(0, t - 40)
        ax.plot(P[t0:t + 1, i, 0], P[t0:t + 1, i, 1], '-', color=cols[i], alpha=.6)
        if A[t, i]:
            ax.plot(P[t, i, 0], P[t, i, 1], 'o', color=cols[i], ms=9)
            ax.text(P[t, i, 0] + .15, P[t, i, 1] + .15, 'SBG'[i % 3], fontsize=9)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.set_aspect('equal')
    ax.set_title(f't={t * 0.05:.1f}s owner={O[t]} gauge={GA[t][0]:.0f}/{GA[t][1]:.0f}', fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.savefig(a.out, dpi=55)
