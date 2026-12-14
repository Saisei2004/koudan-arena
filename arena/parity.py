"""game.py（1 試合ずつ）と venv.py（GPU 並列）に同じ操作を流して、ずれを測る（弾のばらつきは 0 にする）。"""
import math
import numpy as np
import torch
import bots
import game as G
import venv as V

def run(seed, steps=1500):
    g = G.Game(seed)
    class Z:
        def normal(self, *a, **k): return 0.0
        def random(self, *a, **k): return 0.5
    g.rng = Z()          # ばらつきなし
    b = bots.Bots(g, seed)
    g.team_vision()
    env = V.VecArena(1, 'cuda', noise=False)
    errs, hp_err, ev = [], [], []
    for t in range(steps):
        acts = b.act()
        A = {'move': torch.zeros(1, 6, 2), 'aim': torch.zeros(1, 6), 'fire': torch.zeros(1, 6, dtype=torch.bool),
             'ability': torch.zeros(1, 6, dtype=torch.bool), 'shield': torch.zeros(1, 6, dtype=torch.bool),
             'reload': torch.zeros(1, 6, dtype=torch.bool), 'dash_dir': torch.zeros(1, 6, 2)}
        for i, a in enumerate(acts):
            A['move'][0, i] = torch.tensor(a.get('move', (0, 0)))
            A['aim'][0, i] = a.get('aim', g.agents[i].face)
            for k in ('fire', 'ability', 'shield', 'reload'):
                A[k][0, i] = bool(a.get(k, False))
            dd = a.get('dash_dir')
            if dd is None:
                mv = np.array(a.get('move', (0, 0)), float)
                dd = mv if np.linalg.norm(mv) > 1e-6 else (math.cos(g.agents[i].face), math.sin(g.agents[i].face))
            A['dash_dir'][0, i] = torch.tensor(np.array(dd, float))
        A = {k: v.cuda() for k, v in A.items()}
        g.step(acts)
        env.step(A, auto_reset=False)
        P = np.array([a.pos for a in g.agents]); Q = env.pos[0].cpu().numpy()
        al = np.array([a.alive for a in g.agents]); al2 = env.alive[0].cpu().numpy()
        errs.append(np.abs(P - Q).max() if (al == al2).all() else 99)
        hp_err.append(np.abs(np.array([max(a.hp, 0) for a in g.agents]) - env.hp[0].clamp(min=0).cpu().numpy()).max())
        if g.winner is not None:
            break
        # ずれが出たら 1 試合ずつ版の状態に合わせ直す（以降の比較のため）
        if errs[-1] > 1e-3 or hp_err[-1] > 1e-3:
            ev.append(t)
            env.pos[0] = torch.tensor(P, dtype=torch.float32, device='cuda')
    errs = np.array(errs)
    return len(errs), (errs < 1e-3).mean(), (np.array(hp_err) < 1e-3).mean(), ev[:5], g.winner, int(env.winner[0]) if env.done[0] else None

for s in range(4):
    print(run(s))
