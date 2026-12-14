"""開始直後の動き（0〜T秒）を 0.25 秒ごとに出す。python open_trace.py <自分> <相手> [T]"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import evo
import api, game as G, venv as V
a, b = sys.argv[1], sys.argv[2]
T = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
n = 8
env = V.VecArena(n, dev, seed=5)
pa, pb = evo.make(a, n, dev), evo.make(b, n, dev)
for p in (pa, pb):
    p.reset(torch.ones(n, dtype=torch.bool, device=dev))
prev = env.pos.clone()
with torch.no_grad():
    for s in range(int(T / G.DT)):
        o0, o1 = api.observe(env, 0), api.observe(env, 1)
        a0 = api.to_env_actions(pa.act(o0), 0, n, dev)
        a1 = api.to_env_actions(pb.act(o1), 1, n, dev)
        info = env.step(api.merge(a0, a1, env), auto_reset=False)
        if s % 5 == 4:
            t = (s + 1) * G.DT
            sp = (env.pos - prev).norm(dim=-1) / (G.DT * 5)
            prev = env.pos.clone()
            i = 0
            row = f't={t:4.2f} '
            for k in range(6):
                if k == 3: row += '|| '
                row += f'({env.pos[i,k,0]:4.1f},{env.pos[i,k,1]:3.1f} v{sp[i,k]:3.1f} h{int(env.hp[i,k]):3d}) '
            print(row)
