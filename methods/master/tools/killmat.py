"""誰が誰を倒したか（a=青側の自分）。python killmat.py --b 相手A --n 64"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ev import make, api, V, torch  # noqa
ap = argparse.ArgumentParser()
ap.add_argument('--a', default=os.path.join(HERE, '..', 'policy.py'))
ap.add_argument('--b', default='相手A')
ap.add_argument('--n', type=int, default=64)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--swap', action='store_true')
a = ap.parse_args()
n, dev = a.n, 'cuda'
pa, pb = make(a.a, n, dev), make(a.b, n, dev)
env = V.VecArena(n, dev, seed=a.seed)
blue, orange = (pb, pa) if a.swap else (pa, pb)
ones = torch.ones(n, dtype=torch.bool, device=env.dev)
blue.reset(ones); orange.reset(ones)
M = torch.zeros(6, 6, device=env.dev)
dz = [[] for _ in range(6)]
Z = torch.tensor(api.ZONE, device=env.dev)
hpd = torch.zeros(6, device=env.dev)
with torch.no_grad():
    while not env.done.all():
        prev = env.alive.clone(); lh = env.last_hit.clone(); pp = env.pos.clone(); hp0 = env.hp.clone()
        o0, o1 = api.observe(env, 0), api.observe(env, 1)
        a0 = api.to_env_actions(blue.act(o0), 0, n, env.dev)
        a1 = api.to_env_actions(orange.act(o1), 1, n, env.dev)
        env.step(api.merge(a0, a1, env), auto_reset=False)
        died = prev & ~env.alive & ~env.done[:, None]
        k = env.last_hit
        for v in range(6):
            m = died[:, v] & (k[:, v] >= 0)
            if m.any():
                M[:, v] += torch.bincount(k[m, v], minlength=6)[:6].float()
                dz[v].append((pp[m, v] - Z).norm(dim=-1))
names = ['S', 'B', 'G']
me = [3, 4, 5] if a.swap else [0, 1, 2]
op = [0, 1, 2] if a.swap else [3, 4, 5]
print('倒した側(行) → 倒された側(列)、1 試合あたり')
print('      ' + ' '.join(f'自{x} ' for x in names) + ' ' + ' '.join(f'敵{x} ' for x in names))
for r, lab in [(i, '自' + names[j]) for j, i in enumerate(me)] + [(i, '敵' + names[j]) for j, i in enumerate(op)]:
    print(lab, ' '.join(f'{M[r, c].item() / n:4.2f}' for c in me + op))
for j, i in enumerate(me):
    d = torch.cat(dz[i]) if dz[i] else torch.zeros(1, device=env.dev)
    print('自' + names[j], '死んだ場所の円からの距離 平均', round(d.mean().item(), 2), '円内(<1.5)', round((d < 1.5).float().mean().item(), 2))
print('ゲージ', env.gauge.mean(0).tolist(), '勝ち', (env.winner == (1 if a.swap else 0)).float().mean().item())
