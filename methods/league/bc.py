"""リーグの出発点づくり（AlphaStar の「教師あり学習の選手」に当たる）。
手書き作戦（6 種、試合ごとにくじ）の選択を、同じ特徴から当てるように真似させる。
  python bc.py --core ~/arena/core --out runs/bc.pt"""
import argparse
import math
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--core', default=os.path.join(HERE, '..', '..'))
ap.add_argument('--out', default=os.path.join(HERE, 'runs', 'bc.pt'))
ap.add_argument('--n', type=int, default=2048)
ap.add_argument('--decisions', type=int, default=450)
ap.add_argument('--epochs', type=int, default=4)
ap.add_argument('--mem', type=float, default=0.29)
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.core))
sys.path.insert(0, HERE)
import api  # noqa: E402
import venv as V  # noqa: E402
import league_core as LC  # noqa: E402
import scripted as SC  # noqa: E402

dev = torch.device('cuda')
torch.cuda.set_per_process_memory_fraction(args.mem)
nav = LC.FastNav(dev)
core = LC.Core(dev, nav)
n = args.n
env = V.VecArena(n, dev, seed=5)
sc = SC.Scripted('hold', dev, core)
w = torch.tensor([0.35, 0.15, 0.1, 0.1, 0.1, 0.1, 0.1], device=dev)  # PLAN_NAMES 順に合わせて下で並べ直す
names = SC.PLAN_NAMES
wt = torch.tensor([{'hold': 0.35, 'rush': 0.15}.get(k, 0.1) for k in names], device=dev)
plan0 = torch.multinomial(wt, n, replacement=True)
plan1 = torch.multinomial(wt, n, replacement=True)
vs_base = torch.rand(n, device=dev) < 0.4            # 相手が基準ボットの試合
bb = api.BaselineBot(n, dev)


class _Shim:
    direction = staticmethod(nav.direction)


bb.nav = _Shim()


def mirror(a, team):
    return api.to_env_actions(a, team, n, dev)


F, X, Y = [], [], []
t0 = time.time()
for d in range(args.decisions):
    o0, o1 = api.observe(env, 0), api.observe(env, 1)
    c0 = sc.choose(o0, plan0)
    c1 = sc.choose(o1, plan1)
    F.append(core.features(o0).half()); X.append(c0)
    m = ~vs_base
    F.append(core.features(o1)[m].half()); X.append(c1[m])
    # 少しだけでたらめに動かして、外れた場面も覚えさせる
    noise = torch.rand(n, 3, 1, device=dev) < 0.08
    rnd = torch.stack([torch.randint(0, h, (n, 3), device=dev) for h in LC.HEADS], -1)
    e0 = torch.where(noise, rnd, c0)
    e1 = torch.where(noise, rnd, c1)
    for rr in range(2):
        if rr:
            o0, o1 = api.observe(env, 0), api.observe(env, 1)
        a0 = core.low_level(o0, e0)
        a1 = core.low_level(o1, e1)
        ab = bb.act(o1)
        ab['dash_dir'] = a1['dash_dir']
        for k in a1:
            vv = ab[k] if k in ab else a1[k]
            a1[k] = torch.where(vs_base.view(-1, *([1] * (vv.dim() - 1))), vv.to(a1[k].dtype), a1[k])
        info = env.step(api.merge(mirror(a0, 0), mirror(a1, 1), env), auto_reset=True)
        nd = info['newly_done']
        if nd.any():
            k_ = int(nd.sum())
            plan0[nd] = torch.multinomial(wt, k_, replacement=True)
            plan1[nd] = torch.multinomial(wt, k_, replacement=True)
            vs_base[nd] = torch.rand(k_, device=dev) < 0.4
F = torch.cat(F)
Y = torch.cat(X)
print('集めた場面', F.shape[0], f'{time.time() - t0:.0f}s', flush=True)
net = LC.Net().to(dev)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
N = F.shape[0]
B = 8192
for ep in range(args.epochs):
    perm = torch.randperm(N, device=dev)
    tot, acc, cnt = 0.0, 0.0, 0
    for i in range(0, N - B + 1, B):
        idx = perm[i:i + B]
        lg, _ = net(F[idx].float())
        lp, _ = LC.logp_ent(lg, Y[idx])
        loss = -lp.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            pred, _ = LC.sample(lg, greedy=True)
            acc += float((pred == Y[idx]).float().mean())
        tot += float(loss)
        cnt += 1
    for g in opt.param_groups:
        g['lr'] *= 0.5
    print(f'epoch {ep} loss {tot / cnt:.3f} 一致率 {acc / cnt:.3f}', flush=True)
torch.save({'net': net.state_dict()}, args.out)
# 確認: 基準ボットと
sys.path.insert(0, HERE)


class P:
    def __init__(self, n_, greedy):
        self.ch = None
        self.k = 0
        self.g = greedy

    def reset(self, m):
        self.k = 0

    @torch.no_grad()
    def act(self, obs):
        if self.k % 2 == 0:
            lg, _ = net(core.features(obs))
            self.ch, _ = LC.sample(lg, self.g)
        self.k += 1
        return core.low_level(obs, self.ch)


for g in (False, True):
    r1 = api.play(P(128, g), api.BaselineBot(128, dev), 128, seed=11)
    r2 = api.play(P(128, g), api.BaselineBot(128, dev), 128, seed=12, swap=True)
    print('貪欲' if g else '確率', '基準ボットに', r1['a_win'] + r2['a_win'], '勝', r1['b_win'] + r2['b_win'], '敗', flush=True)
