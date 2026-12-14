"""出発点づくり: 手書きの先生（pbt_feat.teacher）の手を真似させる（後半は生徒が動かし先生が答えを付ける DAgger）。
  python bc_pretrain.py --core ~/arena/core --out runs/bc.pt --steps 3000
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument('--core', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
ap.add_argument('--out', default='runs/bc.pt')
ap.add_argument('--N', type=int, default=1024)
ap.add_argument('--steps', type=int, default=3000)
ap.add_argument('--mem', type=float, default=0.29)
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.core))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import api  # noqa
import venv as V  # noqa
import pbt_feat as PF  # noqa
import pbt_net as PN  # noqa

dev = torch.device('cuda')
if args.mem < 1:
    torch.cuda.set_per_process_memory_fraction(args.mem)
N = args.N
feat = PF.Feat('cuda')
HM = PF.head_mask(dev)
base = api.BaselineBot(N // 2, 'cuda')
p = PN.init_params(1, dev)
for v in p.values():
    v.requires_grad_(True)
opt = torch.optim.Adam(p.values(), lr=5e-4)
env = V.VecArena(N, 'cuda', seed=5)
hold = torch.zeros(2 * N, 3, 7, dtype=torch.long, device=dev)
t0 = time.time()
half = N // 2      # 前半の試合は 先生/生徒 対 基準ボット、後半は 先生/生徒 どうし
for step in range(args.steps):
    o = {k: torch.cat([a, b], 0) for (k, a), b in zip(api.observe(env, 0).items(), api.observe(env, 1).values()) if k != 'team'}
    c = feat.prep(o)
    with torch.no_grad():
        x = feat.features(o, c)
        lab = PF.teacher(feat, o, c)
    if step % 2 == 0:
        with torch.no_grad():
            frac_student = min(0.7, step / args.steps * 1.4)
            stu = PN.sample(PN.forward(p, x[None], value=False)[0][0])
            noisy = PF.teacher(feat, o, c, eps=0.08)
            use_s = (torch.rand(2 * N, device=dev) < frac_student)[:, None, None]
            hold = torch.where(use_s, stu, noisy)
    act = feat.decode(o, c, hold)
    # 前半の試合のオレンジ側は基準ボット
    bidx = torch.arange(N, N + half, device=dev)
    ba = base.act({k: v[bidx] for k, v in o.items()})
    for k in ('move', 'aim', 'fire', 'ability', 'shield', 'reload'):
        act[k] = act[k].clone()
        act[k][bidx] = ba[k].to(act[k].dtype)
    a0 = api.to_env_actions({k: v[:N] for k, v in act.items()}, 0, N, dev)
    a1 = api.to_env_actions({k: v[N:] for k, v in act.items()}, 1, N, dev)
    env.step(api.merge(a0, a1, env), auto_reset=True)
    # 学習（基準ボットの席は除く）
    keep = torch.cat([torch.arange(N, device=dev), torch.arange(N + half, 2 * N, device=dev)])
    sel = keep[torch.randperm(keep.numel(), device=dev)[:1024]]
    lg, _ = PN.forward(p, x[sel][None], value=False)
    lp, _ = PN.logp_ent(lg[0], lab[sel], HM)
    loss = -lp.mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 200 == 0:
        with torch.no_grad():
            acc = (PN.sample(lg[0], greedy=True) == lab[sel]).float().mean((0, 1))
        print(f'{step} loss {loss.item():.3f} 一致 ' + ' '.join(f'{a:.2f}' for a in acc.tolist()) + f'  {time.time() - t0:.0f}s', flush=True)
torch.save({'params': {k: v.detach().cpu() for k, v in p.items()}, 'info': {'bc': True}}, args.out)
print('保存', args.out)
