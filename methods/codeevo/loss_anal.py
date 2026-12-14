"""負け試合と勝ち試合の比べ。python loss_anal.py <自分> <相手> [n]  （青側のみ）"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import evo
import api, game as G, venv as V
a, b = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 64
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
env = V.VecArena(n, dev, seed=11)
pa, pb = evo.make(a, n, dev), evo.make(b, n, dev)
for p in (pa, pb):
    p.reset(torch.ones(n, dtype=torch.bool, device=dev))
fin = torch.zeros(n, dtype=torch.bool, device=dev)
res = torch.full((n,), -2, dtype=torch.long, device=dev)
tend = torch.zeros(n, device=dev)
prev_alive = env.alive.clone()
deaths = torch.zeros(n, 6, device=dev)
first_death_t = torch.full((n, 2), 999.0, device=dev)   # 青/橙 最初の死
gs = {}
step = 0
with torch.no_grad():
    while not fin.all() and step < 2400:
        o0, o1 = api.observe(env, 0), api.observe(env, 1)
        a0 = api.to_env_actions(pa.act(o0), 0, n, dev)
        a1 = api.to_env_actions(pb.act(o1), 1, n, dev)
        info = env.step(api.merge(a0, a1, env), auto_reset=False)
        live = ~fin
        died = prev_alive & ~env.alive
        deaths += died.float() * live[:, None]
        t = (step + 1) * G.DT
        for side, sl in ((0, slice(0, 3)), (1, slice(3, 6))):
            d = died[:, sl].any(1) & live & (first_death_t[:, side] > 998)
            first_death_t[:, side] = torch.where(d, torch.full_like(first_death_t[:, side], t), first_death_t[:, side])
        prev_alive = env.alive.clone()
        if (step + 1) % 200 == 0:
            gs[round(t)] = (env.gauge[:, 0].clone(), env.gauge[:, 1].clone(), fin.clone())
        newly = info['newly_done'] & ~fin
        res = torch.where(newly, info['winner'], res)
        tend = torch.where(newly, torch.full_like(tend, t), tend)
        fin |= newly
        step += 1
w = res == 0
l = res == 1
print(f'{a} 対 {b} 青のみ n={n}: 勝 {int(w.sum())} 負 {int(l.sum())}')
for name, m in (('勝ち', w), ('負け', l)):
    if int(m.sum()) == 0:
        continue
    print(f'--- {name} {int(m.sum())} 試合')
    print(f'  終了時刻 平均 {tend[m].mean():.0f}s')
    print(f'  最初の死 自 {first_death_t[m,0][first_death_t[m,0]<998].mean():.1f}s 敵 {first_death_t[m,1][first_death_t[m,1]<998].mean():.1f}s')
    print(f'  死んだ数 自 S/B/G {deaths[m,0].mean():.1f} {deaths[m,1].mean():.1f} {deaths[m,2].mean():.1f}  敵 {deaths[m,3].mean():.1f} {deaths[m,4].mean():.1f} {deaths[m,5].mean():.1f}')
    for tt, (g0, g1, f) in sorted(gs.items()):
        mm = m & ~f
        if int(mm.sum()):
            print(f'  t={tt:3d}s ゲージ 自 {g0[mm].mean():5.1f} 敵 {g1[mm].mean():5.1f}  （続行 {int(mm.sum())}）')
