"""相手 X（黒箱）との試合で、自分がどう負けているかを集計する（勝敗・終了時刻・最初の撃破・占拠ゲージ）。
  python lossdiag.py runs/main2/ck_001086.pt 相手A [n]"""
import os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import api  # noqa: E402
import venv as V  # noqa: E402
import qcore as Q  # noqa: E402
sys.path.insert(0, os.path.expanduser('~/arena/sparring'))
from load_opponent import list_opponents, load_opponent  # noqa: E402
torch.cuda.set_per_process_memory_fraction(0.28)
dev = torch.device('cuda')
ck, who = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 128
net = Q.QNet(Q.FEAT_DIM, 512, 3).to(dev)
sd = torch.load(os.path.join(HERE, ck), map_location=dev)
net.load_state_dict(sd['net'] if 'net' in sd else sd)
net.eval()
geo = Q.Geo(dev)
opp = [p for p in list_opponents('qlearn') if p.endswith(who)][0]
for sw in (False, True):
    me = Q.Agent(n, dev, net, geo)
    ot = load_opponent(opp, n, 'cuda')
    env = V.VecArena(n, dev, seed=77 + sw)
    blue, orange = (ot, me) if sw else (me, ot)
    mine = 1 if sw else 0
    blue.reset(torch.ones(n, dtype=torch.bool, device=dev)); orange.reset(torch.ones(n, dtype=torch.bool, device=dev))
    fin = torch.zeros(n, dtype=torch.bool, device=dev)
    win = torch.full((n,), -2, device=dev, dtype=torch.long)
    endt = torch.zeros(n, device=dev)
    first = torch.full((n,), -1, device=dev, dtype=torch.long)   # 最初に撃破した側
    firstt = torch.zeros(n, device=dev)
    kills = torch.zeros(n, 2, device=dev)
    dm = torch.zeros(n, 2, device=dev)
    gg = torch.zeros(n, 2, device=dev)
    t = 0
    while not fin.all() and t < 2400:
        o0, o1 = api.observe(env, 0), api.observe(env, 1)
        with torch.no_grad():
            a0 = api.to_env_actions(blue.act(o0), 0, n, dev); a1 = api.to_env_actions(orange.act(o1), 1, n, dev)
        info = env.step(api.merge(a0, a1, env), auto_reset=False)
        t += 1
        live = ~fin
        dd = info['d_deaths']                   # 撃破された人（自チーム 0-2 / 相手 3-5）
        k0 = dd[:, 3:6].sum(1)                  # 青が撃破
        k1 = dd[:, 0:3].sum(1)
        newk = ((k0 > 0) | (k1 > 0)) & (first < 0) & live
        first = torch.where(newk, torch.where(k0 > 0, torch.zeros_like(first), torch.ones_like(first)), first)
        firstt = torch.where(newk, torch.full_like(firstt, t), firstt)
        kills[:, 0] += k0 * live; kills[:, 1] += k1 * live
        dm[:, 0] += info['dmg'][:, 0:3].sum(1) * live; dm[:, 1] += info['dmg'][:, 3:6].sum(1) * live
        gg[:, 0] += info['d_gauge'][:, 0].clamp(min=0) * live; gg[:, 1] += info['d_gauge'][:, 1].clamp(min=0) * live
        nd = info['newly_done'] & live
        win = torch.where(nd, info['winner'], win); endt = torch.where(nd, torch.full_like(endt, t), endt)
        fin |= nd
    w = win == mine; l = win == 1 - mine
    def m(x, msk): return float(x[msk].float().mean()) if msk.any() else float('nan')
    print(f'--- 自分は{"オレンジ" if sw else "青"}  勝 {int(w.sum())} 負 {int(l.sum())} 分 {int((win==-1).sum())}')
    print(f'  終了 tick  勝ち試合 {m(endt,w):.0f}  負け試合 {m(endt,l):.0f}')
    fm = (first == mine)
    print(f'  最初の撃破が自分: {float(fm.float().mean()):.2f}  その時刻 tick {m(firstt, first>=0):.0f}')
    print(f'  最初に撃破した側が自分の試合の勝率 {m(w, fm):.2f} / 相手が先の試合の勝率 {m(w, (first==1-mine)):.2f}')
    print(f'  負け試合: 撃破 自分 {m(kills[:,mine], l):.2f} 相手 {m(kills[:,1-mine], l):.2f}  ダメージ 与 {m(dm[:,mine], l):.0f} 受 {m(dm[:,1-mine], l):.0f}  占拠ゲージ 自分 {m(gg[:,mine], l):.0f} 相手 {m(gg[:,1-mine], l):.0f}')
    print(f'  勝ち試合: 撃破 自分 {m(kills[:,mine], w):.2f} 相手 {m(kills[:,1-mine], w):.2f}  ダメージ 与 {m(dm[:,mine], w):.0f} 受 {m(dm[:,1-mine], w):.0f}  占拠ゲージ 自分 {m(gg[:,mine], w):.0f} 相手 {m(gg[:,1-mine], w):.0f}')
