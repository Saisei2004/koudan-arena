"""負け方の観察: 練習相手との n 試合の、時間帯ごとの撃破・ダメージ・陣地ゲージの差（黒箱のまま結果だけ見る）"""
import argparse, os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--core', required=True); ap.add_argument('--spar', required=True)
ap.add_argument('--w', required=True); ap.add_argument('--opp', default='D'); ap.add_argument('--n', type=int, default=128)
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.core)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(args.spar))
import api, venv as V, league_core as LC
from load_opponent import list_opponents, load_opponent
dev = torch.device('cuda'); core = LC.Core(dev)
sd = torch.load(args.w, map_location='cpu')['net']
class NetPol:
    def __init__(s):
        s.net = LC.Net().to(dev); s.net.load_state_dict(sd); s.net.eval(); s.k = 0
    def reset(s, m): s.k = 0
    @torch.no_grad()
    def act(s, obs):
        if s.k % 2 == 0:
            lg, _ = s.net(core.features(obs)); s.ch, _ = LC.sample(lg, False)
        s.k += 1
        return core.low_level(obs, s.ch)
p = [x for x in list_opponents('league') if x.endswith('相手' + args.opp)][0]
n = args.n
for swap in (False, True):
    a, b = NetPol(), load_opponent(p, n, dev)
    env = V.VecArena(n, dev, seed=5)
    blue, orange = (b, a) if swap else (a, b)
    blue.reset(torch.ones(n, dtype=torch.bool, device=dev)); orange.reset(torch.ones(n, dtype=torch.bool, device=dev))
    fin = torch.zeros(n, dtype=torch.bool, device=dev); res = torch.full((n,), -2, device=dev, dtype=torch.long)
    me = 1 if swap else 0
    K = {}  # bucket -> [my kills, opp kills, my dmg, opp dmg, my gauge, opp gauge]
    t = 0; endt = torch.zeros(n, device=dev)
    while not fin.all() and t < 3000:
        o0, o1 = api.observe(env, 0), api.observe(env, 1)
        a0 = api.to_env_actions(blue.act(o0), 0, n, dev); a1 = api.to_env_actions(orange.act(o1), 1, n, dev)
        info = env.step(api.merge(a0, a1, env), auto_reset=False)
        live = ~fin
        k6, dm, dg = info['d_kills'], info['dmg'], info['d_gauge']
        mk = (k6[:, :3].sum(1) if me == 0 else k6[:, 3:].sum(1)); ok = (k6[:, 3:].sum(1) if me == 0 else k6[:, :3].sum(1))
        md = (dm[:, :3].sum(1) if me == 0 else dm[:, 3:].sum(1)); od = (dm[:, 3:].sum(1) if me == 0 else dm[:, :3].sum(1))
        mg = dg[:, me]; og = dg[:, 1 - me]
        bk = t // 100
        r = K.setdefault(bk, torch.zeros(6, device=dev))
        for i, v in enumerate((mk, ok, md, od, mg, og)):
            r[i] += (v * live).sum()
        newly = info['newly_done'] & ~fin
        res = torch.where(newly, info['winner'], res); endt = torch.where(newly, torch.full_like(endt, t), endt); fin |= newly; t += 1
    w = int((res == me).sum()); l = int((res == 1 - me).sum())
    print('swap', swap, 'win', w, 'loss', l, 'draw', n - w - l, 'mean end step', float(endt.mean()))
    for bk in sorted(K):
        r = (K[bk] / n).tolist()
        print(f'  steps {bk*100:4d}-: 撃破 自{r[0]:.2f}/敵{r[1]:.2f}  ダメ 自{r[2]:.0f}/敵{r[3]:.0f}  ゲージ 自{r[4]:.1f}/敵{r[5]:.1f}')
