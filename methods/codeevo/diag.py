"""負けた試合の様子を数字で見る（動画のかわり）。
  python diag.py g000 baseline --n 128 --trace 0
試合全体の集計（役割ごとの撃破・倒され、円にいた割合、試合時間、勝ち方）と、1 試合の 1 秒ごとの様子を出す。
集計は環境の中身を使う（学習・解析用。大会で動く Policy は使わない）。
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
sys.path.insert(0, HERE)
import api  # noqa: E402
import game as G  # noqa: E402
import venv as V  # noqa: E402
import evo  # noqa: E402


@torch.no_grad()
def run(a, b, n=128, seed=0, trace=None, swap=False, max_steps=None, quiet=False):
    dev = torch.device('cuda')
    env = V.VecArena(n, dev, seed=seed)
    pa, pb = evo.make(a, n), evo.make(b, n)
    blue, orange = (pb, pa) if swap else (pa, pb)
    me = 1 if swap else 0
    for p in (blue, orange):
        p.reset(torch.ones(n, dtype=torch.bool, device=dev))
    fin = torch.zeros(n, dtype=torch.bool, device=dev)
    res = torch.full((n,), -2, dtype=torch.long, device=dev)
    T = torch.zeros(n, device=dev)
    inzone = torch.zeros(n, 6, device=dev)
    first_zone = torch.full((n, 2), 999.0, device=dev)
    dmg = torch.zeros(n, 6, device=dev)
    steps = 0
    lines = []
    while not fin.all():
        o0, o1 = api.observe(env, 0), api.observe(env, 1)
        a0 = api.to_env_actions(blue.act(o0), 0, n, dev)
        a1 = api.to_env_actions(orange.act(o1), 1, n, dev)
        info = env.step(api.merge(a0, a1, env), auto_reset=False)
        live = ~fin
        dmg += info['dmg'] * live[:, None]
        z = env.alive & ((env.pos - torch.tensor(G.ZONE, device=dev)).norm(dim=-1) < G.ZONE_R)
        inzone += z.float() * live[:, None]
        T += live.float()
        tz = torch.stack([z[:, :3].any(1), z[:, 3:].any(1)], 1)
        first_zone = torch.where(tz & (first_zone > 998), steps * G.DT, first_zone)
        newly = info['newly_done'] & ~fin
        res = torch.where(newly, info['winner'], res)
        fin |= newly
        steps += 1
        if trace is not None and steps % 20 == 0 and not bool(fin[trace]):
            i = trace
            s = f"t={steps * G.DT:5.1f} ゲージ 青{env.gauge[i, 0]:5.1f} 橙{env.gauge[i, 1]:5.1f} 持ち主{int(env.owner[i]):2d} |"
            for k in range(6):
                if k == 3:
                    s += ' ||'
                p = env.pos[i, k]
                s += f" {'SBG'[k % 3]}({p[0]:4.1f},{p[1]:3.1f}) {max(0, float(env.hp[i, k])):3.0f}" if bool(env.alive[i, k]) else f" {'SBG'[k % 3]}  死{float(env.respawn[i, k]):4.1f}     "
            lines.append(s)
        if max_steps and steps >= max_steps:
            break
    mine = slice(0, 3) if me == 0 else slice(3, 6)
    theirs = slice(3, 6) if me == 0 else slice(0, 3)
    win = (res == me).float().mean().item()
    lose = (res == 1 - me).float().mean().item()
    out = {
        'win': win, 'lose': lose, 'len': (T.mean() * G.DT).item(),
        'kills_me': env.kills[:, mine].float().mean(0).tolist(), 'kills_them': env.kills[:, theirs].float().mean(0).tolist(),
        'zone_me': (inzone[:, mine] / T[:, None]).mean(0).tolist(), 'zone_them': (inzone[:, theirs] / T[:, None]).mean(0).tolist(),
        'first_zone_me': first_zone[:, me].clamp(max=120).mean().item(), 'first_zone_them': first_zone[:, 1 - me].clamp(max=120).mean().item(),
        'dmg_me': dmg[:, mine].mean(0).tolist(), 'dmg_them': dmg[:, theirs].mean(0).tolist(),
        'gauge_me': env.gauge[:, me].mean().item(), 'gauge_them': env.gauge[:, 1 - me].mean().item(),
    }
    if not quiet:
        f = lambda v: ' '.join(f'{x:5.2f}' for x in v)
        print(f"{a} が{'オレンジ' if swap else '青'}: 勝 {win:.1%} 負 {lose:.1%}  平均 {out['len']:.0f}s  ゲージ 自{out['gauge_me']:.0f} 敵{out['gauge_them']:.0f}")
        print(f"  撃破(S B G)    自 {f(out['kills_me'])}   敵 {f(out['kills_them'])}")
        print(f"  与えた傷       自 {f(out['dmg_me'])}   敵 {f(out['dmg_them'])}")
        print(f"  円にいた割合   自 {f(out['zone_me'])}   敵 {f(out['zone_them'])}")
        print(f"  初めて円に入る 自 {out['first_zone_me']:.1f}s 敵 {out['first_zone_them']:.1f}s")
        for l in lines:
            print(l)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b', nargs='?', default='baseline')
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--trace', type=int, default=None)
    ap.add_argument('--swap', action='store_true')
    ap.add_argument('--max_steps', type=int, default=None)
    a = ap.parse_args()
    run(a.a, a.b, a.n, a.seed, a.trace, a.swap, a.max_steps)
