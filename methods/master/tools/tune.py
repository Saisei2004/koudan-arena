"""数値の自動探索（自分の最良版との対戦で山登り）。研究室で切り離して動かす。
  python tune.py --out run1 --gens 40
1 世代: 王者の数値をずらした候補 M 個を 1 つのまとめ計算で同時に王者と戦わせ（左右入れ替え）、
上位を試合数を増やして確かめ直し、王者に 55% 以上勝ち、かつ基準ボット・固定の相手に崩れていなければ王者を交代。
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.environ.get('ARENA_CORE', os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, CORE)
sys.path.insert(0, HERE)
import torch  # noqa

import api  # noqa
import venv as V  # noqa
from ev import load_file  # noqa

# 探す数値: (名前, 種類, 幅, 下限, 上限)。mul=倍率で揺らす, add=足して揺らす
SPACE = [
    ('a_move', 'mul', 0.4, 0.0, 1.0), ('hyst', 'mul', 0.4, 0.0, 5), ('zone_w', 'mul', 0.3, 0.5, 30),
    ('zone_w_other', 'add', 0.8, 0.0, 10), ('s_zlos', 'mul', 0.4, 0.0, 20), ('s_zmin', 'add', 0.8, 0.0, 8),
    ('s_zmax', 'add', 1.0, 3.0, 14), ('b_zone', 'mul', 0.4, 0.0, 20), ('b_zd', 'add', 0.6, 0.0, 6),
    ('w_danger.0', 'mul', 0.4, 0.0, 1), ('w_danger.1', 'mul', 0.4, 0.0, 1), ('w_danger.2', 'mul', 0.4, 0.0, 1),
    ('w_opp.0', 'mul', 0.4, 0.0, 1), ('w_opp.1', 'mul', 0.4, 0.0, 1), ('w_opp.2', 'mul', 0.4, 0.0, 1),
    ('reload_danger', 'mul', 0.4, 0.0, 10), ('lowhp_danger', 'mul', 0.4, 0.0, 10),
    ('tol_s', 'mul', 0.25, 0.2, 3), ('tol_g', 'mul', 0.25, 0.2, 4), ('tol_b', 'mul', 0.25, 0.05, 0.8),
    ('b_fire_d', 'add', 0.4, 0.8, 3.5), ('focus', 'add', 0.4, 0.0, 5), ('zone_tgt', 'add', 0.4, 0.0, 5),
    ('lead', 'add', 0.15, 0.0, 1.5), ('b_chase', 'add', 1.5, 0.0, 15), ('b_dash_lo', 'add', 0.4, 0.0, 3),
    ('b_dash_hi', 'add', 0.4, 1.0, 4.5), ('s_roll_d', 'add', 0.5, 0.0, 5), ('g_shoot_ttk', 'add', 0.3, 0.0, 3),
    ('g_face_tol', 'add', 0.15, 0.1, 1.5), ('g_bar_d', 'add', 0.8, 0.0, 10), ('g_bar_zone', 'add', 0.6, 0.0, 6),
    ('dodge', 'mul', 0.4, 0.0, 6), ('strafe', 'add', 0.2, 0.0, 1.2), ('pack_hp', 'add', 0.1, 0.0, 0.9),
    ('pack_dist', 'add', 1.5, 0.0, 15), ('urgent_gauge', 'add', 0.1, 0.2, 1.0), ('zone_adv', 'add', 0.8, -3, 8),
    ('zone_push', 'add', 0.8, -2, 10), ('zone_enemy_own', 'add', 0.8, -2, 10),
    ('b_flank', 'add', 0.5, 0.0, 2.5),
    ('rl_s', 'add', 1.0, 0.5, 5.0), ('rl_b', 'add', 0.6, 0.5, 3.0), ('rl_g', 'add', 1.5, 0.5, 8.0),
]


def getp(P, k):
    if '.' in k:
        a, i = k.split('.')
        return P[a][int(i)]
    return P[k]


def setp(P, k, v):
    if '.' in k:
        a, i = k.split('.')
        P[a] = list(P[a])
        P[a][int(i)] = v
    else:
        P[k] = v


def mutate(P, rng, nk):
    Q = copy.deepcopy(P)
    keys = rng.sample(SPACE, nk)
    for k, kind, w, lo, hi in keys:
        v = getp(Q, k)
        z = rng.gauss(0, 1)
        if kind == 'mul':
            v = v * math.exp(w * z) if abs(v) > 1e-4 else abs(z) * w * 0.05
        else:
            v = v + w * z
        setp(Q, k, float(min(hi, max(lo, v))))
    return Q, [k[0] for k in keys]


@torch.no_grad()
def batch_vs(cls, sets, opp, G, seed, dev):
    """sets の各数値組を G 試合ずつ、相手 opp（Policy か 'baseline'）と左右入れ替えで。返り値: 各組の (点, ゲージ差)"""
    M = len(sets)
    n = M * G
    res = torch.zeros(M, device=dev)
    gd = torch.zeros(M, device=dev)
    for swap in (False, True):
        env = V.VecArena(n, dev, seed=seed + int(swap))
        a = cls(n, dev, param_batch=sets)
        b = opp(n) if callable(opp) else opp
        blue, orange = (b, a) if swap else (a, b)
        ones = torch.ones(n, dtype=torch.bool, device=env.dev)
        blue.reset(ones)
        orange.reset(ones)
        while not env.done.all():
            o0, o1 = api.observe(env, 0), api.observe(env, 1)
            a0 = api.to_env_actions(blue.act(o0), 0, n, env.dev)
            a1 = api.to_env_actions(orange.act(o1), 1, n, env.dev)
            env.step(api.merge(a0, a1, env), auto_reset=False)
        at = 1 if swap else 0
        w = (env.winner == at).float() + 0.5 * (env.winner == -1).float()
        res += w.view(M, G).mean(1) / 2
        gd += (env.gauge[:, at] - env.gauge[:, 1 - at]).view(M, G).mean(1) / 2
    return res.tolist(), gd.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='run1')
    ap.add_argument('--gens', type=int, default=40)
    ap.add_argument('--M', type=int, default=16)
    ap.add_argument('--G', type=int, default=32)
    ap.add_argument('--G2', type=int, default=128)
    ap.add_argument('--top', type=int, default=3)
    ap.add_argument('--start', default=None, help='最初の王者の params.json')
    ap.add_argument('--fixed', default='', help='固定の相手 policy.py（カンマ区切り）')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hours', type=float, default=99)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.29)
    dev = 'cuda'
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    base = load_file(os.path.join(HERE, '..', 'policy.py'), 8, dev)
    cls = type(base)
    champ = dict(base.P)
    if a.start:
        with open(a.start) as f:
            champ.update(json.load(f))
    nav = base.anav
    fixed = [f for f in a.fixed.split(',') if f]
    log = open(os.path.join(a.out, 'log.jsonl'), 'a')
    t_start = time.time()
    gen = 0
    while gen < a.gens and time.time() - t_start < a.hours * 3600:
        gen += 1
        t0 = time.time()
        muts = [mutate(champ, rng, rng.choice([1, 2, 2, 3, 4])) for _ in range(a.M)]
        sets = [m[0] for m in muts]
        champ_opp = lambda n: cls(n, dev, params=champ)
        sc, gd = batch_vs(cls, sets, champ_opp, a.G, 1000 * gen + a.seed, dev)
        key = [s + g / 400 for s, g in zip(sc, gd)]
        order = sorted(range(a.M), key=lambda i: -key[i])[:a.top]
        top = [sets[i] for i in order]
        sc2, gd2 = batch_vs(cls, top, champ_opp, a.G2, 500000 + 1000 * gen + a.seed, dev)
        best = max(range(len(top)), key=lambda i: sc2[i] + gd2[i] / 400)
        rec = dict(gen=gen, t=round(time.time() - t0), stage1=[round(x, 3) for x in sc],
                   top=[(muts[order[i]][1], round(sc2[i], 3), round(gd2[i], 1)) for i in range(len(top))])
        accept = False
        if sc2[best] > 0.55:
            # 崩れの確認: 基準ボットと固定の相手
            chk = [top[best], champ]
            sb, _ = batch_vs(cls, chk, lambda n: api.BaselineBot(n, dev, nav=nav), 64, 9000 + gen, dev)
            rec['baseline'] = [round(x, 3) for x in sb]
            ok = sb[0] >= sb[1] - 0.03
            for fpath in fixed:
                fo = lambda n, fp=fpath: load_file(fp, n, dev)
                sf, _ = batch_vs(cls, chk, fo, 64, 7000 + gen, dev)
                rec['fixed_' + os.path.basename(fpath)] = [round(x, 3) for x in sf]
                ok = ok and sf[0] >= sf[1] - 0.04
            accept = ok
        rec['accept'] = accept
        if accept:
            champ = top[best]
            with open(os.path.join(a.out, f'champ_{gen:03d}.json'), 'w') as f:
                json.dump(champ, f, ensure_ascii=False, indent=1)
            with open(os.path.join(a.out, 'champ.json'), 'w') as f:
                json.dump(champ, f, ensure_ascii=False, indent=1)
        log.write(json.dumps(rec, ensure_ascii=False) + '\n')
        log.flush()


if __name__ == '__main__':
    main()
