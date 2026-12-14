"""master の評価道具。core を sys.path に足して、2 つの選手を n 試合ずつ左右入れ替えで戦わせる。
  python ev.py --a policy.py --b baseline --n 128
  --a/--b: 'baseline' / 'random' / policy.py のパス（params は --pa JSON で上書き）
"""
import argparse
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.environ.get('ARENA_CORE', os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, CORE)
import torch  # noqa

import api  # noqa
import venv as V  # noqa


def load_file(path, n, device, params=None):
    path = os.path.abspath(path)
    name = 'm_' + str(abs(hash(path)))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(path))
    spec.loader.exec_module(mod)
    sys.path.pop(0)
    try:
        return mod.Policy(n, device, params=params) if params else mod.Policy(n, device)
    except TypeError:
        return mod.Policy(n, device)


def make(spec, n, device, params=None, nav=None):
    if spec == 'baseline':
        return api.BaselineBot(n, device, nav=nav)
    if spec == 'random':
        return api.RandomBot(n, device)
    if spec.startswith('相手'):
        sp = os.environ.get('ARENA_SPAR', os.path.join(CORE, 'sparring'))
        if sp not in sys.path:
            sys.path.insert(0, sp)
        from load_opponent import load_opponent
        return load_opponent(os.path.join(sp, 'master', spec), n, device)
    return load_file(spec, n, device, params)


@torch.no_grad()
def match(pa, pb, n, device='cuda', seed=0, swap=False, timing=False):
    """返り値: a から見た 勝ち・負け・引き分け・ゲージ差の平均・撃破差・考える時間"""
    env = V.VecArena(n, device, seed=seed)
    blue, orange = (pb, pa) if swap else (pa, pb)
    ones = torch.ones(n, dtype=torch.bool, device=env.dev)
    blue.reset(ones)
    orange.reset(ones)
    finished = torch.zeros(n, dtype=torch.bool, device=env.dev)
    result = torch.full((n,), -2, dtype=torch.long, device=env.dev)
    gfin = torch.zeros(n, 2, device=env.dev)
    kfin = torch.zeros(n, 2, device=env.dev)
    ta, steps = 0.0, 0
    own = torch.zeros(4, device=env.dev)
    inz = torch.zeros(6, device=env.dev)
    live = 0.0
    Zt = torch.tensor(api.ZONE, device=env.dev)
    at = 1 if swap else 0
    while not finished.all():
        o0, o1 = api.observe(env, 0), api.observe(env, 1)
        if timing:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        a0 = api.to_env_actions(blue.act(o0), 0, n, env.dev)
        if timing:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        a1 = api.to_env_actions(orange.act(o1), 1, n, env.dev)
        if timing:
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        ta += (t2 - t1) if swap else (t1 - t0)
        info = env.step(api.merge(a0, a1, env), auto_reset=False)
        newly = info['newly_done'] & ~finished
        result = torch.where(newly, info['winner'], result)
        gfin = torch.where(newly[:, None], env.gauge, gfin)
        k = torch.stack([env.kills[:, :3].sum(1), env.kills[:, 3:].sum(1)], 1).float()
        kfin = torch.where(newly[:, None], k, kfin)
        act_ = ~finished
        live += float(act_.sum())
        ow = env.owner
        for k, v in enumerate((at, 1 - at, 2, -1)):
            own[k] += ((ow == v) & act_).sum()
        iz = env.alive & ((env.pos - Zt).norm(dim=-1) < 1.0)
        inz += (iz & act_[:, None]).float().sum(0)
        finished |= newly
        steps += 1
    w = int((result == at).sum())
    l = int((result == 1 - at).sum())
    d = int((result == -1).sum())
    gd = float((gfin[:, at] - gfin[:, 1 - at]).mean())
    kd = float((kfin[:, at] - kfin[:, 1 - at]).mean())
    own = (own / live).tolist()
    inz = (inz / live).tolist()
    inz_a = inz[3:] if swap else inz[:3]
    return dict(own_a=own[0], own_b=own[1], contest=own[2], inz_S=inz_a[0], inz_B=inz_a[1], inz_G=inz_a[2],
                w=w, l=l, d=d, gd=gd, kd=kd, ka=float(kfin[:, at].mean()), kb=float(kfin[:, 1 - at].mean()),
                ms=1000 * ta / steps, steps=steps)


def series(pa, pb, n, device='cuda', seed=0, timing=False):
    r1 = match(pa, pb, n, device, seed=seed, swap=False, timing=timing)
    r2 = match(pa, pb, n, device, seed=seed + 1, swap=True, timing=timing)
    tot = {k: r1[k] + r2[k] for k in ('w', 'l', 'd')}
    tot['gd'] = (r1['gd'] + r2['gd']) / 2
    tot['kd'] = (r1['kd'] + r2['kd']) / 2
    tot['ka'] = (r1['ka'] + r2['ka']) / 2
    tot['kb'] = (r1['kb'] + r2['kb']) / 2
    tot['ms'] = (r1['ms'] + r2['ms']) / 2
    for k in ('own_a', 'own_b', 'contest', 'inz_S', 'inz_B', 'inz_G'):
        tot[k] = (r1[k] + r2[k]) / 2
    tot['score'] = (tot['w'] + 0.5 * tot['d']) / (2 * n)
    tot['blue'] = r1['w'] / n
    tot['orange'] = r2['w'] / n
    return tot


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', default=os.path.join(HERE, '..', 'policy.py'))
    ap.add_argument('--b', default='baseline')
    ap.add_argument('--pa', default=None)
    ap.add_argument('--pb', default=None)
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--timing', action='store_true')
    a = ap.parse_args()
    dev = 'cuda'
    if os.environ.get('ARENA_CORE'):
        torch.cuda.set_per_process_memory_fraction(0.29)
    nav = api.Nav(dev)
    pa = make(a.a, a.n, dev, json.loads(a.pa) if a.pa else None, nav)
    pb = make(a.b, a.n, dev, json.loads(a.pb) if a.pb else None, nav)
    t0 = time.time()
    r = series(pa, pb, a.n, dev, seed=a.seed, timing=a.timing)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, ensure_ascii=False),
          f'{time.time() - t0:.0f}s')
