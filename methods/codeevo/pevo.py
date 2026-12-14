"""数だけを揺らす進化（1+λ の山登り）。コードの書き換え（cands/*.py）の後に、その PARAMS を詰める。

  python pevo.py g010 --lam 6 --rounds 8 --n 256 --jobs 6
子は cands/<親>_pK.json（{"base": 元の .py, "params": {...}, "note": ...}）。
各回: 子 λ 個を「今の親」と 512 試合ずつ対戦 → 一番良い子が 53% を超えたら親を置き換え。
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evo  # noqa: E402

MAXPAR = int(os.environ.get('PEVO_MAXPAR', '2'))


def root_of(name):
    js = os.path.join(evo.CANDS, name + '.json')
    if os.path.exists(js):
        c = json.load(open(js, encoding='utf-8'))
        b, p = root_of(c['base'])
        p = dict(p)
        p.update(c.get('params', {}))
        return b, p
    mod = evo._module(name)
    return name, {}


def _blocked(x, y, pad=0.32):
    import api
    import numpy as np
    rects = list(api.WALLS) + [(c[0] - 0.32, c[1] - 0.32, c[0] + 0.32, c[1] + 0.32) for c in api.CRATES]
    for r in rects:
        dx = max(r[0] - x, x - r[2], 0)
        dy = max(r[1] - y, y - r[3], 0)
        if dx * dx + dy * dy < pad * pad:
            return True
    return False


def mutate(params, rng, rate=None):
    out, changed = dict(params), []
    keys = list(params)
    if rate is None:
        rate = min(0.35, 3.0 / max(1, len(keys)))   # 1 回に平均 3 個ほど変える
    while not changed:
        for k in keys:
            v = params[k]
            if rng.random() > rate:
                continue
            if isinstance(v, bool):
                out[k] = not v
            elif k.startswith('use_') and isinstance(v, (int, float)):
                out[k] = 0.0 if v > 0 else 1.0
            elif isinstance(v, (int, float)):
                f = rng.lognormvariate(0, 0.25)
                nv = v * f if v != 0 else rng.gauss(0, 0.3)
                out[k] = round(nv, 3) if isinstance(v, float) else max(0, int(round(nv)))
            elif isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
                for _ in range(50):
                    q = [round(min(15.6, max(0.4, v[0] + rng.gauss(0, 0.35))), 2), round(min(9.6, max(0.4, v[1] + rng.gauss(0, 0.35))), 2)]
                    if not _blocked(*q):
                        break
                else:
                    continue
                out[k] = q
            else:
                continue
            changed.append(k)
    return out, changed


def run(parent, lam, rounds, n, jobs, seed, league=(), n_league=96):
    rng = random.Random(seed)
    base, cur_params = root_of(parent)
    full = dict(evo._module(base).PARAMS)
    full.update(cur_params)
    cur = parent
    log = open(os.path.join(HERE, 'logs', f'pevo_{parent}.log'), 'a', encoding='utf-8')
    k0 = len([f for f in os.listdir(evo.CANDS) if f.startswith(parent + '_p')])
    for r in range(rounds):
        kids = []
        for j in range(lam):
            p, ch = mutate(full, rng)
            name = f'{parent}_p{k0 + r * lam + j}'
            diff = {k: p[k] for k in ch}
            json.dump({'base': base, 'params': {**cur_params, **{k: p[k] for k in p if p[k] != evo._module(base).PARAMS.get(k)}},
                       'note': f'{cur} から ' + json.dumps(diff, ensure_ascii=False)},
                      open(os.path.join(evo.CANDS, name + '.json'), 'w', encoding='utf-8'), ensure_ascii=False)
            kids.append((name, p))
        names = [k for k, _ in kids]
        # 対戦: 親とは n 試合ずつ（子を jobs 個に分けて）、リーグの相手とは n_league 試合ずつ（親も入れて）
        jobs_list = [(cur, names[i::jobs], n) for i in range(jobs) if names[i::jobs]]
        jobs_list += [(lo, names + [cur], n_league) for lo in league if lo != cur]
        # 同時に動かす GPU の処理は MAXPAR 本まで（12/14 01:40 の割り当て: 1 担当 3 本まで）
        cmds = [(opp, [sys.executable, '-u', os.path.join(HERE, 'evo.py'), 'multi', opp] + ch + ['--n', str(nn), '--seed', str(rng.randrange(10 ** 9))])
                for opp, ch, nn in jobs_list]
        table = {}
        outs = []
        running = []
        while cmds or running:
            while cmds and len(running) < MAXPAR:
                opp, cmd = cmds.pop(0)
                running.append((opp, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
            opp, p = running.pop(0)
            outs.append((opp, p, p.communicate()[0]))
        for opp, p, txt in outs:
            for line in txt.splitlines():
                m = re.match(r'(\S+) 対 (\S+): (\d+)勝 (\d+)敗 (\d+)分', line)
                if m:
                    w, l, d = map(int, m.groups()[2:])
                    table[(m.group(1), m.group(2))] = (w + 0.5 * d) / max(1, w + l + d)
            if p.returncode != 0:
                print(txt[-1500:], file=log, flush=True)
        lg = [lo for lo in league if lo != cur]
        vs_cur = {k: table.get((k, cur), 0.0) for k in names}
        lscore = {k: (sum(table.get((k, lo), 0.0) for lo in lg) / len(lg) if lg else 0.5) for k in names + [cur]}
        score = {k: 0.5 * vs_cur[k] + 0.5 * lscore[k] for k in names}
        cur_score = 0.5 * 0.5 + 0.5 * lscore[cur]
        best = max(score, key=score.get)
        msg = f"[{time.strftime('%H:%M:%S')}] 回 {r}: 親 {cur}（リーグ {lscore[cur]:.3f}）  " + '  '.join(
            f'{k}={vs_cur[k]:.3f}/{lscore[k]:.3f}' for k in sorted(names, key=lambda x: -score[x]))
        ok = vs_cur[best] > 0.52 and score[best] > cur_score + 0.015
        if ok:
            # 選んだ偏りを消すため、別の種で親ともう一度
            txt = subprocess.run([sys.executable, '-u', os.path.join(HERE, 'evo.py'), 'multi', cur, best, '--n', str(n),
                                  '--seed', str(rng.randrange(10 ** 9))], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
            m = re.search(r'(\S+) 対 (\S+): (\d+)勝 (\d+)敗 (\d+)分', txt)
            w, l, d = map(int, m.groups()[2:]) if m else (0, 1, 0)
            again = (w + 0.5 * d) / max(1, w + l + d)
            msg_again = f'  再確認 {again:.3f}'
        else:
            again, msg_again = 0, ''
        if ok and again > 0.505:
            cur = best
            full = dict(dict(kids)[best])
            cur_params = json.load(open(os.path.join(evo.CANDS, best + '.json'), encoding='utf-8'))['params']
            msg += msg_again + f'  → 親を {best} に'
        else:
            msg += msg_again
        print(msg, file=log, flush=True)
        print(msg, flush=True)
    print(f'最終 {cur}', file=log, flush=True)
    print(f'最終 {cur}', flush=True)
    return cur


if __name__ == '__main__':
    import torch
    torch.cuda.set_per_process_memory_fraction(0.29)
    ap = argparse.ArgumentParser()
    ap.add_argument('parent')
    ap.add_argument('--lam', type=int, default=6)
    ap.add_argument('--rounds', type=int, default=6)
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--league', default='')
    ap.add_argument('--n_league', type=int, default=128)
    a = ap.parse_args()
    run(a.parent, a.lam, a.rounds, a.n, a.jobs, a.seed, [x for x in a.league.split(',') if x], a.n_league)
