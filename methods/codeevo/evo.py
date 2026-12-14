"""codeevo の評価装置: 候補（cands/*.py）を対戦させ、記録を残し、強さの点数（Elo）を出す。

  python evo.py eval g001 g002 ...        # 基準ボット＋現在の上位（archive の top）と対戦して記録
  python evo.py rr g000 g001 ... --n 128  # 指定した候補どうしの総当たり
  python evo.py table                     # 全記録から Elo を計算して表に
  python evo.py time g001                 # 64 試合ぶんの考える時間

候補の指定: 名前（cands/<名前>.py）。引数を変えた子は cands/<名前>.json に {"base": "g003", "params": {...}} を置く。
記録: matches.jsonl（1 行 1 対戦）、archive.json（候補ごとの親・説明・成績）
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, CORE)
sys.path.insert(0, HERE)
import api  # noqa: E402

CANDS = os.path.join(HERE, 'cands')
MATCHES = os.path.join(HERE, 'matches.jsonl')
ARCHIVE = os.path.join(HERE, 'archive.json')
_mods = {}


def _module(name):
    if name not in _mods:
        path = os.path.join(CANDS, name + '.py')
        spec = importlib.util.spec_from_file_location(f'cand_{name}', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _mods[name] = mod
    return _mods[name]


_SP_DIR = None
_SP_MOD = None


def _sparring():
    """練習相手の読み込み係（sparring/load_opponent.py）。中身は黒箱として対戦にだけ使う"""
    global _SP_DIR, _SP_MOD
    if _SP_MOD is None:
        import importlib.util
        cands = [os.path.expanduser('~/arena/sparring')]
        d = HERE
        for _ in range(6):
            d = os.path.dirname(d)
            cands.append(os.path.join(d, 'sparring'))
        root = next(c for c in cands if os.path.exists(os.path.join(c, 'load_opponent.py')))
        spec = importlib.util.spec_from_file_location('load_opponent', os.path.join(root, 'load_opponent.py'))
        _SP_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_SP_MOD)
        _SP_DIR = os.path.join(root, 'codeevo')
    return _SP_MOD


def make(name, n, dev='cuda'):
    if name == 'baseline':
        return api.BaselineBot(n, dev)
    if name.startswith('sp') and len(name) == 3:  # 配られた練習相手（黒箱）spA〜spG
        sp = _sparring()
        # 自分の common などが sys.modules に残っていると相手の同名モジュールとぶつかるので、読み込む間だけ外す
        mine = {k: m for k, m in list(sys.modules.items())
                if (getattr(m, '__file__', None) or '') and os.path.realpath(m.__file__).startswith(HERE)}
        for k in mine:
            del sys.modules[k]
        try:
            return sp.load_opponent(os.path.join(_SP_DIR, '相手' + name[2]), n, dev)
        finally:
            sys.modules.update(mine)
    js = os.path.join(CANDS, name + '.json')
    if os.path.exists(js):
        cfg = json.load(open(js, encoding='utf-8'))
        return _module(cfg['base']).Policy(n, dev, params=cfg.get('params'))
    return _module(name).Policy(n, dev)


def match(a, b, n=128, seed=0, dev='cuda'):
    """a 対 b を左右入れ替えて n 試合ずつ。a から見た 勝・負・分"""
    pa, pb = make(a, n, dev), make(b, n, dev)
    r1 = api.play(pa, pb, n, dev, seed=seed)
    pa, pb = make(a, n, dev), make(b, n, dev)
    r2 = api.play(pa, pb, n, dev, seed=seed + 1, swap=True)
    w, l, d = r1['a_win'] + r2['a_win'], r1['b_win'] + r2['b_win'], r1['draw'] + r2['draw']
    rec = {'a': a, 'b': b, 'w': w, 'l': l, 'd': d, 'n': 2 * n, 'seed': seed, 'time': time.strftime('%m-%d %H:%M:%S'),
           'side': [r1['a_win'], r1['b_win'], r2['a_win'], r2['b_win']]}
    with open(MATCHES, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    return rec


@torch.no_grad()
def _multi_play(cands, opp, n, dev, seed, swap):
    """cands[k] が試合 [k*n,(k+1)*n) を受け持ち、opp が全試合の相手をする 1 つの環境"""
    import venv as V
    K = len(cands)
    N = K * n
    env = V.VecArena(N, dev, seed=seed)
    pcs = [make(c, n, dev) for c in cands]
    po = make(opp, N, dev)
    ones = lambda m: torch.ones(m, dtype=torch.bool, device=env.dev)
    for p in pcs:
        p.reset(ones(n))
    po.reset(ones(N))
    ct, ot = (1, 0) if swap else (0, 1)
    fin = torch.zeros(N, dtype=torch.bool, device=env.dev)
    res = torch.full((N,), -2, dtype=torch.long, device=env.dev)
    while not fin.all():
        oc, oo = api.observe(env, ct), api.observe(env, ot)
        acts = []
        for k, p in enumerate(pcs):
            sl = slice(k * n, (k + 1) * n)
            acts.append(p.act({key: (v[sl] if torch.is_tensor(v) else v) for key, v in oc.items()}))
        keys = set.intersection(*[set(a) for a in acts])
        if 'dash_dir' in keys or any('dash_dir' in a for a in acts):
            for a in acts:
                if 'dash_dir' not in a:
                    a['dash_dir'] = a['move']
            keys.add('dash_dir')
        ac = {key: torch.cat([a[key] for a in acts], 0) for key in keys}
        a_c = api.to_env_actions(ac, ct, N, env.dev)
        a_o = api.to_env_actions(po.act(oo), ot, N, env.dev)
        a0, a1 = (a_o, a_c) if swap else (a_c, a_o)
        info = env.step(api.merge(a0, a1, env), auto_reset=False)
        newly = info['newly_done'] & ~fin
        res = torch.where(newly, info['winner'], res)
        fin |= newly
        steps = locals().get('steps', 0) + 1
        if steps % 50 == 0 and fin.float().mean() >= 0.985:
            # 残りわずか: 時間切れと同じく、ゲージの多い方の勝ちとして打ち切る（評価を速くするため）
            g = env.gauge
            w = torch.where(g[:, 0] > g[:, 1], 0, torch.where(g[:, 1] > g[:, 0], 1, -1))
            res = torch.where(fin, res, w)
            break
    out = []
    for k in range(K):
        r = res[k * n:(k + 1) * n]
        out.append((int((r == ct).sum()), int((r == ot).sum()), int((r == -1).sum())))
    return out


def multi_match(cands, opp, n=256, seed=0, dev='cuda'):
    """複数の候補を同じ相手と左右入れ替えて n 試合ずつ（1 つの環境にまとめて速く）。記録も残す"""
    r1 = _multi_play(cands, opp, n, dev, seed, False)
    r2 = _multi_play(cands, opp, n, dev, seed + 1, True)
    recs = []
    for c, x, y in zip(cands, r1, r2):
        rec = {'a': c, 'b': opp, 'w': x[0] + y[0], 'l': x[1] + y[1], 'd': x[2] + y[2], 'n': 2 * n, 'seed': seed,
               'time': time.strftime('%m-%d %H:%M:%S'), 'side': [x[0], x[1], y[0], y[1]], 'multi': True}
        recs.append(rec)
    with open(MATCHES, 'a', encoding='utf-8') as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    return recs


def load_matches():
    if not os.path.exists(MATCHES):
        return []
    return [json.loads(x) for x in open(MATCHES, encoding='utf-8') if x.strip()]


def elo(matches, anchor='baseline'):
    """Bradley-Terry（引き分けは半分ずつ）。基準ボット = 1000"""
    names = sorted({m['a'] for m in matches} | {m['b'] for m in matches})
    idx = {k: i for i, k in enumerate(names)}
    N = len(names)
    W = np.zeros((N, N))
    for m in matches:
        i, j = idx[m['a']], idx[m['b']]
        W[i, j] += m['w'] + 0.5 * m['d']
        W[j, i] += m['l'] + 0.5 * m['d']
    W += 0.1 * (W + W.T > 0)   # 0 勝・全勝で発散しないように
    Nij = W + W.T
    p = np.ones(N)
    for _ in range(2000):
        den = (Nij / (p[:, None] + p[None, :])).sum(1)
        p = W.sum(1) / np.maximum(den, 1e-12)
        p = np.maximum(p, 1e-9)
        p /= np.exp(np.log(p).mean())
    r = 400 * np.log10(p)
    if anchor in idx:
        r -= r[idx[anchor]]
    return {k: 1000 + r[idx[k]] for k in names}


def describe(name):
    path = os.path.join(CANDS, name + '.py')
    js = os.path.join(CANDS, name + '.json')
    if os.path.exists(js):
        c = json.load(open(js, encoding='utf-8'))
        return {'parent': c['base'], 'note': c.get('note', 'params ' + json.dumps(c.get('params', {}), ensure_ascii=False))}
    if not os.path.exists(path):
        return {}
    src = open(path, encoding='utf-8').read()
    note = src.split('"""')[1].strip().splitlines()[0] if src.startswith('"""') else ''
    import re
    m = re.search(r"^PARENT\s*=\s*['\"](\w+)['\"]", src, re.M)
    return {'parent': m.group(1) if m else '', 'note': note}


def run_pairs(pairs, n, jobs, seed0=0):
    """(a,b) の対戦を別プロセスで並列に回す"""
    import subprocess
    procs, out = [], []
    pend = list(pairs)
    k = 0
    while pend or procs:
        while pend and len(procs) < jobs:
            a, b = pend.pop(0)
            k += 1
            cmd = [sys.executable, '-u', os.path.join(HERE, 'evo.py'), 'match', a, b, '--n', str(n), '--seed', str(seed0 + 7919 * k)]
            procs.append(((a, b), subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
        time.sleep(1.0)
        for item in list(procs):
            (a, b), p = item
            if p.poll() is not None:
                txt = p.stdout.read()
                print(txt.strip().splitlines()[-1] if txt.strip() else f'{a} {b} 出力なし', flush=True)
                if p.returncode != 0:
                    print(txt[-2000:], flush=True)
                procs.remove(item)


def load_archive():
    if os.path.exists(ARCHIVE):
        return json.load(open(ARCHIVE, encoding='utf-8'))
    return {}


def save_archive(a):
    json.dump(a, open(ARCHIVE, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def vs_baseline(matches):
    out = {}
    for m in matches:
        if m['b'] == 'baseline':
            k, w, l, d = m['a'], m['w'], m['l'], m['d']
        elif m['a'] == 'baseline':
            k, w, l, d = m['b'], m['l'], m['w'], m['d']
        else:
            continue
        o = out.setdefault(k, [0, 0, 0])
        o[0] += w
        o[1] += l
        o[2] += d
    return out


def table(top=40):
    ms = load_matches()
    if not ms:
        print('記録なし')
        return {}
    E = elo(ms)
    vb = vs_baseline(ms)
    ar = load_archive()
    rows = sorted(E.items(), key=lambda x: -x[1])
    print(f"{'候補':<14}{'Elo':>7}  {'基準に勝率':>10}  {'試合':>6}  親 / 説明")
    for k, e in rows[:top]:
        w, l, d = vb.get(k, [0, 0, 0])
        tot = w + l + d
        wr = f"{(w + 0.5 * d) / tot:.1%}" if tot else '-'
        info = ar.get(k) or describe(k)
        print(f"{k:<14}{e:7.0f}  {wr:>10}  {tot:6d}  {info.get('parent', '')} / {info.get('note', '')[:70]}")
    return E


def top_names(k=3, exclude=()):
    ms = load_matches()
    if not ms:
        return []
    E = elo(ms)
    return [x for x, _ in sorted(E.items(), key=lambda x: -x[1]) if x != 'baseline' and x not in exclude][:k]


def timing(name, n=64, dev='cuda'):
    pa, pb = make(name, n, dev), api.BaselineBot(n, dev)
    r = api.play(pa, pb, n, dev, seed=123, timing=True, max_steps=300)
    return r['ms_a']


def main():
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.29)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('names', nargs='*')
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--top', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--gym', default='')
    ap.add_argument('--cross', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'table':
        table()
    elif a.cmd == 'time':
        for k in a.names:
            print(k, f'{timing(k):.1f} ms')
    elif a.cmd == 'eval':
        opp = ['baseline'] + top_names(a.top, exclude=a.names)
        for k in a.names:
            for o in opp:
                t0 = time.time()
                r = match(k, o, a.n, seed=a.seed + 1000 * len(load_matches()))
                print(f"{k} 対 {o}: {r['w']}勝 {r['l']}敗 {r['d']}分  ({time.time() - t0:.0f}s)", flush=True)
        table()
    elif a.cmd == 'match':
        r = match(a.names[0], a.names[1], a.n, seed=a.seed)
        print(f"{r['a']} 対 {r['b']}: {r['w']}勝 {r['l']}敗 {r['d']}分  左右 {r['side']}")
    elif a.cmd == 'multi':
        # multi <相手> <候補...>
        for r in multi_match(a.names[1:], a.names[0], a.n, seed=a.seed):
            print(f"{r['a']} 対 {r['b']}: {r['w']}勝 {r['l']}敗 {r['d']}分  左右 {r['side']}", flush=True)
    elif a.cmd == 'gen':
        # 新しい候補を: 基準ボット＋上位 top＋--gym の相手 と並列で対戦。--cross なら新候補どうしも
        new = a.names
        opp = ['baseline'] + top_names(a.top, exclude=new) + [g for g in a.gym.split(',') if g]
        opp = list(dict.fromkeys(opp))
        # 相手ごとに 1 プロセス（新候補をまとめて 1 つの環境で）
        groups = [[o] + [x for x in new if x != o] for o in opp]
        if a.cross:
            groups += [[new[i]] + new[i + 1:] for i in range(len(new) - 1)]
        print('相手', [g[0] for g in groups], flush=True)
        import subprocess
        procs, pend, k = [], list(groups), 0
        seed0 = a.seed + 100003 * len(load_matches())
        while pend or procs:
            while pend and len(procs) < a.jobs:
                g = pend.pop(0)
                k += 1
                cmd = [sys.executable, '-u', os.path.join(HERE, 'evo.py'), 'multi'] + g + ['--n', str(a.n), '--seed', str(seed0 + 7919 * k)]
                procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
            time.sleep(2)
            for p in list(procs):
                if p.poll() is not None:
                    print(p.stdout.read().strip(), flush=True)
                    procs.remove(p)
        table()
    elif a.cmd == 'rr':
        ks = a.names
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                r = match(ks[i], ks[j], a.n, seed=a.seed + 1000 * len(load_matches()))
                print(f"{ks[i]} 対 {ks[j]}: {r['w']}勝 {r['l']}敗 {r['d']}分", flush=True)
        table()


if __name__ == '__main__':
    main()
