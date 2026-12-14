"""2 つの提出物を左右入れ替えで n 試合ずつ戦わせ、結果を 1 行の JSON で出す（1 組ごとに別プロセス）。
使い方: python match_one.py <A のフォルダか builtin:baseline> <B> <n> <seed>
"""
import importlib.util
import json
import os
import sys
import time

CORE = os.environ.get('ARENA_CORE', os.path.expanduser('~/arena/core'))
sys.path.insert(0, CORE)
import torch  # noqa: E402
import api  # noqa: E402

_nav = None


def load(spec, n, tag):
    global _nav
    if spec == 'builtin:baseline':
        _nav = _nav or api.Nav()
        return api.BaselineBot(n, nav=_nav)
    if spec == 'builtin:random':
        return api.RandomBot(n)
    path = os.path.join(spec, 'policy.py')
    before = set(sys.modules)
    sys.path.insert(0, spec)
    m = importlib.util.spec_from_file_location(f'sub_{tag}', path)
    mod = importlib.util.module_from_spec(m)
    m.loader.exec_module(mod)
    pol = mod.Policy(n, 'cuda')
    sys.path.remove(spec)
    # 同じ名前の補助モジュール（model.py など）が相手と混ざらないよう、読み込んだものを外す
    for k in set(sys.modules) - before:
        f = getattr(sys.modules[k], '__file__', '') or ''
        if f.startswith(spec):
            sys.modules[f'sub_{tag}_{k}'] = sys.modules.pop(k)
    return pol


def main():
    a, b, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    t0 = time.time()
    out = {'a': a, 'b': b, 'n': n, 'seed': seed}
    try:
        pa = load(a, n, 'a')
        pb = load(b, n, 'b')
        r1 = api.play(pa, pb, n, seed=seed, timing=True)
        r2 = api.play(pa, pb, n, seed=seed + 1, swap=True, timing=True)
        out.update(a_win=r1['a_win'] + r2['a_win'], b_win=r1['b_win'] + r2['b_win'], draw=r1['draw'] + r2['draw'],
                   ms_a=(r1['ms_a'] + r2['ms_a']) / 2, ms_b=(r1['ms_b'] + r2['ms_b']) / 2, ok=True)
    except Exception as e:  # 壊れた提出物はその組だけ記録して進む
        import traceback
        out.update(ok=False, error=repr(e), tb=traceback.format_exc()[-1500:])
    out['sec'] = round(time.time() - t0, 1)
    print('RESULT ' + json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
