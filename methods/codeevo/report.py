"""世代ごとの成績（generations.md）を matches.jsonl から作る。 python report.py"""
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evo  # noqa: E402

GEN_NAMES = {0: '第 0 世代（手書きの最初の親）', 1: '第 1 世代（g001 からコードを書き換え／数の山登り）',
             2: '第 2 世代（数を焼き込んだ g020 からコードを書き換え）', 3: '第 3 世代', 4: '第 4 世代', 5: '第 5 世代',
             6: '第 6 世代', 7: '第 7 世代', 8: '第 8 世代', 9: '第 9 世代'}


def gen_of(name):
    m = re.match(r'g(\d{3})', name)
    if not m:
        return None
    g = int(m.group(1)) // 10
    return 1 if ('_p' in name and g == 0) else g


def main():
    ms = evo.load_matches()
    E = evo.elo(ms)
    vb = evo.vs_baseline(ms)
    cnt = {}
    for m in ms:
        for k in (m['a'], m['b']):
            cnt[k] = cnt.get(k, 0) + m['n']
    out = ['# codeevo 世代ごとの成績', '',
           f"{time.strftime('%Y-%m-%d %H:%M')} 時点。Elo は全対戦（{len(ms)} 組、{sum(m['n'] for m in ms)} 試合）から"
           'Bradley-Terry で計算、基準ボット = 1000。`_pK` は数だけを揺らした子（pevo.py）、`x_` は練習相手。', '']
    groups = {}
    for k in E:
        groups.setdefault(gen_of(k), []).append(k)
    for g in sorted([x for x in groups if x is not None]) + ([None] if None in groups else []):
        title = GEN_NAMES.get(g, f'第 {g} 世代') if g is not None else '基準・練習相手'
        out += [f'## {title}', '', '| 候補 | Elo | 基準ボットに勝率 | 試合数 | 親 | 何を変えたか |', '|---|---|---|---|---|---|']
        for k in sorted(groups[g], key=lambda x: -E[x]):
            w, l, d = vb.get(k, [0, 0, 0])
            t = w + l + d
            wr = f'{(w + 0.5 * d) / t:.1%}' if t else '-'
            info = evo.describe(k)
            note = info.get('note', '').replace('|', '／')
            out.append(f"| {k} | {E[k]:.0f} | {wr} | {cnt.get(k, 0)} | {info.get('parent', '')} | {note[:90]} |")
        out.append('')
    best = [k for k, _ in sorted(E.items(), key=lambda x: -x[1]) if k != 'baseline'][:5]
    out += ['## 現在の上位 5', ''] + [f'{i + 1}. {k}（Elo {E[k]:.0f}）' for i, k in enumerate(best)] + ['']
    open(os.path.join(HERE, 'generations.md'), 'w', encoding='utf-8').write('\n'.join(out))
    print('\n'.join(out[-8:]))


if __name__ == '__main__':
    main()
