"""本番の総当たりの集計: 研究室 2 台の results.jsonl を集めて、勝率表・勝ち点・Elo を出す"""
import json, math, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out', 'final')
os.makedirs(OUT, exist_ok=True)
SSH = ['ssh', '-o', 'BatchMode=yes', '-J', 'jumphost', '-i', os.path.expanduser('~/.ssh/id_ed25519')]
NAME = {'pbt': '集団学習', 'qlearn': 'Q 学習', 'imitation': '真似→強化', 'ppo': 'PPO 自己対戦', 'league': 'リーグ戦',
        'master': '手書きの達人', 'codeevo': 'コード書き換え AI', 'search': '手書き＋先読み', 'baseline': '基準ボット'}

rows = []
for ip in ['gpu-a', 'gpu-b']:
    r = subprocess.run(SSH + [f'user@{ip}', 'cat ~/arena/final/results.jsonl'], capture_output=True, text=True, encoding='utf-8')
    rows += [json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith('RESULT ')]
json.dump(rows, open(os.path.join(OUT, 'results.json'), 'w', encoding='utf-8'), ensure_ascii=False)

key = lambda s: 'baseline' if s.startswith('builtin') else s.rstrip('/').split('/')[-1]
W = {}  # (a,b) -> [a勝, b勝, 分]
ms = {}
bad = []
for r in rows:
    a, b = key(r['a']), key(r['b'])
    if not r.get('ok'):
        bad.append((a, b, r.get('error')))
        continue
    for x, y, aw, bw in [(a, b, r['a_win'], r['b_win']), (b, a, r['b_win'], r['a_win'])]:
        w = W.setdefault((x, y), [0, 0, 0])
        w[0] += aw; w[1] += bw; w[2] += r['draw'] if x == a else 0
    w = W[(b, a)]; w[2] += r['draw']
    ms.setdefault(a, []).append(r['ms_a']); ms.setdefault(b, []).append(r['ms_b'])
methods = [m for m in NAME if m != 'baseline' and any(k[0] == m for k in W)]

# Bradley-Terry（引き分けは半分ずつ）
E = {m: 0.0 for m in methods + ['baseline']}
for _ in range(3000):
    g = {m: 0.0 for m in E}
    for (x, y), (aw, bw, d) in W.items():
        n = aw + bw + d
        if n == 0: continue
        p = 1 / (1 + 10 ** ((E[y] - E[x]) / 400))
        g[x] += (aw + d / 2) - n * p
    for m in E: E[m] += 2.0 * g[m] / max(1, sum(sum(v) for k, v in W.items() if k[0] == m)) * 40
    off = E['baseline'] - 1000
    for m in E: E[m] -= off

def wr(x, y):
    aw, bw, d = W.get((x, y), [0, 0, 0]); n = aw + bw + d
    return (aw + d / 2) / n if n else None

stand = []
for m in methods:
    pts = sum(1 for o in methods if o != m and wr(m, o) is not None and wr(m, o) > 0.5)
    avg = sum(wr(m, o) for o in methods if o != m) / (len(methods) - 1)
    stand.append((m, pts, avg, E[m], wr(m, 'baseline'), sum(ms[m]) / len(ms[m])))
stand.sort(key=lambda s: (-s[1], -s[2]))
games = sum(sum(v) for k, v in W.items() if k[0] != 'baseline') // 1
lines = ['順位\t手法\t勝ち越し数\t平均勝率\tElo\t基準ボット勝率\t考える時間ms(並列中)']
for i, (m, pts, avg, e, wb, t) in enumerate(stand, 1):
    lines.append(f'{i}\t{NAME[m]}\t{pts}\t{avg:.3f}\t{e:.0f}\t{wb:.3f}\t{t:.1f}')
lines.append('')
lines.append('勝率表（行が列に勝った割合）')
lines.append('\t' + '\t'.join(NAME[m] for m, *_ in stand))
for m, *_ in stand:
    lines.append(NAME[m] + '\t' + '\t'.join('-' if o == m else f'{wr(m, o):.2f}' for o, *_ in stand))
lines.append(f'\n結果の行数 {len(rows)}・失敗 {len(bad)}')
for b in bad: lines.append(f'失敗: {b}')
txt = '\n'.join(lines)
open(os.path.join(OUT, 'standings.tsv'), 'w', encoding='utf-8').write(txt)
print(txt)
