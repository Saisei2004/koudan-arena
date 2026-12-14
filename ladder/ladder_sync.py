"""手元で常駐: 提出物を研究室（gpu-c）へ送り、対戦結果を取ってきて強さの推移を描く。
提出の置き場: ./submissions/<手法>/<YYYYMMDD-HHMM>/（最後に READY を置く）
結果: ./ladder/out/（各担当は見てはいけない）
"""
import json
import math
import os
import subprocess
import sys
import tarfile
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARENA = os.path.dirname(HERE)
SUB = os.path.join(ARENA, 'submissions')
OUT = os.path.join(HERE, 'out')
HOST = 'user@gpu-b'   # 12/14 02:25 が混んだため gpu-b へ移動
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=30', '-J', 'jumphost', '-i', os.path.expanduser('~/.ssh/id_ed25519')]
SCP = ['scp', '-q', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=30', '-J', 'jumphost', '-i', os.path.expanduser('~/.ssh/id_ed25519')]
METHODS = ['master', 'ppo', 'league', 'pbt', 'imitation', 'search', 'codeevo', 'qlearn']
JA = {'master': '手書きの達人', 'ppo': 'PPO 自己対戦', 'league': 'リーグ戦', 'pbt': '集団学習', 'imitation': '真似→強化',
      'search': '手書き＋先読み', 'codeevo': 'コード書き換え AI', 'qlearn': 'Q 学習', 'baseline': '基準ボット'}
os.makedirs(OUT, exist_ok=True)
PUSHED = os.path.join(OUT, 'pushed.txt')


def run(cmd, timeout=600):
    return subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)


def push_new():
    done = set(open(PUSHED).read().split()) if os.path.exists(PUSHED) else set()
    if not os.path.isdir(SUB):
        return 0
    k = 0
    for m in sorted(os.listdir(SUB)):
        for s in sorted(os.listdir(os.path.join(SUB, m))):
            p = os.path.join(SUB, m, s)
            key = f'{m}/{s}'
            if key in done or not os.path.exists(os.path.join(p, 'READY')):
                continue
            tmp = os.path.join(tempfile.gettempdir(), f'sub_{m}_{s}.tgz')
            with tarfile.open(tmp, 'w:gz') as t:
                for f in os.listdir(p):
                    if f != 'READY' and f != '__pycache__':
                        t.add(os.path.join(p, f), arcname=f)
            r = run(SCP + [tmp, f'{HOST}:/tmp/sub_{m}_{s}.tgz'])
            if r.returncode:
                print('送れない', key, r.stderr[-200:], flush=True)
                continue
            d = f'~/arena/submissions/{m}/{s}'
            r = run(SSH + [HOST, f'mkdir -p {d}.part && tar xzf /tmp/sub_{m}_{s}.tgz -C {d}.part && rm -rf {d} && mv {d}.part {d} && touch {d}/READY && rm /tmp/sub_{m}_{s}.tgz'])
            if r.returncode:
                print('展開できない', key, r.stderr[-200:], flush=True)
                continue
            with open(PUSHED, 'a') as f:
                f.write(key + '\n')
            print('送った', key, flush=True)
            k += 1
    return k


def pull():
    r = run(SSH + [HOST, 'cat ~/arena/ladder/matches.jsonl 2>/dev/null; echo ===; cat ~/arena/ladder/status.txt 2>/dev/null'])
    if r.returncode:
        return None
    body, _, status = r.stdout.partition('===\n')
    with open(os.path.join(OUT, 'matches.jsonl'), 'w', encoding='utf-8') as f:
        f.write(body)
    return status.strip()


def ident(p):
    if p.startswith('builtin:'):
        return p.split(':')[1], ''
    parts = p.rstrip('/').split('/')
    return parts[-2], parts[-1]


def fit_elo(rows):
    """Bradley-Terry を勾配法で。基準ボット = 1000 に固定。引き分けは半勝"""
    players = sorted({r['a'] for r in rows} | {r['b'] for r in rows})
    ix = {p: i for i, p in enumerate(players)}
    A = np.array([ix[r['a']] for r in rows])
    B = np.array([ix[r['b']] for r in rows])
    W = np.array([r['a_win'] + 0.5 * r['draw'] for r in rows], float)
    G = np.array([r['a_win'] + r['b_win'] + r['draw'] for r in rows], float)
    th = np.zeros(len(players))
    base = ix.get('builtin:baseline')
    for _ in range(4000):
        pr = 1 / (1 + np.exp(-(th[A] - th[B])))
        g = np.zeros_like(th)
        np.add.at(g, A, W - G * pr)
        np.add.at(g, B, -(W - G * pr))
        g -= 0.01 * th            # 弱い事前分布（つながりが少ない所の暴走止め）
        th += 0.5 * g / max(G.max(), 1)
        if base is not None:
            th -= th[base]
    return {p: 1000 + 400 / math.log(10) * th[ix[p]] for p in players}


def plot(rows, status):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in ('C:/Windows/Fonts/meiryo.ttc', 'C:/Windows/Fonts/YuGothM.ttc'):
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
            plt.rcParams['font.family'] = font_manager.FontProperties(fname=fp).get_name()
            break
    ok = [r for r in rows if r.get('ok')]
    if not ok:
        return
    elo = fit_elo(ok)
    # 表: 各提出の点数
    table = []
    for p, e in elo.items():
        m, s = ident(p)
        games = sum(r['a_win'] + r['b_win'] + r['draw'] for r in ok if p in (r['a'], r['b']))
        vb = [r for r in ok if {r['a'], r['b']} == {p, 'builtin:baseline'}]
        wb = None
        if vb and m != 'baseline':
            r = vb[0]
            w = r['a_win'] if r['a'] == p else r['b_win']
            wb = (w + 0.5 * r['draw']) / (r['a_win'] + r['b_win'] + r['draw'])
        ms = [r['ms_a'] if r['a'] == p else r['ms_b'] for r in ok if p in (r['a'], r['b'])]
        table.append(dict(method=m, snap=s, elo=round(e), games=games, vs_baseline=wb, ms=round(float(np.mean(ms)), 1)))
    table.sort(key=lambda x: (x['method'], x['snap']))
    with open(os.path.join(OUT, 'elo.json'), 'w', encoding='utf-8') as f:
        json.dump(table, f, ensure_ascii=False, indent=1)
    # ページ用の CSV（手法ごと・提出時刻順）
    import csv
    with open(os.path.join(OUT, 'history.csv'), 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'name', 'time', 'elo', 'vs_baseline', 'games'])
        for t in table:
            if t['method'] not in METHODS:
                continue
            tm = time.strftime('%Y-%m-%dT%H:%M:00+09:00', time.strptime(t['snap'], '%Y%m%d-%H%M'))
            vb = '' if t['vs_baseline'] is None else round(100 * t['vs_baseline'], 1)
            w.writerow([t['method'], JA[t['method']], tm, t['elo'], vb, t['games']])

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    cols = plt.get_cmap('tab10')
    for i, m in enumerate(METHODS):
        pts = [(time.mktime(time.strptime(t['snap'], '%Y%m%d-%H%M')), t['elo']) for t in table if t['method'] == m]
        if not pts:
            continue
        x = [(a - pts[0][0]) / 3600 if False else a for a, _ in pts]
        import datetime
        xd = [datetime.datetime.fromtimestamp(a) for a in x]
        ax[0].plot(xd, [b for _, b in pts], '-o', color=cols(i), label=JA[m], ms=4)
        wb = [(datetime.datetime.fromtimestamp(time.mktime(time.strptime(t['snap'], '%Y%m%d-%H%M'))), t['vs_baseline'])
              for t in table if t['method'] == m and t['vs_baseline'] is not None]
        if wb:
            ax[1].plot([a for a, _ in wb], [100 * b for _, b in wb], '-o', color=cols(i), label=JA[m], ms=4)
    ax[0].axhline(1000, color='gray', ls='--', lw=1)
    ax[0].set_title('強さ（Elo、基準ボット = 1000）の推移')
    ax[0].legend(fontsize=9)
    ax[1].axhline(50, color='gray', ls='--', lw=1)
    ax[1].set_ylim(0, 100)
    ax[1].set_title('基準ボットへの勝率（%）')
    for a in ax:
        a.grid(alpha=0.3)
        a.tick_params(axis='x', rotation=30)
    fig.suptitle(f'光弾アリーナ 定点観測（各担当には非公開）  {time.strftime("%m/%d %H:%M")}  {status}')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'progress.png'), dpi=110)
    plt.close(fig)

    # 各手法の最新の提出が、これまでの全提出の何割に勝てる見込みか（Elo から）
    latest = {}
    for t in table:
        if t['method'] in METHODS:
            latest[t['method']] = t
    allp = [t for t in table if t['method'] in METHODS]
    lines = ['手法\t最新\tElo\t基準ボット勝率\t全提出のうち勝てる見込みの割合\t考える時間ms']
    for m, t in sorted(latest.items(), key=lambda x: -x[1]['elo']):
        beat = np.mean([1 / (1 + 10 ** ((o['elo'] - t['elo']) / 400)) > 0.5 for o in allp if o is not t])
        vb = '-' if t['vs_baseline'] is None else f"{100 * t['vs_baseline']:.0f}%"
        lines.append(f"{JA[m]}\t{t['snap']}\t{t['elo']}\t{vb}\t{100 * beat:.0f}%\t{t['ms']}")
    with open(os.path.join(OUT, 'summary.tsv'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    while True:
        try:
            push_new()
            st = pull()
            if st is not None:
                rows = [json.loads(l) for l in open(os.path.join(OUT, 'matches.jsonl'), encoding='utf-8') if l.strip()]
                plot(rows, st)
                import importlib, gen_page
                importlib.reload(gen_page).build()
                bad = [r for r in rows if not r.get('ok')]
                print(time.strftime('%H:%M'), st, f'対戦 {len(rows)}（失敗 {len(bad)}）', flush=True)
                # 1 時間に 1 回（毎時 0〜4 分台の回）、練習相手を配り直す
                hr = time.strftime('%Y%m%d%H')
                if int(time.strftime('%M')) < 5 or not os.path.exists(os.path.join(OUT, 'distribute_state.json')):
                    if getattr(main, 'last_dist', None) != hr:
                        main.last_dist = hr
                        import distribute
                        importlib.reload(distribute).update()
        except Exception as e:
            print('ERROR', repr(e), flush=True)
        if '--once' in sys.argv:
            break
        time.sleep(300)


if __name__ == '__main__':
    main()
