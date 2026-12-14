"""README 用のグラフを docs/images/ に描く。  python tools/make_charts.py

使うデータ: results/elo.json（毎時の途中提出の強さ）と results/final_results.json（本番の総当たり）
"""
import json
import os
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'docs', 'images')
os.makedirs(OUT, exist_ok=True)

# 日本語フォント（見つかったものを使う）
for f in ['Yu Gothic', 'Meiryo', 'Hiragino Sans', 'Noto Sans CJK JP', 'IPAexGothic']:
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams['font.family'] = f
        break

# 見た目: 暗い背景（試合動画と同じ雰囲気）・細い線・控えめな格子
BG, INK, SUB, GRID = '#16181d', '#e8eaed', '#9aa0a6', '#2a2d34'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG,
                     'text.color': INK, 'axes.labelcolor': SUB, 'xtick.color': SUB, 'ytick.color': SUB,
                     'axes.edgecolor': GRID, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'axes.spines.top': False, 'axes.axisbelow': True, 'axes.spines.right': False, 'font.size': 12})

# 手法ごとの色は試合動画と同じ（色だけに頼らず、必ず名前も添える）
COLOR = {'pbt': '#9b59b6', 'ppo': '#2e86de', 'imitation': '#e6c229', 'master': '#e84393', 'qlearn': '#f0812a',
         'league': '#16a085', 'codeevo': '#d63031', 'search': '#7ed321'}
JA = {'pbt': '集団学習', 'ppo': 'PPO 自己対戦', 'imitation': '真似→強化', 'master': '手書きの達人', 'qlearn': 'Q 学習',
      'league': 'リーグ戦', 'codeevo': 'コード書き換え AI', 'search': '手書き＋先読み'}
ORDER = list(COLOR)          # 本番の順位順
LIMITER = datetime(2026, 12, 14, 1, 50)   # リミッター解除
START = datetime(2026, 12, 13, 13, 0)      # これより前は試運転なので描かない
END = datetime(2026, 12, 14, 10, 0)        # 締め切り

elo = [x for x in json.load(open(os.path.join(ROOT, 'results', 'elo.json'), encoding='utf-8')) if x['method'] in COLOR]
for x in elo:
    x['t'] = datetime.strptime(x['snap'], '%Y%m%d-%H%M')


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    print(name)


# 1. 強さの推移（Elo）
def timeline():
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ends = []
    for m in ORDER:
        r = sorted([x for x in elo if x['method'] == m and START <= x['t'] <= END], key=lambda x: x['t'])
        ax.plot([x['t'] for x in r], [x['elo'] for x in r], color=COLOR[m], lw=2, marker='o', ms=3.5)
        ends.append([r[-1]['elo'], m, r[-1]['t']])
    # 右端の名前が重ならないよう少しずらす
    ends.sort()
    gap = 95
    for _ in range(200):   # 近すぎる名前どうしを上下に押し広げる
        for i in range(1, len(ends)):
            d = ends[i][0] - ends[i - 1][0]
            if d < gap:
                ends[i][0] += (gap - d) / 2
                ends[i - 1][0] -= (gap - d) / 2
    last = END
    for y, m, t in ends:
        ax.annotate(JA[m], (last, y), xytext=(16, 0), textcoords='offset points', va='center', color=INK, fontsize=11)
        ax.annotate('■', (last, y), xytext=(2, 0), textcoords='offset points', va='center', color=COLOR[m], fontsize=11)
    ax.axvline(LIMITER, color='#e5383b', ls='--', lw=1.6)
    ax.text(LIMITER, ax.get_ylim()[1], ' リミッター解除', color='#ff6b6b', va='top', fontsize=12, fontweight='bold')
    ax.axhline(1000, color=SUB, lw=0.8, ls=':')
    ax.text(START, 1010, '基準ボット = 1000', color=SUB, fontsize=10, va='bottom')
    ax.set_ylabel('強さ（Elo）')
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%H:%M'))
    ax.set_title('1 時間ごとの途中提出の強さ（12/13 13:00 → 12/14 10:00 締め切り）', loc='left', fontsize=15, pad=12)
    ax.set_xlim(START, END)
    save(fig, 'elo_timeline.png')


# 本番の総当たりの集計
rows = json.load(open(os.path.join(ROOT, 'results', 'final_results.json'), encoding='utf-8'))
key = lambda s: 'baseline' if s.startswith('builtin') else s.rstrip('/').split('/')[-1]
W, MS = {}, {}
for r in rows:
    a, b = key(r['a']), key(r['b'])
    for x, y, w, d in [(a, b, r['a_win'], r['draw']), (b, a, r['b_win'], r['draw'])]:
        s = W.setdefault((x, y), [0, 0])
        s[0] += w + d / 2
        s[1] += r['a_win'] + r['b_win'] + r['draw']
    MS.setdefault(a, []).append(r['ms_a'])
    MS.setdefault(b, []).append(r['ms_b'])
wr = lambda x, y: W[(x, y)][0] / W[(x, y)][1]


# 2. 勝率表（ヒートマップ）
def heatmap():
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('d', ['#c0392b', '#3a3d45', '#1f9e74'])   # 負け・五分・勝ち
    n = len(ORDER)
    M = [[wr(a, b) if a != b else 0.5 for b in ORDER] for a in ORDER]
    fig, ax = plt.subplots(figsize=(10, 8.4))
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    for i, a in enumerate(ORDER):
        for j, b in enumerate(ORDER):
            t = '—' if a == b else f'{M[i][j] * 100:.0f}'
            ax.text(j, i, t, ha='center', va='center', color=INK, fontsize=13, fontweight='bold' if M[i][j] > 0.5 and a != b else None)
    ax.set_xticks(range(n), [JA[m] for m in ORDER], rotation=35, ha='right')
    ax.set_yticks(range(n), [f'{i + 1}. {JA[m]}' for i, m in enumerate(ORDER)])
    for t, m in zip(ax.get_yticklabels(), ORDER):
        t.set_color(INK)
    ax.set_title('本番の総当たり：行の手法が列の手法に勝った割合（%）\n各組 256 試合・左右入れ替え込み', loc='left', fontsize=14, pad=12)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, 'final_heatmap.png')


# 3. 最終順位（平均勝率）
def ranking():
    avg = {m: sum(wr(m, o) for o in ORDER if o != m) / (len(ORDER) - 1) for m in ORDER}
    wins = {m: sum(1 for o in ORDER if o != m and wr(m, o) > 0.5) for m in ORDER}
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ys = list(range(len(ORDER)))[::-1]
    ax.barh(ys, [avg[m] for m in ORDER], color=[COLOR[m] for m in ORDER], height=0.62)
    for y, m in zip(ys, ORDER):
        ax.text(avg[m] + 0.01, y, f'{avg[m] * 100:.0f}%　（{wins[m]} 勝ち越し）', va='center', color=INK, fontsize=11)
    ax.set_yticks(ys, [f'{i + 1}. {JA[m]}' for i, m in enumerate(ORDER)])
    ax.axvline(0.5, color=SUB, lw=0.8, ls=':')
    ax.set_xlim(0, 1.05)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis='y', visible=False)
    ax.set_title('最終順位：ほかの 7 手法への平均勝率', loc='left', fontsize=15, pad=12)
    save(fig, 'final_ranking.png')


# 4. リミッター解除の前と後
def growth():
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ys = list(range(len(ORDER)))[::-1]
    for y, m in zip(ys, ORDER):
        r = sorted([x for x in elo if x['method'] == m and x['t'] <= END], key=lambda x: x['t'])
        pre = [x for x in r if x['t'] <= LIMITER][-1]['elo']
        post = r[-1]['elo']
        ax.plot([pre, post], [y, y], color=COLOR[m], lw=2.5)
        ax.plot([pre], [y], 'o', color=BG, mec=COLOR[m], mew=2, ms=9)
        ax.plot([post], [y], 'o', color=COLOR[m], ms=10)
        d = post - pre
        ax.text(max(pre, post) + 30, y, f'{"+" if d >= 0 else "−"}{abs(d)}', va='center', color=INK, fontsize=11)
    ax.set_yticks(ys, [JA[m] for m in ORDER])
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('強さ（Elo）　○ 解除の直前（01:50）　● 最後の提出')
    ax.set_title('リミッター解除で、だれがどれだけ伸びたか', loc='left', fontsize=15, pad=12)
    save(fig, 'limiter_growth.png')


# 5. 考える時間
def think():
    ms = {m: sum(MS[m]) / len(MS[m]) for m in ORDER}
    order = sorted(ORDER, key=lambda m: ms[m])
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ys = list(range(len(order)))[::-1]
    ax.barh(ys, [ms[m] for m in order], color=[COLOR[m] for m in order], height=0.62)
    for y, m in zip(ys, order):
        ax.text(ms[m] + 0.6, y, f'{ms[m]:.1f} ms', va='center', color=INK, fontsize=11)
    ax.axvline(50, color='#e5383b', ls='--', lw=1.4)
    ax.text(49.5, ys[0] + 0.45, '上限 50 ms', color='#ff6b6b', ha='right', fontsize=11)
    ax.set_yticks(ys, [JA[m] for m in order])
    ax.set_xlim(0, 55)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('64 試合ぶんの判断を 1 回するのにかかった時間（本番中・GPU を 6 組で共有）')
    ax.set_title('考える時間：速いほど軽い', loc='left', fontsize=15, pad=12)
    save(fig, 'think_time.png')


timeline()
heatmap()
ranking()
growth()
think()
