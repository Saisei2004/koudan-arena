"""いま強い途中提出どうしの試合を動画にする。
使い方: python ladder/make_video.py 出力.mp4 手法A:手法B 手法C:手法D ...（methods/ の最終版を使う）"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARENA = os.path.join(ROOT, 'arena')
os.environ['ARENA_CORE'] = ARENA
sys.path.insert(0, ARENA)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import api  # noqa: E402
import game as G  # noqa: E402
import render2 as R  # noqa: E402
import match_one as M  # noqa: E402
import ladder_sync as LS  # noqa: E402

JA = LS.JA
COLOR = {'ppo': '#2e86de', 'qlearn': '#f0812a', 'pbt': '#9b59b6', 'league': '#16a085', 'imitation': '#e6c229', 'master': '#e84393', 'codeevo': '#d63031', 'search': '#7ed321'}
SHORT = {'ppo': 'PPO', 'qlearn': 'Q学習', 'pbt': '集団学習', 'league': 'リーグ戦', 'imitation': '真似→強化', 'master': '達人', 'codeevo': 'コード書換', 'search': '先読み'}


def latest(m):
    if not os.environ.get('VSUB'):    # 既定: methods/ にある最終版を使う
        return os.path.join(ROOT, 'methods', m), 'final'
    d = os.path.join(ROOT, 'submissions', m)    # 大会中の途中提出（このリポジトリには入っていない）
    s = sorted(x for x in os.listdir(d) if os.path.exists(os.path.join(d, x, 'READY')))
    return os.path.join(d, s[-1]), s[-1]


def play_one(ma, mb, seed, tag):
    pa, sa = latest(ma)
    pb, sb = latest(mb)
    n = 8
    A = M.load(pa, n, tag + 'a')
    B = M.load(pb, n, tag + 'b')
    # 何試合か回して、決着がつくまで長めの試合を選ぶ（記録は 0 番の試合）
    r = api.play(A, B, n, seed=seed, record=0)
    frames = r['frames']
    for f in frames:
        lab = lambda m, s: f'{JA[m]}（最終版）' if s == 'final' else f'{JA[m]}（{s[-4:-2]}:{s[-2:]}）'
        f['plans'] = [lab(ma, sa), lab(mb, sb)]
    return frames


def render(frames, pipe, idx, title, ma, mb):
    R.set_teams([COLOR[ma], COLOR[mb]], [SHORT[ma], SHORT[mb]])
    g = G.Game(0)
    p = R.Painter(g)
    p.crate_pos = [c['pos'] for c in g.crates]
    for f in R.title_card([(f'第 {idx} 試合', 54, (255, 255, 255)), (f'{frames[0]["plans"][0]}', 30, R.TEAM_U8[0]),
                           ('対', 24, (200, 200, 200)), (f'{frames[0]["plans"][1]}', 30, R.TEAM_U8[1]), (title, 22, (150, 160, 170))], R.FPS * 3):
        pipe.stdin.write(f.tobytes())
    nfr = int(len(frames) * G.DT * R.FPS)
    last = -1
    for k in range(nfr):
        tau = k / R.FPS
        i = min(int(tau / G.DT), len(frames) - 1)
        al = tau / G.DT - i
        if i != last:
            for q in range(last + 1, i + 1):
                p.events(frames[q])
            last = i
        nx = frames[min(i + 1, len(frames) - 1)]
        pipe.stdin.write(np.ascontiguousarray(p.hud(p.render(frames[i], nx, al), frames[i], f'第 {idx} 試合')).tobytes())
    fe = frames[-1]
    gg = fe['gauge']
    win = 0 if gg[0] > gg[1] else 1 if gg[1] > gg[0] else -1
    txt = {0: f'{fe["plans"][0]}の勝ち', 1: f'{fe["plans"][1]}の勝ち', -1: '引き分け'}[win]
    im = Image.fromarray(p.hud(p.render(fe, fe, 0), fe, f'第 {idx} 試合'))
    dr = ImageDraw.Draw(im, 'RGBA')
    dr.rectangle([0, R.H / 2 - 60, R.W, R.H / 2 + 60], fill=(0, 0, 0, 170))
    f = ImageFont.truetype(R.FONTB, 44)
    col = R.TEAM_U8[win] if win in (0, 1) else (230, 230, 230)
    dr.text(((R.W - dr.textlength(txt, font=f)) / 2, R.H / 2 - 30), txt, font=f, fill=col)
    for _ in range(R.FPS * 2):
        pipe.stdin.write(np.asarray(im).tobytes())


def main():
    out = sys.argv[1]
    pairs = [a.split(':') for a in sys.argv[2:]]
    pipe = subprocess.Popen([R.FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{R.W}x{R.H}',
                             '-r', str(R.FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', out],
                            stdin=subprocess.PIPE)
    import random
    rng = random.Random(os.environ.get('VSEED', out))
    for k, (a, b) in enumerate(pairs):
        if rng.random() < 0.5:      # どちらが左（青側の陣地）かはくじで決める
            a, b = b, a
        with torch.no_grad():
            fr = play_one(a, b, 100 + k, f'v{k}')
        print(a, b, len(fr), 'frames', fr[-1]['gauge'], flush=True)
        render(fr, pipe, int(os.environ.get('VIDX', k + 1)), os.environ.get('VTITLE', '途中提出どうしの対戦'), a, b)
    pipe.stdin.close()
    pipe.wait()
    print(out)


if __name__ == '__main__':
    main()
