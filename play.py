"""2 つの手法を戦わせる入口。

  python play.py pbt ppo              # 集団学習 対 PPO を 32 試合×左右入れ替えで戦わせ、勝率を出す
  python play.py pbt baseline -n 8    # 基準ボット（手書きの簡単な相手）とも戦える
  python play.py pbt ppo --video vs.mp4   # 1 試合を動画にする（ffmpeg と mujoco が必要）

使える名前: master search codeevo imitation ppo qlearn league pbt baseline
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ['ARENA_CORE'] = os.path.join(ROOT, 'arena')
sys.path.insert(0, os.path.join(ROOT, 'arena'))
sys.path.insert(0, os.path.join(ROOT, 'ladder'))

NAMES = {'master': '手書きの達人', 'search': '手書き＋先読み', 'codeevo': 'コード書き換え AI', 'imitation': '真似→強化',
         'ppo': 'PPO 自己対戦', 'qlearn': 'Q 学習', 'league': 'リーグ戦', 'pbt': '集団学習', 'baseline': '基準ボット'}


def spec(name):
    return 'builtin:baseline' if name == 'baseline' else os.path.join(ROOT, 'methods', name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('a', choices=NAMES)
    ap.add_argument('b', choices=NAMES)
    ap.add_argument('-n', type=int, default=32, help='同時に回す試合数（左右入れ替えで 2 倍になる）')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--video', help='1 試合を動画に書き出す先（.mp4）')
    args = ap.parse_args()

    if args.video:   # 動画は ladder/make_video.py に任せる
        if 'baseline' in (args.a, args.b):
            sys.exit('動画は 8 つの手法どうしで作れます')
        sys.exit(subprocess.call([sys.executable, os.path.join(ROOT, 'ladder', 'make_video.py'), args.video,
                                  f'{args.a}:{args.b}']))

    import torch
    import api
    import match_one as M
    if not torch.cuda.is_available():
        sys.exit('GPU（CUDA）が必要です。ゲーム本体が GPU で何千試合も同時に回す作りのためです')
    with torch.no_grad():
        pa, pb = M.load(spec(args.a), args.n, 'a'), M.load(spec(args.b), args.n, 'b')
        r1 = api.play(pa, pb, args.n, seed=args.seed, timing=True)
        r2 = api.play(pa, pb, args.n, seed=args.seed + 1, swap=True, timing=True)
    aw, bw = r1['a_win'] + r2['a_win'], r1['b_win'] + r2['b_win']
    d = r1['draw'] + r2['draw']
    tot = aw + bw + d
    A, B = NAMES[args.a], NAMES[args.b]
    print(f'{A} {aw} 勝 / {B} {bw} 勝 / 引き分け {d}（全 {tot} 試合）')
    print(f'{A} の勝率 {(aw + d / 2) / tot:.1%}')
    print(f'考える時間（{args.n} 試合ぶんを 1 回）: {A} {(r1["ms_a"] + r2["ms_a"]) / 2:.1f} ms・{B} {(r1["ms_b"] + r2["ms_b"]) / 2:.1f} ms')


if __name__ == '__main__':
    main()
