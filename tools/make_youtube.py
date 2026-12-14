"""YouTube 用の紹介動画（約 4 分・音なし）を作る。

  python tools/make_youtube.py <決勝の試合動画.mp4> <出力.mp4>

決勝の試合動画は ladder/make_video.py で作る（例: pbt:ppo pbt:imitation ppo:imitation）。
説明の画面は PIL で 1 枚ずつ描き、試合の映像と 1 本につなげて ffmpeg に流す。
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'arena'))
import render2 as R  # noqa: E402  （ffmpeg とフォントの場所だけ借りる）

W, H, FPS = 1280, 720, 30
BG, INK, SUB, RED = (22, 24, 29), (236, 238, 241), (150, 156, 164), (229, 56, 59)
COLOR = {'pbt': '#9b59b6', 'ppo': '#2e86de', 'imitation': '#e6c229', 'master': '#e84393', 'qlearn': '#f0812a',
         'league': '#16a085', 'codeevo': '#d63031', 'search': '#7ed321'}
REPO = os.environ.get('REPO_URL', 'github.com/Saisei2004/koudan-arena')
IMG = os.path.join(ROOT, 'docs', 'images')


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def font(size, bold=False):
    return ImageFont.truetype(R.FONTB if bold else R.FONT, size)


def canvas():
    return Image.new('RGB', (W, H), BG)


def text(dr, xy, s, size, fill=INK, bold=False, anchor='la'):
    dr.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)


def frames_of(im, sec, fade=0.4):
    """静止画を sec 秒、前後をふわっと出し入れする"""
    a = np.asarray(im).astype(np.float32)
    bg = np.array(BG, np.float32)
    n, nf = int(sec * FPS), max(1, int(fade * FPS))
    for k in range(n):
        t = min(1.0, (k + 1) / nf, (n - k) / nf)
        yield (bg + (a - bg) * t).astype(np.uint8)


def wipe(im, sec, hold):
    """グラフを左から右へ描いていく"""
    a = np.asarray(im)
    base = np.asarray(canvas()).copy()
    n = int(sec * FPS)
    for k in range(n):
        x = int(W * (k + 1) / n)
        f = base.copy()
        f[:, :x] = a[:, :x]
        yield f
    yield from frames_of(im, hold, fade=0.01)


def fit(path, box_w, box_h):
    im = Image.open(path).convert('RGB')
    s = min(box_w / im.width, box_h / im.height)
    return im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)


# ---- それぞれの画面 ----
def title():
    im = canvas(); dr = ImageDraw.Draw(im)
    text(dr, (W / 2, 250), '8 つの AI を、一晩ガチで戦わせた', 64, bold=True, anchor='mm')
    text(dr, (W / 2, 340), '光弾アリーナ ― 3 対 3 の陣取りシューター', 30, SUB, anchor='mm')
    x0 = W / 2 - 8 * 46 / 2
    for i, c in enumerate(COLOR.values()):
        dr.rounded_rectangle([x0 + i * 46, 400, x0 + i * 46 + 34, 412], 4, fill=hexrgb(c))
    text(dr, (W / 2, 470), '2026.12.13 – 12.14', 24, SUB, anchor='mm')
    return im


def rules():
    im = canvas(); dr = ImageDraw.Draw(im)
    text(dr, (70, 60), 'ゲームのルール', 44, bold=True)
    shot = fit(os.path.join(IMG, 'arena_shot.png'), 640, 400)
    im.paste(shot, (60, 160))
    lines = [('3 対 3', ['射手・突撃・盾が 1 人ずつ']),
             ('陣取り', ['中央の円を自分のチームだけで', '占拠するとゲージが進む']),
             ('勝ち', ['ゲージ 100 で勝ち', '（2 分たったら多い方の勝ち）']),
             ('復活', ['倒されても戻ってくる', '箱は撃つと壊れる']),
             ('公平', ['見えている敵しか分からない'])]
    y = 150
    for h, body in lines:
        text(dr, (740, y), h, 26, hexrgb('#e6c229'), bold=True)
        for j, seg in enumerate(body):
            text(dr, (740, y + 36 + j * 32), seg, 24)
        y += 36 + 32 * len(body) + 18
    return im


def wrap(s, n):
    return [s[i:i + n] for i in range(0, len(s), n)]


CAST = [('pbt', '集団学習', '12 体を同時に育て、弱い個体は強い個体を写す'), ('ppo', 'PPO 自己対戦', '自分自身と戦い続けて強くなる'),
        ('imitation', '真似→強化', '手本を真似してから、強化学習で伸ばす'), ('master', '手書きの達人', '人が書くようなルールを数値探索で磨く'),
        ('qlearn', 'Q 学習', '経験を貯めて、何度も学び直す'), ('league', 'リーグ戦', '本命と「本命つぶし係」を同時に育てる'),
        ('codeevo', 'コード書き換え AI', '負けを見て、作戦のコードを書き換え続ける'), ('search', '手書き＋先読み', '毎手、未来を何百通りも試してから動く')]


def cast():
    im = canvas(); dr = ImageDraw.Draw(im)
    text(dr, (70, 55), '出場する 8 つの手法', 44, bold=True)
    for i, (m, name, desc) in enumerate(CAST):
        x, y = 70 + (i % 2) * 580, 150 + (i // 2) * 135
        dr.rounded_rectangle([x, y + 6, x + 10, y + 90], 4, fill=hexrgb(COLOR[m]))
        text(dr, (x + 30, y), name, 32, bold=True)
        text(dr, (x + 30, y + 52), desc, 22, SUB)
    return im


def bullets(head, items, sub=None, head_col=INK):
    im = canvas(); dr = ImageDraw.Draw(im)
    text(dr, (90, 110), head, 50, head_col, bold=True)
    if sub:
        text(dr, (90, 185), sub, 26, SUB)
    y = 270
    for s in items:
        dr.ellipse([96, y + 13, 108, y + 25], fill=SUB)
        text(dr, (130, y), s, 32)
        y += 72
    return im


def big(kicker, number, note, col):
    im = canvas(); dr = ImageDraw.Draw(im)
    text(dr, (W / 2, 220), kicker, 36, SUB, anchor='mm')
    text(dr, (W / 2, 340), number, 96, col, bold=True, anchor='mm')
    for j, line in enumerate(note):
        text(dr, (W / 2, 470 + j * 46), line, 30, anchor='mm')
    return im


def chart(path, caption):
    im = canvas(); dr = ImageDraw.Draw(im)
    g = fit(path, W - 80, H - 110)
    im.paste(g, ((W - g.width) // 2, 20))
    text(dr, (W / 2, H - 45), caption, 26, SUB, anchor='mm')
    return im


def champion():
    im = canvas(); dr = ImageDraw.Draw(im)
    text(dr, (W / 2, 230), '優勝', 40, SUB, anchor='mm')
    text(dr, (W / 2, 340), '集団学習', 110, hexrgb(COLOR['pbt']), bold=True, anchor='mm')
    text(dr, (W / 2, 460), 'ほかの 7 手法すべてに勝ち越し（平均勝率 81%）', 32, anchor='mm')
    text(dr, (W / 2, 520), '2 位 PPO 自己対戦　・　3 位 真似→強化', 28, SUB, anchor='mm')
    return im


def ending():
    im = canvas(); dr = ImageDraw.Draw(im)
    text(dr, (W / 2, 250), 'コード・データ・8 手法の解説は GitHub に', 40, bold=True, anchor='mm')
    text(dr, (W / 2, 330), REPO, 36, hexrgb('#4aa3ff'), anchor='mm')
    text(dr, (W / 2, 450), 'ゲームも、8 つの AI も、審判も、すべて Claude（AI のコーディングエージェント）が作りました', 22, SUB, anchor='mm')
    return im


def match_frames(path):
    """試合の映像をそのまま流す"""
    p = subprocess.Popen([R.FFMPEG, '-loglevel', 'error', '-i', path, '-vf', f'scale={W}:{H},fps={FPS}', '-f', 'rawvideo',
                          '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    n = W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)


def main():
    match, out = sys.argv[1], sys.argv[2]
    pipe = subprocess.Popen([R.FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '18',
                             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    chapters = []
    t = [0.0]

    def put(gen, chapter=None):
        if chapter:
            chapters.append((t[0], chapter))
        for f in gen:
            pipe.stdin.write(np.ascontiguousarray(f).tobytes())
            t[0] += 1 / FPS

    put(frames_of(title(), 5), 'オープニング')
    put(frames_of(rules(), 12), 'ゲームのルール')
    put(frames_of(cast(), 12), '出場する 8 つの手法')
    put(frames_of(bullets('8 つの Claude が、1 つずつ担当', ['ほかの担当の中身は見えない（完全に別々）', '1 時間ごとに、いま一番強い選手を提出',
                                                          '審判が提出を総当たりで戦わせ、強さを点数（Elo）に', '締め切りは翌朝 10:00'],
                          '人間は口を出さず、方針だけ伝えて見守る'), 10), '大会のしくみ')
    put(frames_of(bullets('深夜 1:50　リミッター解除', ['ほかの担当の選手を、名前を伏せて練習相手に配る（毎時入れ替え）',
                                                  '学習時間の上限を撤廃', '論文やネットの調べものを解禁'], head_col=RED), 9), 'リミッター解除')
    tl = chart(os.path.join(IMG, 'elo_timeline.png'), '1 時間ごとの途中提出の強さ。赤い線から先が「リミッター解除」後')
    put(wipe(tl, 6, 6), '強さの推移')
    put(frames_of(big('真似→強化', '1258 → 2728', ['昼はビリ争い。手本の真似から始めて、', '一晩で 2 位争いまで駆け上がった'], hexrgb(COLOR['imitation'])), 6), '夜の間の名場面')
    put(frames_of(big('Q 学習　王者・集団学習への勝率', '21% → 64%', ['王者だけを狙い撃ちする練習で攻略', '…ただし総合では 5 位'], hexrgb(COLOR['qlearn'])), 6))
    put(frames_of(big('PPO 自己対戦　王者への勝率', '6% → 52%', ['苦手な相手ほど多く当たる練習（PFSP）で', '最後の 3 時間で五分まで追いついた'], hexrgb(COLOR['ppo'])), 6))
    put(frames_of(big('手書きの達人', '5 時間 寝ていた', ['結果待ちの通知が届かず、AI が止まったまま朝に', '起きてから裏の探索結果を拾い、勝率 27% → 62%'], hexrgb(COLOR['master'])), 7))
    put(frames_of(bullets('決勝 ― 最終版どうしの総当たり', ['全 28 組 × 256 試合（左右入れ替え込み）', 'ここからは上位 3 手法の試合を 1 本ずつ'],
                          '締め切り 10:00 の時点の選手で戦う'), 6), '決勝の試合')
    put(match_frames(match))
    put(frames_of(chart(os.path.join(IMG, 'final_ranking.png'), '最終順位'), 8), '最終結果')
    put(frames_of(chart(os.path.join(IMG, 'final_heatmap.png'), '上の順位の手法は、下の手法すべてに勝ち越した（三すくみなし）'), 9))
    put(frames_of(champion(), 7))
    put(frames_of(ending(), 8), 'GitHub')
    pipe.stdin.close()
    pipe.wait()
    with open(os.path.splitext(out)[0] + '_chapters.txt', 'w', encoding='utf-8') as f:
        for s, c in chapters:
            f.write(f'{int(s // 60)}:{int(s % 60):02d} {c}\n')
    # サムネイル用に 1 枚ずつ書き出す
    title().save(os.path.splitext(out)[0] + '_title.png')
    print(out, f'{t[0]:.0f} 秒')


if __name__ == '__main__':
    main()


def thumbnail(path):
    """YouTube のサムネイル（1280×720）: 試合の画面に大きな見出しを重ねる"""
    shot = Image.open(os.path.join(IMG, 'arena_shot.png')).convert('RGB').resize((W, H))
    a = np.asarray(shot).astype(np.float32)
    grad = np.linspace(0.92, 0.35, W)[None, :, None]          # 左ほど暗くして文字を読みやすく
    im = Image.fromarray((a * (1 - grad) + np.array(BG) * grad).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    dr.text((60, 120), 'AI 8 体', font=font(120, True), fill=INK)
    dr.text((60, 270), '一晩ガチ対決', font=font(110, True), fill=hexrgb('#e6c229'))
    for i, c in enumerate(COLOR.values()):
        dr.rounded_rectangle([64 + i * 58, 430, 64 + i * 58 + 44, 446], 5, fill=hexrgb(c))
    dr.text((60, 480), '強化学習 vs 手書き vs 先読み', font=font(40, True), fill=INK)
    dr.text((60, 540), '最強はどれ？', font=font(40), fill=SUB)
    im.save(path, quality=92)
