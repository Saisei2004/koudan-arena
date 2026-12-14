"""試合のサムネイルを「選手の肩ごしの目線」で作る。

動画にした試合を同じ種でもう一度回し、撃ち合いが一番激しい瞬間を探して、
撃っている選手の後ろにカメラを置いて描く。

使い方: python tools/make_pov_thumbs.py [試合番号 ...]
  入力: results/match_videos.json（どちらが左右の陣地だったか）
  出力: docs/images/matches/NN.jpg（1280x720）
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'ladder'))
import make_video as MV  # noqa: E402  （ARENA_CORE と sys.path の設定もここで済む）
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import game as G  # noqa: E402
import render2 as R  # noqa: E402

ORDER = ['pbt', 'ppo', 'imitation', 'master', 'qlearn', 'league', 'codeevo', 'search']
JA = {'pbt': '集団学習', 'ppo': 'PPO 自己対戦', 'imitation': '真似→強化', 'master': '手書きの達人',
      'qlearn': 'Q 学習', 'league': 'リーグ戦', 'codeevo': 'コード書き換え AI', 'search': '手書き＋先読み'}
ROLE = {'S': '射手', 'B': '突撃', 'G': '盾'}
# サムネイルの大見出し（試合ガイドのひとことから短く）
HOOK = {1: '王者 vs 2 位', 2: '王者が負けた!?', 3: '手書きが王者に挑む', 4: '100 対 0 の完封', 5: '100 対 97',
        6: '256 戦で 3 敗だけ', 7: '256 戦全勝', 8: '最長 78 秒の死闘', 9: '100 対 0 の完封', 10: '番狂わせ',
        11: '100 対 0', 12: 'ゲージ 1 の完敗', 13: '256 戦全勝', 14: '学習 vs 手書き', 15: '番狂わせ',
        16: '操作か、作戦か', 17: '約 1 分の長期戦', 18: '先読みの意地', 19: '4 位 vs 5 位', 20: '達人が 86%',
        21: '手書きどうしの対決', 22: '256 戦全勝', 23: 'ゲージ 1 の完敗', 24: 'Q 学習が 91%', 25: '256 戦全勝',
        26: '下位どうしの対決', 27: 'ゲージ 4 止まり', 28: '最下位決定戦'}


def best_moment(frames, prefer_team):
    """撃っていて、前方に敵が見えている瞬間を点数づけして一番を返す (時刻, 選手)"""
    best, arg = -1e9, None
    n = len(frames)
    for t in range(20, n - 5):
        fr = frames[t]
        shooters = {e[1] for e in fr['events'] if e[0] == 'fire'}
        for i in shooters:
            a = fr['agents'][i]
            if not a['alive']:
                continue
            fwd = np.array([math.cos(a['face']), math.sin(a['face'])])
            sc = 0.0
            for j, b in enumerate(fr['agents']):
                if b['team'] == a['team'] or not b['alive']:
                    continue
                d = np.array(b['pos']) - a['pos']
                dist = np.linalg.norm(d)
                cos = d @ fwd / max(dist, 1e-6)
                if 2.0 < dist < 7.0 and cos > 0.9:
                    sc += 3 + 2 * cos
            if sc == 0:
                continue
            # 自分の真後ろに味方がいるとカメラをふさぐので避ける
            if any(c['team'] == a['team'] and c is not a and c['alive'] and
                   np.linalg.norm(np.array(c['pos']) - (np.array(a['pos']) - 1.5 * fwd)) < 1.0 for c in fr['agents']):
                continue
            sc += 0.5 * len(fr['bullets'])
            if a['team'] != prefer_team:
                continue
            sc += 1.0 if fr['owner'] in (0, 1) else 0       # 円が取られている最中
            if sc > best:
                best, arg = sc, (t, i)
    return arg


def pov_image(frames, t, i):
    g = G.Game(0)
    p = R.Painter(g)
    for q in range(max(0, t - 4), t + 1):
        p.events(frames[q])
    fr = frames[t]
    p.set_state(fr, fr, 0)
    a = fr['agents'][i]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    fwd = np.array([math.cos(a['face']), math.sin(a['face'])])
    side = np.array([-fwd[1], fwd[0]])
    look = np.array(a['pos']) + 1.9 * fwd - 0.4 * side      # 少し右肩ごしに
    cam.lookat[:] = [look[0], look[1], 0.4]
    cam.distance = 3.4
    cam.azimuth = math.degrees(a['face']) + 8
    cam.elevation = -21
    p.r.update_scene(p.d, camera=cam)
    p.draw_fx(p.r.scene, fr)
    return Image.fromarray(p.r.render()), a


def stroke_text(d, xy, s, font, fill, w=6):
    d.text(xy, s, font=font, fill=fill, stroke_width=w, stroke_fill=(10, 10, 12))


def compose(img, k, a, b, shooter_team_m, role, hook):
    W, H = 1280, 720
    im = img.convert('RGB').resize((W, H))
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for y in range(H):    # 下と上を少し暗くして文字を読みやすく
        al = int(max(0, (y - H * 0.55) / (H * 0.45)) * 190 + max(0, (H * 0.18 - y) / (H * 0.18)) * 120)
        od.line([(0, y), (W, y)], fill=(0, 0, 0, al))
    im = Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB')
    d = ImageDraw.Draw(im)
    F = lambda s: ImageFont.truetype(R.FONTB, s)
    stroke_text(d, (36, 26), f'第 {k} 試合', F(44), (255, 255, 255), 5)
    # 右上: 対戦カード
    card = f'{JA[a]}  vs  {JA[b]}'
    f2 = F(34)
    tw = d.textlength(card, font=f2)
    stroke_text(d, (W - 36 - tw, 32), card, f2, (255, 255, 255), 5)
    # 大見出し
    size = 118
    f = F(size)
    while d.textlength(hook, font=f) > W - 80:
        size -= 6
        f = F(size)
    stroke_text(d, (40, H - size - 92), hook, f, (255, 214, 64), 9)
    # 誰の目線か
    col = tuple(bytes.fromhex(MV.COLOR[shooter_team_m].lstrip('#')))
    lab = f'{JA[shooter_team_m]}の{ROLE[role]}の目線'
    f3 = F(34)
    d.rectangle([40, H - 70, 52, H - 30], fill=col)
    stroke_text(d, (64, H - 74), lab, f3, (255, 255, 255), 5)
    return stamp_logo(im)


def stamp_logo(im):
    """右下にロゴ（tools/make_logo.py で作ったもの）を小さく入れる"""
    p = os.path.join(ROOT, 'docs', 'images', 'brand', 'logo-dark.png')
    if not os.path.exists(p):
        return im
    lg = Image.open(p).convert('RGBA')
    w = 250
    lg = lg.resize((w, round(lg.height * w / lg.width)), Image.LANCZOS)
    im = im.convert('RGBA')
    im.alpha_composite(lg, (im.width - w - 28, im.height - lg.height - 22))
    return im.convert('RGB')


def main():
    vids = json.load(open(os.path.join(ROOT, 'results', 'match_videos.json'), encoding='utf-8'))
    pairs = [(ORDER[i], ORDER[j]) for i in range(8) for j in range(i + 1, 8)]
    ks = [int(x) for x in sys.argv[1:]] or list(range(1, 29))
    for k in ks:
        v = vids[str(k)]
        a, b = pairs[k - 1]
        left, right = v['left'], v['right']
        with torch.no_grad():
            frames = MV.play_one(left, right, 100, 'v0')
        g = frames[-1]['gauge']
        win_team = 0 if v['winner'] == left else 1     # 動画の試合で勝った側の目線にする
        R.set_teams([MV.COLOR[left], MV.COLOR[right]], [MV.SHORT[left], MV.SHORT[right]])
        t, i = best_moment(frames, win_team)
        img, ag = pov_image(frames, t, i)
        m = left if ag['team'] == 0 else right
        out = compose(img, k, a, b, m, ag['role'], HOOK[k])
        out.save(os.path.join(ROOT, 'docs', 'images', 'matches', f'{k:02d}.jpg'), quality=90)
        print(k, left, right, 'gauge', [round(x) for x in g], 'video', v['gauge'], 'moment', t, 'agent', i, m, ag['role'],
              flush=True)


if __name__ == '__main__':
    main()
