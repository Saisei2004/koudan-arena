"""本番の総当たり 28 組の「試合ガイド」（docs/matches.md）とサムネイルを作る。

使い方: python tools/make_match_page.py
  入力: results/final_results.json（各組 256 試合の結果）
        results/match_videos.json（動画にした 1 試合の結果と YouTube の ID）
  出力: docs/matches.md, docs/images/matches/NN.jpg
"""
import json
import os
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ['pbt', 'ppo', 'imitation', 'master', 'qlearn', 'league', 'codeevo', 'search']
JA = {'pbt': '集団学習', 'ppo': 'PPO 自己対戦', 'imitation': '真似→強化', 'master': '手書きの達人',
      'qlearn': 'Q 学習', 'league': 'リーグ戦', 'codeevo': 'コード書き換え AI', 'search': '手書き＋先読み'}
COLOR = {'ppo': '#2e86de', 'qlearn': '#f0812a', 'pbt': '#9b59b6', 'league': '#16a085',
         'imitation': '#e6c229', 'master': '#e84393', 'codeevo': '#d63031', 'search': '#7ed321'}
FONT = next(p for p in ['C:/Windows/Fonts/YuGothB.ttc', '/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc',
                        '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'] if os.path.exists(p))


def head_to_head():
    """各組の勝ち数（256 試合ぶん）を {(a, b): a の勝ち数, 試合数} にまとめる"""
    w = defaultdict(lambda: [0, 0])
    for r in json.load(open(os.path.join(ROOT, 'results', 'final_results.json'), encoding='utf-8')):
        a, b = os.path.basename(r['a']), os.path.basename(r['b'])
        if a not in JA or b not in JA:
            continue
        n = r['a_win'] + r['b_win'] + r['draw']
        w[(a, b)][0] += r['a_win'] + r['draw'] / 2
        w[(a, b)][1] += n
        w[(b, a)][0] += r['b_win'] + r['draw'] / 2
        w[(b, a)][1] += n
    return w


def verdict(p):
    if p >= 0.9:
        return '圧勝'
    if p >= 0.7:
        return '優勢'
    if p >= 0.55:
        return '競り勝ち'
    return 'ほぼ五分'


def thumb(k, a, b, path, bg=None):
    """試合のサムネイル。bg があれば試合の 1 コマを暗くして背景にする"""
    W, H = 1280, 720
    im = Image.open(bg).convert('RGB').resize((W, H)) if bg else Image.new('RGB', (W, H), '#16181d')
    im = Image.alpha_composite(im.convert('RGBA'), Image.new('RGBA', (W, H), (10, 12, 16, 195))).convert('RGB')
    d = ImageDraw.Draw(im)
    f1 = ImageFont.truetype(FONT, 54)
    d.text((70, 60), f'第 {k} 試合', font=f1, fill='#ffffff')
    f5 = ImageFont.truetype(FONT, 32)
    d.text((70, 135), '光弾アリーナ　本番の総当たり（全 28 組）', font=f5, fill='#b8bec8')
    for i, m in enumerate([a, b]):
        y = 300 + i * 190
        d.rectangle([70, y, 86, y + 110], fill=COLOR[m])
        size = 96
        f = ImageFont.truetype(FONT, size)
        while d.textlength(JA[m], font=f) > W - 220:
            size -= 6
            f = ImageFont.truetype(FONT, size)
        d.text((116, y + (110 - size) / 2 - 8), JA[m], font=f, fill='#ffffff')
    d.text((116, 418), '対', font=ImageFont.truetype(FONT, 44), fill='#9aa1ab')
    im.save(path, quality=90)


def main():
    w = head_to_head()
    vids = json.load(open(os.path.join(ROOT, 'results', 'match_videos.json'), encoding='utf-8'))
    notes = json.load(open(os.path.join(ROOT, 'results', 'match_notes.json'), encoding='utf-8'))
    os.makedirs(os.path.join(ROOT, 'docs', 'images', 'matches'), exist_ok=True)
    rows, k = [], 0
    for i in range(8):
        for j in range(i + 1, 8):
            k += 1
            a, b = ORDER[i], ORDER[j]
            v = vids[str(k)]
            p = w[(a, b)][0] / w[(a, b)][1]
            fav, pf = (a, p) if p >= 0.5 else (b, 1 - p)
            rows.append(dict(k=k, a=a, b=b, p=p, fav=fav, pf=pf, v=v, note=notes.get(str(k), '')))

    vid = [r for r in rows if r['v'].get('yt')]
    L = ['# 試合ガイド：本番の総当たり', '',
         '本番では 8 手法が全員と 256 試合ずつ戦いました（全 28 組）。',
         f'そのうち **{len(vid)} 試合を動画にしました**。サムネイルを押すと YouTube（音なし・30 秒〜1 分半）が開きます。', '',
         'サムネイルは、その組み合わせの試合の 1 場面を、勝った側の選手の肩ごしに描いたものです。', '',
         '## 動画で見る', '']
    cells = []
    for r in vid:
        v = r['v']
        upset = v['winner'] != r['fav']
        cap = (f'<b>第 {r["k"]} 試合</b><br>{JA[r["a"]]} 対 {JA[r["b"]]}<br>'
               f'<sub>この試合：{JA[v["winner"]]}の勝ち（{v["gauge"]}）' + ('・番狂わせ' if upset else '') + '</sub>')
        cells.append(f'<a href="https://youtu.be/{v["yt"]}"><img src="images/matches/{r["k"]:02d}.jpg" width="260"></a><br>{cap}')
    L.append('<table>')
    for x in range(0, len(cells), 3):
        L.append('<tr>' + ''.join(f'<td width="33%" valign="top">{c}</td>' for c in cells[x:x + 3]) + '</tr>')
    L += ['</table>', '',
          '- **この試合**：動画にした 1 試合の結果です。256 試合の結果と逆になったものを「番狂わせ」としています。', '',
          '## 全 28 組の結果', '',
          '| 組 | 組み合わせ | 256 試合の結果 | 動画 | ひとこと |', '|---|---|---|---|---|']
    for r in rows:
        v = r['v']
        res = f'**{JA[r["fav"]]}** {r["pf"]:.0%}（{verdict(r["pf"])}）'
        link = f'[見る](https://youtu.be/{v["yt"]})' if v.get('yt') else '―'
        L.append(f'| {r["k"]} | {JA[r["a"]]} 対 {JA[r["b"]]} | {res} | {link} | {r["note"]} |')
    L += ['', '各手法の中身は [8 つの手法](02_methods.md) にあります。', '', '---', '',
          '動画は [`ladder/make_video.py`](../ladder/make_video.py)、サムネイルは '
          '[`tools/make_pov_thumbs.py`](../tools/make_pov_thumbs.py) で作り直せます。', '']
    open(os.path.join(ROOT, 'docs', 'matches.md'), 'w', encoding='utf-8').write('\n'.join(L))
    print('docs/matches.md', len(rows), 'rows')


if __name__ == '__main__':
    main()
