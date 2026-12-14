"""光弾アリーナのロゴを作る（SVG が正本、PNG は Chrome で書き出す）。

使い方: python tools/make_logo.py
出力（docs/images/brand/）:
  logo-dark.svg / logo-light.svg   README の見出し用（横長、暗い画面用・明るい画面用）
  mark.svg / mark-512.png          マークだけ（アイコン用）
  social.png                       GitHub の SNS 用画像（1280x640）
  ../thumbnail.jpg                 まとめ動画のサムネイル（1280x720）
背景の social-bg.png / intro-bg.png は tools/make_pov_thumbs.py の目線カメラで描いた試合の 1 場面。

文字は Noto Sans JP（Black）の字形を輪郭に変換して埋め込むので、閲覧側の書体に左右されない。
"""
import math
import os
import shutil
import subprocess

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'docs', 'images', 'brand')
FONT = 'C:/Windows/Fonts/NotoSansJP-VF.ttf'

BLUE, ORANGE = '#3f99ff', '#ff8c26'          # ゲームのチーム色そのまま
INK_DARK, INK_LIGHT = '#f2f4f7', '#15171c'
BG_DARK = '#111318'

_fonts = {}


def font(w):
    if w not in _fonts:
        f = TTFont(FONT)
        _fonts[w] = instancer.instantiateVariableFont(f, {'wght': w})
    return _fonts[w]


def text_path(s, w, size, x, y, track=0.0, skew=0.0, skip=''):
    """文字列 s を輪郭のパスにする。(x, y) は左端のベースライン。
    返り値 (d, 幅, 飛ばした文字の [(左端, 幅)])。skip に入れた文字は描かずに場所だけ空ける"""
    f = font(w)
    gs = f.getGlyphSet()
    cmap = f.getBestCmap()
    upm = f['head'].unitsPerEm
    k = size / upm
    pen = SVGPathPen(gs)
    cx = 0.0
    holes = []
    for ch in s:
        g = cmap[ord(ch)]
        adv = gs[g].width * k
        if ch in skip:
            holes.append((x + cx, adv))
        else:
            t = TransformPen(pen, (k, 0, k * skew, -k, x + cx, y))   # y 反転＋前のめりの斜体
            gs[g].draw(t)
        cx += adv + track * size
    return pen.getCommands(), cx - track * size, holes


def streak(x0, y0, x1, y1, w, color, gid):
    """光弾：尾（x0,y0）は細く透明、頭（x1,y1）は太く白く光る"""
    ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
    L = math.hypot(x1 - x0, y1 - y0)
    return f'''
  <g transform="translate({x0:.1f} {y0:.1f}) rotate({ang:.2f})">
    <path d="M0 0 L{L - w / 2:.1f} {-w / 2:.1f} A{w / 2:.1f} {w / 2:.1f} 0 0 1 {L - w / 2:.1f} {w / 2:.1f} Z" fill="url(#{gid})" filter="url(#glow)"/>
    <path d="M{L * 0.45:.1f} 0 L{L - w * 0.32:.1f} {-w * 0.2:.1f} A{w * 0.2:.1f} {w * 0.2:.1f} 0 0 1 {L - w * 0.32:.1f} {w * 0.2:.1f} Z" fill="#ffffff" opacity="0.95"/>
  </g>'''


def defs(color_a=BLUE, color_b=ORANGE):
    return f'''<defs>
  <linearGradient id="gA" x1="0" x2="1" y1="0" y2="0">
    <stop offset="0" stop-color="{color_a}" stop-opacity="0"/>
    <stop offset="0.55" stop-color="{color_a}" stop-opacity="0.75"/>
    <stop offset="1" stop-color="{color_a}"/>
  </linearGradient>
  <linearGradient id="gB" x1="0" x2="1" y1="0" y2="0">
    <stop offset="0" stop-color="{color_b}" stop-opacity="0"/>
    <stop offset="0.55" stop-color="{color_b}" stop-opacity="0.75"/>
    <stop offset="1" stop-color="{color_b}"/>
  </linearGradient>
  <filter id="glow" x="-20%" y="-200%" width="140%" height="500%">
    <feGaussianBlur stdDeviation="2.2" result="b"/>
    <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
  </filter>
</defs>'''


def mark(cx, cy, R, ink, uid='m', bold=1.0, tail=1.55):
    """マーク：中央の円（陣地）に、両チームの光弾が左右から撃ち込まれている。
    光弾が円を横切る所は円を切り欠く（光が手前を通る感じ）。切り欠きはマスクなので背景色を選ばない"""
    sw = R * 0.15 * bold
    ya, yb = cy - R * 0.26, cy + R * 0.26
    gap = R * 0.3 * bold
    w = R * 0.22 * bold
    cut = ''.join(f'<rect x="{cx - R * 1.2:.1f}" y="{yy - gap / 2:.1f}" width="{R * 2.4:.1f}" height="{gap:.1f}" fill="#000"/>'
                  for yy in (ya, yb))
    return f'''<mask id="{uid}cut" maskUnits="userSpaceOnUse" x="{cx - R * 2}" y="{cy - R * 2}" width="{R * 4}" height="{R * 4}">
  <rect x="{cx - R * 2}" y="{cy - R * 2}" width="{R * 4}" height="{R * 4}" fill="#fff"/>{cut}
</mask>
<g mask="url(#{uid}cut)">
  <circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="{ink}" stroke-width="{sw:.1f}"/>
</g>
<circle cx="{cx}" cy="{cy}" r="{R * 0.11 * bold:.1f}" fill="{ink}"/>
{streak(cx - R * tail, ya, cx + R * 0.62, ya, w, BLUE, 'gA')}
{streak(cx + R * tail, yb, cx - R * 0.62, yb, w, ORANGE, 'gB')}'''


def wordmark(x, y, ink, size=120, sub=True):
    """「光弾アリーナ」の長音「ー」を、すれ違う 2 本の光弾に置き換える"""
    skew = 0.12
    d1, w1, holes = text_path('光弾アリーナ', 900, size, x, y, track=0.02, skew=skew, skip='ー')
    out = [f'<path d="{d1}" fill="{ink}"/>']
    for hx, hw in holes:
        yc = y - size * 0.355                      # 「ー」の高さ（字面の中ほど）
        x0, x1 = hx + size * 0.03 + size * 0.355 * skew, hx + hw - size * 0.01 + size * 0.355 * skew
        h = size * 0.105
        out.append(streak(x0 - size * 0.12, yc - h * 0.66, x1, yc - h * 0.66, h, BLUE, 'gA'))
        out.append(streak(x1 + size * 0.12, yc + h * 0.66, x0 + size * 0.02, yc + h * 0.66, h, ORANGE, 'gB'))
    w = w1
    if sub:
        d2, w2, _ = text_path('KOUDAN ARENA', 700, size * 0.2, x + 4, y + size * 0.42, track=0.42)
        out.append(f'<path d="{d2}" fill="{ink}" opacity="0.6"/>')
        w = max(w1, w2)
    return '\n'.join(out), w


def lockup(ink):
    R = 74
    H = 220
    m = mark(120, 110, R, ink)
    wm, ww = wordmark(250, 128, ink)
    W = int(250 + ww + 30)
    return W, H, f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n{defs()}\n{m}\n{wm}\n</svg>\n'


def chrome_png(svg_path, png_path, W, H):
    exe = next(p for p in [r'C:/Program Files/Google/Chrome/Application/chrome.exe',
                           r'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', shutil.which('chrome') or ''] if p and os.path.exists(p))
    html = svg_path + '.html'
    open(html, 'w', encoding='utf-8').write(
        f'<html><body style="margin:0;background:transparent"><img src="{os.path.basename(svg_path)}" width="{W}" height="{H}"></body></html>')
    subprocess.run([exe, '--headless=new', '--disable-gpu', '--hide-scrollbars', f'--window-size={W},{H}',
                    '--default-background-color=00000000', f'--screenshot={png_path}', 'file:///' + html.replace('\\', '/')],
                   check=True, capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    os.remove(html)


def b64(path):
    import base64
    return 'data:image/png;base64,' + base64.b64encode(open(path, 'rb').read()).decode()


def social():
    """GitHub の SNS 用画像（1280x640）。背景はロゴと同じ青・橙で描いたゲームの 1 場面"""
    W, H = 1280, 640
    bg = os.path.join(OUT, 'social-bg.png')
    m = mark(150, 236, 70, INK_DARK, 's')
    wm, _ = wordmark(262, 262, INK_DARK, size=112)
    d3, _, _ = text_path('8 つの AI の作り方を、3 対 3 で一晩戦わせた', 700, 34, 84, 430)
    d4, _, _ = text_path('強化学習・模倣学習・Q 学習・探索・手書き … 256 試合の総当たり', 500, 22, 86, 478)
    return W, H, f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
{defs()}
<linearGradient id="shade" x1="0" x2="1" y1="0" y2="0">
  <stop offset="0" stop-color="{BG_DARK}" stop-opacity="0.97"/>
  <stop offset="0.42" stop-color="{BG_DARK}" stop-opacity="0.9"/>
  <stop offset="0.66" stop-color="{BG_DARK}" stop-opacity="0.2"/>
  <stop offset="1" stop-color="{BG_DARK}" stop-opacity="0"/>
</linearGradient>
<rect width="{W}" height="{H}" fill="{BG_DARK}"/>
<linearGradient id="fadeL" x1="250" x2="560" y1="0" y2="0" gradientUnits="userSpaceOnUse">
  <stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#fff"/>
</linearGradient>
<mask id="imgfade" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" fill="url(#fadeL)"/>
</mask>
<image href="{b64(bg)}" x="250" y="-70" width="1408" height="792" mask="url(#imgfade)"/>
<rect width="{W}" height="{H}" fill="url(#shade)"/>
<rect x="0" y="{H - 8}" width="{W / 2}" height="8" fill="{BLUE}"/>
<rect x="{W / 2}" y="{H - 8}" width="{W / 2}" height="8" fill="{ORANGE}"/>
{m}
{wm}
<path d="{d3}" fill="{INK_DARK}"/>
<path d="{d4}" fill="{INK_DARK}" opacity="0.62"/>
</svg>
'''


def intro_thumb():
    """まとめ動画（YouTube）のサムネイル 1280x720。橙チームの肩ごしに青チームを見る場面"""
    W, H = 1280, 720
    bg = os.path.join(OUT, 'intro-bg.png')
    m = mark(132, 120, 52, INK_DARK, 'i')
    wm, _ = wordmark(214, 142, INK_DARK, size=84, sub=False)
    d1, w1, _ = text_path('8 つの AI', 900, 128, 70, 470, skew=0.1)
    d2, w2, _ = text_path('一晩の総当たり', 900, 128, 70, 610, skew=0.1)
    d3, w3, _ = text_path('まとめ 4 分半', 700, 30, 0, 0)
    bx, by = W - w3 - 96, 56
    return W, H, f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
{defs()}
<linearGradient id="shade2" x1="0" x2="1" y1="0" y2="0.35">
  <stop offset="0" stop-color="{BG_DARK}" stop-opacity="0.94"/>
  <stop offset="0.45" stop-color="{BG_DARK}" stop-opacity="0.7"/>
  <stop offset="0.8" stop-color="{BG_DARK}" stop-opacity="0.05"/>
</linearGradient>
<image href="{b64(bg)}" x="0" y="0" width="{W}" height="{H}"/>
<rect width="{W}" height="{H}" fill="url(#shade2)"/>
{m}
{wm}
<path d="{d1}" fill="{INK_DARK}"/>
<path d="{d2}" fill="{INK_DARK}"/>
<rect x="70" y="638" width="250" height="10" rx="5" fill="{BLUE}"/>
<rect x="330" y="638" width="250" height="10" rx="5" fill="{ORANGE}"/>
<rect x="{bx - 24:.0f}" y="{by - 40}" width="{w3 + 48:.0f}" height="56" rx="28" fill="#ffffff" opacity="0.94"/>
<path d="{d3}" fill="{BG_DARK}" transform="translate({bx:.0f} {by})"/>
</svg>
'''


def main():
    os.makedirs(OUT, exist_ok=True)
    # README 用（背景なし。GitHub の暗い画面・明るい画面で切り替える）
    for name, ink in [('logo-dark', INK_DARK), ('logo-light', INK_LIGHT)]:
        W, H, svg = lockup(ink)
        p = os.path.join(OUT, name + '.svg')
        open(p, 'w', encoding='utf-8').write(svg)
        chrome_png(p, os.path.join(OUT, name + '.png'), W * 2, H * 2)
    # マーク単体（アイコン）
    S = 512
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{S}" height="{S}" viewBox="0 0 {S} {S}">\n{defs()}\n'
           f'<rect width="{S}" height="{S}" rx="96" fill="{BG_DARK}"/>\n{mark(S / 2 + 14, S / 2, 158, INK_DARK, bold=1.45, tail=1.35)}\n</svg>\n')
    p = os.path.join(OUT, 'mark.svg')
    open(p, 'w', encoding='utf-8').write(svg)
    chrome_png(p, os.path.join(OUT, 'mark-512.png'), S, S)
    W, H, svg = social()
    p = os.path.join(OUT, 'social.svg')
    open(p, 'w', encoding='utf-8').write(svg)
    chrome_png(p, os.path.join(OUT, 'social.png'), W, H)
    os.remove(p)                      # 背景画像を抱えて重いので、正本は PNG だけ残す
    W, H, svg = intro_thumb()
    p = os.path.join(OUT, 'intro.svg')
    open(p, 'w', encoding='utf-8').write(svg)
    png = os.path.join(OUT, 'intro.png')
    chrome_png(p, png, W, H)
    os.remove(p)
    from PIL import Image
    Image.open(png).convert('RGB').save(os.path.join(ROOT, 'docs', 'images', 'thumbnail.jpg'), quality=92)
    os.remove(png)
    print('ok', sorted(os.listdir(OUT)))


if __name__ == '__main__':
    main()
