"""光弾アリーナ v2 の試合を MuJoCo で描く（位置を置いて描くだけ。物理は game.py）。

  python render2.py OUT.mp4 --seeds 3,8
"""
import argparse
import math
import os
import shutil
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import bots
import game as G

FFMPEG = os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg'   # 動画の書き出しに使う


def _font(names):
    """日本語が出るフォントを探す（Windows・macOS・Linux の順）"""
    for n in names:
        if os.path.exists(n):
            return n
    return names[-1]


FONT = _font([r'C:\Windows\Fonts\meiryo.ttc', '/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc',
              '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'])
FONTB = _font([r'C:\Windows\Fonts\meiryob.ttc', '/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc',
               '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'])
W, H, FPS = 1280, 720, 30
TEAM = [np.array([0.25, 0.6, 1.0]), np.array([1.0, 0.55, 0.15])]
TEAM_U8 = [(70, 155, 255), (255, 145, 45)]
TNAME = ['青', 'オレンジ']


def set_teams(cols, names):
    """チームの色と名前を差し替える（手法ごとの色で描くため）。Painter を作る前に呼ぶ。cols は '#rrggbb'"""
    global TEAM, TEAM_U8, TNAME
    u8 = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in cols]
    TEAM_U8 = u8
    TEAM = [np.array(u) / 255.0 for u in u8]
    TNAME = list(names)
WALL_H = 0.55


def rgba(c, a=1.0):
    return f'{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} {a}'


def mjcf(game):
    s = ['<mujoco><visual><global offwidth="1920" offheight="1080" fovy="42"/><quality shadowsize="8192"/>'
         '<headlight ambient="0.28 0.28 0.32" diffuse="0.35 0.35 0.38" specular="0.05 0.05 0.05"/>'
         '<map znear="0.05"/></visual>',
         '<asset>'
         '<texture name="fl" type="2d" builtin="checker" rgb1="0.30 0.31 0.34" rgb2="0.27 0.28 0.31" width="512" height="512"/>'
         '<material name="floor" texture="fl" texrepeat="16 10" reflectance="0.12"/>'
         '<material name="wall" rgba="0.36 0.38 0.44 1" specular="0.2" shininess="0.3"/>'
         '<material name="cap" rgba="0.62 0.66 0.74 1"/>'
         '<material name="crate" rgba="0.62 0.46 0.28 1" specular="0.1"/>'
         '</asset><worldbody>',
         '<light pos="4 2 12" dir="0.15 0.25 -1" diffuse="0.55 0.55 0.55" specular="0.2 0.2 0.2" castshadow="true"/>',
         '<light pos="12 8 9" dir="-0.2 -0.2 -1" diffuse="0.25 0.25 0.3" castshadow="false"/>',
         '<camera name="cam" pos="8 -4.6 12.6" xyaxes="1 0 0 0 0.80 0.60"/>',
         f'<geom type="plane" size="{G.MW / 2} {G.MH / 2} 0.1" pos="{G.MW / 2} {G.MH / 2} 0" material="floor"/>',
         # 場所ごとの床の色
         f'<geom type="box" pos="8 8.85 0.002" size="8 1.15 0.002" rgba="0.33 0.40 0.52 0.35" contype="0" conaffinity="0"/>',
         f'<geom type="box" pos="8 1.15 0.002" size="8 1.15 0.002" rgba="0.50 0.40 0.30 0.30" contype="0" conaffinity="0"/>',
         f'<geom type="box" pos="8 5 0.003" size="2 2 0.002" rgba="0.55 0.55 0.6 0.30" contype="0" conaffinity="0"/>',
         ]
    for x, c in [(0.75, TEAM[0]), (G.MW - 0.75, TEAM[1])]:
        s.append(f'<geom type="box" pos="{x} 5 0.004" size="0.75 1.4 0.002" rgba="{rgba(c, 0.28)}" contype="0" conaffinity="0"/>')
    for r in game.walls:
        if r[0] < -0.2 or r[1] < -0.2 or r[2] > G.MW + 0.2 or r[3] > G.MH + 0.2:
            h = 0.35   # 外周は低く（中が見えるように）
        else:
            h = WALL_H
        cx, cy, sx, sy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2, (r[2] - r[0]) / 2, (r[3] - r[1]) / 2
        s.append(f'<geom type="box" pos="{cx} {cy} {h / 2}" size="{sx} {sy} {h / 2}" material="wall" contype="0" conaffinity="0"/>')
        s.append(f'<geom type="box" pos="{cx} {cy} {h + 0.012}" size="{sx + 0.01} {sy + 0.01} 0.012" material="cap" contype="0" conaffinity="0"/>')
    s.append(f'<body name="zone" mocap="true" pos="{G.ZONE[0]} {G.ZONE[1]} 0.006"><geom name="zone" type="cylinder" '
             f'size="{G.ZONE_R} 0.004" rgba="0.9 0.9 0.9 0.25" contype="0" conaffinity="0"/></body>')
    s.append(f'<geom name="zring" type="cylinder" pos="{G.ZONE[0]} {G.ZONE[1]} 0.004" size="{G.ZONE_R + 0.06} 0.003" '
             f'rgba="0.95 0.95 0.95 0.6" contype="0" conaffinity="0"/>')
    for k, c in enumerate(game.crates):
        s.append(f'<body name="crate{k}" mocap="true" pos="{c["pos"][0]} {c["pos"][1]} {c["h"]}">'
                 f'<geom name="crate{k}" type="box" size="{c["h"]} {c["h"]} {c["h"]}" material="crate" contype="0" conaffinity="0"/>'
                 f'<geom name="cband{k}" type="box" size="{c["h"] + 0.005} {c["h"] + 0.005} 0.04" rgba="0.35 0.25 0.15 1" contype="0" conaffinity="0"/></body>')
    for k, p in enumerate(game.packs):
        s.append(f'<body name="pack{k}" mocap="true" pos="{p[0]} {p[1]} 0.35">'
                 f'<geom name="packa{k}" type="box" size="0.17 0.05 0.05" rgba="0.2 1 0.4 1" contype="0" conaffinity="0"/>'
                 f'<geom name="packb{k}" type="box" size="0.05 0.17 0.05" rgba="0.2 1 0.4 1" contype="0" conaffinity="0"/></body>')
        s.append(f'<geom type="cylinder" pos="{p[0]} {p[1]} 0.005" size="0.32 0.003" rgba="0.2 0.9 0.4 0.35" contype="0" conaffinity="0"/>')
    for k in range(4):
        s.append(f'<body name="bar{k}" mocap="true" pos="0 0 -9"><geom name="bar{k}" type="box" size="0.1 0.1 0.45" '
                 f'rgba="0.5 0.8 1 0.5" contype="0" conaffinity="0"/></body>')
    for i in range(6):
        t, r = (0 if i < 3 else 1), G.ROLES[i % 3]
        c = TEAM[t]
        dark = c * 0.45
        body = []
        scale = {'S': 0.92, 'B': 1.0, 'G': 1.12}[r]
        br, bh = 0.2 * scale, 0.22 * scale
        body.append(f'<geom type="cylinder" pos="0 0 0.012" size="0.34 0.008" rgba="{rgba(c, 0.55)}" contype="0" conaffinity="0"/>')
        body.append(f'<geom name="torso{i}" type="capsule" fromto="0 0 {br + 0.02} 0 0 {br + bh + 0.1}" size="{br}" rgba="{rgba(c)}" contype="0" conaffinity="0"/>')
        hz = br + bh + 0.1 + br * 0.95
        body.append(f'<geom name="head{i}" type="sphere" pos="0 0 {hz}" size="{0.13 * scale}" rgba="{rgba(c * 0.8 + 0.2)}" contype="0" conaffinity="0"/>')
        body.append(f'<geom type="box" pos="{0.1 * scale} 0 {hz + 0.01}" size="0.04 0.09 0.035" rgba="0.08 0.1 0.14 1" contype="0" conaffinity="0"/>')
        gz = br + bh * 0.6 + 0.05
        if r == 'S':
            body.append(f'<geom type="capsule" fromto="0.05 -0.12 {gz} 0.62 -0.12 {gz}" size="0.032" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>')
            body.append(f'<geom type="cylinder" fromto="0.18 -0.12 {gz + 0.06} 0.34 -0.12 {gz + 0.06}" size="0.028" rgba="0.2 0.2 0.25 1" contype="0" conaffinity="0"/>')
        elif r == 'B':
            for dy in (-0.07, 0.07):
                body.append(f'<geom type="capsule" fromto="0.05 {dy} {gz} 0.42 {dy} {gz}" size="0.05" rgba="0.14 0.12 0.1 1" contype="0" conaffinity="0"/>')
            body.append(f'<geom type="box" pos="-0.12 0 {gz + 0.1}" size="0.08 0.16 0.12" rgba="{rgba(dark)}" contype="0" conaffinity="0"/>')
        else:
            body.append(f'<geom type="capsule" fromto="0.05 0.16 {gz} 0.36 0.16 {gz}" size="0.03" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>')
        s.append(f'<body name="ag{i}" mocap="true" pos="0 0 -9">' + ''.join(body) + '</body>')
        if r == 'G':
            s.append(f'<body name="sh{i}" mocap="true" pos="0 0 -9"><geom name="sh{i}" type="box" size="0.05 0.42 0.38" '
                     f'rgba="0.55 0.85 1 0.6" contype="0" conaffinity="0"/>'
                     f'<geom name="shr{i}" type="box" size="0.055 0.44 0.03" pos="0 0 0.36" rgba="{rgba(c)}" contype="0" conaffinity="0"/></body>')
    s.append('</worldbody></mujoco>')
    return '\n'.join(s)


def quat_z(th):
    return [math.cos(th / 2), 0, 0, math.sin(th / 2)]


class Painter:
    def __init__(self, game):
        self.m = mujoco.MjModel.from_xml_string(mjcf(game))
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, H, W)
        self.mid = lambda n: self.m.body(n).mocapid[0]
        self.gid = lambda n: self.m.geom(n).id
        self.ncrate = len(game.crates)
        self.fx = []        # 光・火花など（残り時間つき）
        self.ghosts = {}    # 倒された場所
        f = lambda s, b=False: ImageFont.truetype(FONTB if b else FONT, s)
        self.F = {'t': f(30, True), 'm': f(20, True), 's': f(16), 'xs': f(13), 'tag': f(14, True), 'big': f(56, True)}
        self.cam = None

    # ---------- 3D ----------
    def add(self, scn, typ, pos, size, rgba_, mat=None, emission=0.0):
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, typ, np.array(size, float), np.array(pos, float),
                            (np.eye(3) if mat is None else mat).flatten(), np.array(rgba_, np.float32))
        g.emission = emission
        scn.ngeom += 1
        return g

    def capsule(self, scn, a, b, w, rgba_, emission=0.0):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba_, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w, np.array(a, float), np.array(b, float))
        g.emission = emission
        scn.ngeom += 1

    def set_state(self, fr, nx, al):
        for i, (a, b) in enumerate(zip(fr['agents'], nx['agents'])):
            if a['alive'] and b['alive'] and np.linalg.norm(np.array(b['pos']) - a['pos']) < 1.0:
                p = np.array(a['pos']) * (1 - al) + np.array(b['pos']) * al
                th = a['face'] + G.ang(b['face'] - a['face']) * al
            else:
                p, th = np.array(a['pos']), a['face']
            mid = self.mid(f'ag{i}')
            if a['alive']:
                self.d.mocap_pos[mid] = [p[0], p[1], 0]
                self.d.mocap_quat[mid] = quat_z(th)
            else:
                self.d.mocap_pos[mid] = [0, 0, -9]
            if a['role'] == 'G':
                sm = self.mid(f'sh{i}')
                if a['alive'] and a['shield'] > 0.01:
                    if a['shield_up']:
                        off, rot, alpha = 0.42, th, 0.35 + 0.45 * a['shield']
                    else:
                        off, rot, alpha = 0.0, th + math.pi / 2, 0.5
                        p = p - 0.3 * np.array([math.cos(th + math.pi / 2), math.sin(th + math.pi / 2)])
                    self.d.mocap_pos[sm] = [p[0] + off * math.cos(th), p[1] + off * math.sin(th), 0.42]
                    self.d.mocap_quat[sm] = quat_z(rot)
                    self.m.geom_rgba[self.gid(f'sh{i}')] = [0.55, 0.85, 1.0, alpha]
                else:
                    self.d.mocap_pos[sm] = [0, 0, -9]
        for k, hp in enumerate(fr['crates']):
            mid = self.mid(f'crate{k}')
            if hp > 0:
                self.d.mocap_pos[mid][2] = 0.32
                shade = 0.45 + 0.55 * hp
                self.m.geom_rgba[self.gid(f'crate{k}')] = [0.62 * shade, 0.46 * shade, 0.28 * shade, 1]
            else:
                self.d.mocap_pos[mid][2] = -9
        for k, ok in enumerate(fr['packs']):
            mid = self.mid(f'pack{k}')
            self.d.mocap_pos[mid][2] = 0.35 + 0.05 * math.sin(fr['t'] * 3) if ok else -9
            self.d.mocap_quat[mid] = quat_z(fr['t'] * 1.5)
        for k in range(4):
            mid = self.mid(f'bar{k}')
            if k < len(fr['barriers']):
                b = fr['barriers'][k]
                r = b['rect']
                self.d.mocap_pos[mid] = [(r[0] + r[2]) / 2, (r[1] + r[3]) / 2, 0.45]
                self.m.geom_size[self.gid(f'bar{k}')] = [(r[2] - r[0]) / 2, (r[3] - r[1]) / 2, 0.45]
                c = TEAM[b['team']] * 0.5 + 0.5
                self.m.geom_rgba[self.gid(f'bar{k}')] = [c[0], c[1], c[2], 0.3 + 0.4 * b['hp']]
            else:
                self.d.mocap_pos[mid] = [0, 0, -9]
        o = fr['owner']
        zc = [0.9, 0.9, 0.9, 0.22] if o == -1 else ([1, 1, 1, 0.45] if o == 2 else list(TEAM[o]) + [0.5])
        self.m.geom_rgba[self.gid('zone')] = zc
        mujoco.mj_forward(self.m, self.d)

    def events(self, fr):
        for e in fr['events']:
            if e[0] == 'fire':
                a = fr['agents'][e[1]]
                th = a['face']
                p = np.array(a['pos']) + 0.6 * np.array([math.cos(th), math.sin(th)])
                self.fx.append({'kind': 'flash', 'pos': [p[0], p[1], 0.42], 'life': 2, 'team': a['team'],
                                'big': a['role'] == 'B'})
            elif e[0] == 'hit':
                p, kind, team = e[1], e[2], e[3]
                col = {'agent': [1, 0.25, 0.2], 'shield': [0.6, 0.9, 1], 'barrier': [0.6, 0.9, 1],
                       'crate': [0.9, 0.7, 0.4], 'wall': [0.85, 0.85, 0.8]}[kind]
                self.fx.append({'kind': 'spark', 'pos': [p[0], p[1], 0.45], 'life': 5, 'col': col,
                                'size': 0.05 if kind == 'agent' else 0.035})
            elif e[0] == 'kill':
                j, by, p = e[1], e[2], e[3]
                self.fx.append({'kind': 'burst', 'pos': [p[0], p[1], 0.4], 'life': 14, 'team': fr['agents'][j]['team']})
                self.ghosts[j] = np.array(p)
            elif e[0] == 'crate_break':
                c = self.crate_pos[e[1]]
                self.fx.append({'kind': 'debris', 'pos': [c[0], c[1], 0.3], 'life': 18})
            elif e[0] == 'spawn':
                self.ghosts.pop(e[1], None)
            elif e[0] == 'heal':
                a = fr['agents'][e[1]]
                self.fx.append({'kind': 'heal', 'pos': [a['pos'][0], a['pos'][1], 0.3], 'life': 16})

    def draw_fx(self, scn, fr):
        S = mujoco.mjtGeom
        for b in fr['bullets']:
            c = TEAM[b['team']] * 0.35 + 0.65
            w = 0.03 if b['role'] == 'S' else (0.022 if b['role'] == 'B' else 0.02)
            self.capsule(scn, [*b['trail'], 0.42], [*b['pos'], 0.42], w, [c[0], c[1], c[2], 1], emission=1.0)
        keep = []
        for f in self.fx:
            L = f['life']
            if f['kind'] == 'flash':
                c = TEAM[f['team']] * 0.3 + 0.7
                self.add(scn, S.mjGEOM_SPHERE, f['pos'], [0.13 if f['big'] else 0.09] * 3, [c[0], c[1], 0.6, 0.9], emission=1)
            elif f['kind'] == 'spark':
                self.add(scn, S.mjGEOM_SPHERE, f['pos'], [f['size'] * (1 + (5 - L) * 0.2)] * 3, f['col'] + [L / 5], emission=1)
            elif f['kind'] == 'burst':
                c = TEAM[f['team']]
                rr = 0.25 + (14 - L) * 0.06
                self.add(scn, S.mjGEOM_SPHERE, f['pos'], [rr] * 3, [1, 0.95, 0.8, 0.35 * L / 14], emission=1)
                self.add(scn, S.mjGEOM_CYLINDER, [f['pos'][0], f['pos'][1], 0.01], [rr * 1.6, 0.005, 0], [c[0], c[1], c[2], 0.5 * L / 14])
            elif f['kind'] == 'debris':
                rng = np.random.default_rng(int(f['pos'][0] * 100))
                for k in range(7):
                    off = rng.uniform(-1, 1, 2) * (0.2 + (18 - L) * 0.03)
                    z = 0.3 + 0.3 * math.sin(math.pi * (18 - L) / 18) * rng.uniform(0.5, 1)
                    self.add(scn, S.mjGEOM_BOX, [f['pos'][0] + off[0], f['pos'][1] + off[1], z], [0.07, 0.05, 0.03],
                             [0.6, 0.45, 0.28, 1])
            elif f['kind'] == 'heal':
                self.add(scn, S.mjGEOM_CYLINDER, [f['pos'][0], f['pos'][1], 0.02 + (16 - L) * 0.05], [0.4, 0.01, 0],
                         [0.3, 1, 0.5, 0.6 * L / 16], emission=1)
            f['life'] -= 1
            if f['life'] > 0:
                keep.append(f)
        self.fx = keep
        for j, p in self.ghosts.items():   # 倒された場所の印
            a = fr['agents'][j]
            if a['alive']:
                continue
            c = TEAM[a['team']]
            self.add(scn, S.mjGEOM_CYLINDER, [p[0], p[1], 0.012], [0.3, 0.006, 0], [0.5, 0.5, 0.5, 0.6])
            self.capsule(scn, [p[0] - 0.18, p[1] - 0.18, 0.03], [p[0] + 0.18, p[1] + 0.18, 0.03], 0.035, [c[0], c[1], c[2], 0.9])
            self.capsule(scn, [p[0] - 0.18, p[1] + 0.18, 0.03], [p[0] + 0.18, p[1] - 0.18, 0.03], 0.035, [c[0], c[1], c[2], 0.9])

    def project(self, p):
        cp = self.d.cam_xpos[0]
        R = self.d.cam_xmat[0].reshape(3, 3)
        rel = R.T @ (np.array(p) - cp)
        f = (H / 2) / math.tan(math.radians(self.m.cam_fovy[0]) / 2)
        if rel[2] > -0.1:
            return None
        return W / 2 + f * rel[0] / -rel[2], H / 2 - f * rel[1] / -rel[2]

    def render(self, fr, nx, al):
        self.set_state(fr, nx, al)
        self.r.update_scene(self.d, camera='cam')
        self.draw_fx(self.r.scene, fr)
        return self.r.render()

    # ---------- 画面の文字 ----------
    def hud(self, img, fr, title):
        im = Image.fromarray(img).convert('RGBA')
        ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        F = self.F
        # 頭上の名札・体力
        for i, a in enumerate(fr['agents']):
            if a['alive']:
                sp = self.project([a['pos'][0], a['pos'][1], 1.05])
                if sp is None:
                    continue
                x, y = sp
                c = TEAM_U8[a['team']]
                w = 46
                dr.rectangle([x - w / 2 - 1, y - 1, x + w / 2 + 1, y + 6], fill=(10, 10, 14, 200))
                hpc = (90, 230, 110) if a['hp'] > 0.5 else ((250, 200, 60) if a['hp'] > 0.25 else (250, 70, 60))
                dr.rectangle([x - w / 2, y, x - w / 2 + w * a['hp'], y + 5], fill=hpc + (255,))
                if a['role'] == 'G':
                    dr.rectangle([x - w / 2, y + 7, x - w / 2 + w * a['shield'], y + 10], fill=(140, 215, 255, 255))
                lab = G.NAME[a['role']] + ('（リロード）' if a['reload'] else '')
                tw = dr.textlength(lab, font=F['tag'])
                dr.text((x - tw / 2, y - 19), lab, font=F['tag'], fill=c + (255,), stroke_width=2, stroke_fill=(10, 10, 14, 255))
            else:
                p = self.ghosts.get(i)
                if p is not None:
                    sp = self.project([p[0], p[1], 0.3])
                    if sp:
                        lab = f'{a["respawn"]:.1f}'
                        tw = dr.textlength(lab, font=F['tag'])
                        dr.text((sp[0] - tw / 2, sp[1] - 26), lab, font=F['tag'], fill=(230, 230, 230, 255),
                                stroke_width=2, stroke_fill=(10, 10, 14, 255))
        # 上: ゲージ
        dr.rectangle([0, 0, W, 62], fill=(8, 10, 14, 185))
        tleft = max(0.0, G.T_MAX * G.DT - fr['t'])
        tt = f'{int(tleft // 60)}:{int(tleft % 60):02d}'
        dr.text((W / 2 - dr.textlength(tt, font=F['t']) / 2, 8), tt, font=F['t'], fill=(255, 255, 255, 255))
        for k in (0, 1):
            x0, x1 = (W / 2 - 60 - 330, W / 2 - 60) if k == 0 else (W / 2 + 60, W / 2 + 60 + 330)
            dr.rectangle([x0, 14, x1, 34], fill=(40, 42, 48, 255))
            g = fr['gauge'][k] / 100
            if k == 0:
                dr.rectangle([x1 - (x1 - x0) * g, 14, x1, 34], fill=TEAM_U8[0] + (255,))
            else:
                dr.rectangle([x0, 14, x0 + (x1 - x0) * g, 34], fill=TEAM_U8[1] + (255,))
            lab = f'{TNAME[k]} 占拠 {fr["gauge"][k]:.0f}%'
            lx = x0 if k == 0 else x1 - dr.textlength(lab, font=F['s'])
            dr.text((lx, 38), lab, font=F['s'], fill=TEAM_U8[k] + (255,))
        o = fr['owner']
        st = {-1: '中央は空き', 0: f'{TNAME[0]}が占拠中', 1: f'{TNAME[1]}が占拠中', 2: '取り合い中！'}[o]
        if fr['t'] < G.ZONE_UNLOCK:
            st = f'占拠開始まで {G.ZONE_UNLOCK - fr["t"]:.0f}'
        sc = (230, 230, 230) if o in (-1, 2) else TEAM_U8[o]
        dr.text((W / 2 - dr.textlength(st, font=F['s']) / 2, 40), st, font=F['s'], fill=sc + (255,))
        # 左右: 選手一覧
        for k in (0, 1):
            x0 = 10 if k == 0 else W - 200
            y0 = 74
            dr.rounded_rectangle([x0, y0, x0 + 190, y0 + 150], 8, fill=(8, 10, 14, 170))
            dr.text((x0 + 10, y0 + 6), f'{TNAME[k]}チーム', font=F['m'], fill=TEAM_U8[k] + (255,))
            pl = fr['plans'][k]
            lab = ('作戦: ' + bots.PLAN_JA[pl]) if pl in bots.PLAN_JA else str(pl)
            dr.text((x0 + 10, y0 + 32), lab, font=F['xs'], fill=(200, 200, 200, 255))
            for s in range(3):
                a = fr['agents'][k * 3 + s]
                y = y0 + 54 + s * 31
                dr.text((x0 + 10, y), G.NAME[a['role']], font=F['s'], fill=(240, 240, 240, 255))
                if a['alive']:
                    dr.rectangle([x0 + 52, y + 4, x0 + 132, y + 12], fill=(40, 40, 46, 255))
                    dr.rectangle([x0 + 52, y + 4, x0 + 52 + 80 * a['hp'], y + 12], fill=(90, 230, 110, 255))
                    for q in range(a['mag']):
                        filled = q < a['ammo'] and not a['reload']
                        px = x0 + 52 + q * (80 / a['mag'])
                        dr.rectangle([px, y + 16, px + 80 / a['mag'] - 2, y + 19], fill=(250, 220, 120, 255) if filled else (70, 70, 70, 255))
                else:
                    dr.text((x0 + 52, y), f'復活まで {a["respawn"]:.1f}', font=F['xs'], fill=(250, 120, 110, 255))
                dr.text((x0 + 140, y), f'{a["kills"]}/{a["deaths"]}', font=F['xs'], fill=(200, 200, 200, 255))
        # 撃破の記録
        y = 236
        for (t, by, j) in fr['feed'][-4:]:
            if fr['t'] - t * G.DT > 6:
                continue
            A, B = fr['agents'][by], fr['agents'][j]
            s1 = f'{TNAME[A["team"]]}の{G.NAME[A["role"]]}'
            s2 = f'{TNAME[B["team"]]}の{G.NAME[B["role"]]}'
            w1 = dr.textlength(s1, font=F['s'])
            w2 = dr.textlength(' が倒した ', font=F['xs'])
            w3 = dr.textlength(s2, font=F['s'])
            x = W - 14 - (w1 + w2 + w3)
            dr.rounded_rectangle([x - 8, y - 2, W - 8, y + 24], 6, fill=(8, 10, 14, 170))
            dr.text((x, y), s1, font=F['s'], fill=TEAM_U8[A['team']] + (255,))
            dr.text((x + w1, y + 3), ' が倒した ', font=F['xs'], fill=(220, 220, 220, 255))
            dr.text((x + w1 + w2, y), s2, font=F['s'], fill=TEAM_U8[B['team']] + (255,))
            y += 30
        # 下
        dr.rectangle([0, H - 30, W, H], fill=(8, 10, 14, 170))
        dr.text((14, H - 25), title + '　｜　射手=長い銃　突撃=2連の銃　盾=水色の板（上げると弾を止める）　緑の十字=回復　茶色の箱は壊れる',
                font=F['xs'], fill=(210, 210, 210, 255))
        return np.asarray(Image.alpha_composite(im, ov).convert('RGB'))


def title_card(lines, n):
    im = Image.new('RGB', (W, H), (12, 14, 18))
    dr = ImageDraw.Draw(im)
    y = H / 2 - 40 * len(lines)
    for k, (txt, sz, col) in enumerate(lines):
        f = ImageFont.truetype(FONTB, sz)
        dr.text(((W - dr.textlength(txt, font=f)) / 2, y), txt, font=f, fill=col)
        y += sz + 26
    return [np.asarray(im)] * n


def render_match(seed, pipe, idx, styles=(None, None)):
    g, frames = bots.play(seed, styles)
    p = Painter(g)
    p.crate_pos = [c['pos'] for c in g.crates]
    win = {0: '青チームの勝ち', 1: 'オレンジチームの勝ち', -1: '引き分け'}[g.winner]
    for f in title_card([(f'第 {idx} 試合', 54, (255, 255, 255)),
                         (f'青: {bots.PLAN_JA[frames[0]["plans"][0]]}　／　オレンジ: {bots.PLAN_JA[frames[0]["plans"][1]]}', 26, (200, 210, 220)),
                         ('手書きの作戦どうし（学習前の試作）', 22, (150, 160, 170))], FPS * 2):
        pipe.stdin.write(f.tobytes())
    T = len(frames) * G.DT
    nfr = int(T * FPS)
    last = -1
    for k in range(nfr):
        tau = k / FPS
        i = min(int(tau / G.DT), len(frames) - 1)
        al = tau / G.DT - i
        if i != last:
            for q in range(last + 1, i + 1):
                p.events(frames[q])
            last = i
        nx = frames[min(i + 1, len(frames) - 1)]
        img = p.render(frames[i], nx, al)
        pipe.stdin.write(np.ascontiguousarray(p.hud(img, frames[i], f'第 {idx} 試合')).tobytes())
    end = p.hud(p.render(frames[-1], frames[-1], 0), frames[-1], f'第 {idx} 試合')
    im = Image.fromarray(end)
    dr = ImageDraw.Draw(im, 'RGBA')
    dr.rectangle([0, H / 2 - 60, W, H / 2 + 60], fill=(0, 0, 0, 170))
    f = ImageFont.truetype(FONTB, 56)
    col = TEAM_U8[g.winner] if g.winner in (0, 1) else (230, 230, 230)
    dr.text(((W - dr.textlength(win, font=f)) / 2, H / 2 - 38), win, font=f, fill=col)
    for _ in range(FPS * 2):
        pipe.stdin.write(np.asarray(im).tobytes())
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--seeds', default='3')
    a = ap.parse_args()
    pipe = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '21', a.out],
                            stdin=subprocess.PIPE)
    for n, sd in enumerate(int(x) for x in a.seeds.split(',')):
        render_match(sd, pipe, n + 1)
    pipe.stdin.close()
    pipe.wait()
    print(a.out)


if __name__ == '__main__':
    main()
