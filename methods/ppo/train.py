"""自己対戦 PPO の学習（研究室 GPU 用）。

  python train.py --out run1 --n 1024 --hours 14

組分け（試合ごとに固定）:
  self  : 両チームとも学習中の自分（両側のデータを学習に使う）
  pool  : 片側が自分、もう片側は過去の自分（K 組、ときどき入れ替え）
  base  : 片側が自分、もう片側は基準ボット
1 回の判断を 2 ステップ（0.1 秒）続ける。狙いは「敵 k を先読みで狙う」などの離散の選択。
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.environ.get('ARENA_CORE', os.path.join(HERE, '..', '..'))
sys.path.insert(0, CORE)
sys.path.insert(0, HERE)

import torch  # noqa: E402

import api  # noqa: E402
import venv as V  # noqa: E402
import ppo_feat as FT  # noqa: E402
import ppo_model as M  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--out', default='run1')
p.add_argument('--n', type=int, default=1024)
p.add_argument('--T', type=int, default=32)
p.add_argument('--hours', type=float, default=14.0)
p.add_argument('--updates', type=int, default=10 ** 9)
p.add_argument('--lr', type=float, default=3e-4)
p.add_argument('--epochs', type=int, default=3)
p.add_argument('--mb', type=int, default=4)
p.add_argument('--gamma', type=float, default=0.996)
p.add_argument('--lam', type=float, default=0.95)
p.add_argument('--ent', type=float, default=0.006)
p.add_argument('--f_self', type=float, default=0.4)
p.add_argument('--f_base', type=float, default=0.3)
p.add_argument('--K', type=int, default=3)
p.add_argument('--f_spar', type=float, default=0.0)
p.add_argument('--sh_min', type=float, default=0.3)
p.add_argument('--spar_dir', default='')
p.add_argument('--resume', default='')
p.add_argument('--varbots', type=int, default=0)
p.add_argument('--mem', type=float, default=0.28)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()

dev = torch.device('cuda')
torch.cuda.set_per_process_memory_fraction(args.mem)
torch.manual_seed(args.seed)
random.seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
OUT = os.path.join(HERE, args.out)
os.makedirs(os.path.join(OUT, 'ckpt'), exist_ok=True)
LOG = open(os.path.join(OUT, 'log.txt'), 'a')


def log(*a):
    s = time.strftime('%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


g = FT.Geo(dev)
N = args.n
env = V.VecArena(N, dev, seed=args.seed)

# ---------- 組分け ----------
n_self = int(N * args.f_self)
n_base = int(N * args.f_base)
n_spar = int(N * args.f_spar)
n_pool = N - n_self - n_base - n_spar
ar = torch.arange(N, device=dev)
self_idx = ar[:n_self]
base_idx = ar[n_self:n_self + n_base]
spar_idx = ar[n_self + n_base:n_self + n_base + n_spar]
pool_idx = ar[n_self + n_base + n_spar:]
pool_groups = list(torch.chunk(pool_idx, args.K))
learner_side = torch.full((N, 2), False, device=dev)
learner_side[self_idx] = True
other = ar[n_self:]
learner_side[other, (other % 2)] = True                                   # 偶数=青、奇数=オレンジ
L = [learner_side[:, t].nonzero().flatten() for t in (0, 1)]              # 各チームで自分が動かす試合
R = len(L[0]) + len(L[1])
B = R * 3
# 相手側（自分でない側）
OPP = {t: ~learner_side[:, t] for t in (0, 1)}
base_side = [base_idx[(1 - base_idx % 2) == t] for t in (0, 1)]          # 基準ボットが動かすチーム t の試合
pool_side = [[gi[(1 - gi % 2) == t] for t in (0, 1)] for gi in pool_groups]
row_env = torch.cat([L[0], L[1]])                                          # 学習の行 → 試合
row_team = torch.cat([torch.zeros_like(L[0]), torch.ones_like(L[1])])
row_group = torch.where(row_env < n_self, 0, torch.where(row_env < n_self + n_base, 1, torch.where(row_env < n_self + n_base + n_spar, 3, 2)))
log(f'試合 {N}（self {n_self} / base {n_base} / spar {n_spar} / pool {n_pool}）  学習の行 {R}（選手 {B}）')

net = M.ActorCritic().to(dev)
opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
start_upd = 0
pool = []          # 過去の自分（CPU の state_dict）
if args.resume:
    ck = torch.load(args.resume, map_location=dev)
    net.load_state_dict(ck['net'])
    if 'opt' in ck:
        opt.load_state_dict(ck['opt'])
    start_upd = ck.get('upd', 0)
    pool = ck.get('pool', [])
    log('再開', args.resume, start_upd, 'pool', len(pool))
if not pool:
    pool.append(copy.deepcopy({k: v.cpu() for k, v in net.state_dict().items()}))
opps = [M.ActorCritic().to(dev) for _ in range(args.K)]
opp_id = [0] * args.K


def pick_opponents():
    for k in range(args.K):
        if random.random() < 0.5:
            i = random.randrange(max(0, len(pool) - 5), len(pool))
        else:
            i = random.randrange(len(pool))
        opps[k].load_state_dict(pool[i])
        opp_id[k] = i


pick_opponents()
from varbots import VarBot  # noqa: E402
bot = VarBot(N, dev, nav=g.nav)
bot_style = torch.randint(0, 4, (N,), device=dev) if args.varbots else torch.zeros(N, dtype=torch.long, device=dev)


# 配られた練習相手（黒箱。相手ごと・陣営ごとに 1 つずつ作る）
spar = []   # (名前, チーム, 試合の番号, Policy)
spar_names = []
spar_ver = ['']
spar_stats = []
spar_wr = {}   # 名前 -> [勝ち(引き分けは半分)の減衰和, 試合数の減衰和]


def build_spar():
    from load_opponent import list_opponents, load_opponent, manifest  # noqa: E402
    spar.clear()
    spar_names.clear()
    spar_ver[0] = manifest('ppo').get('updated', '')
    paths = list_opponents('ppo')
    # 優先度付き相手選び（PFSP）: 重み (1-x)^2 ＋ 下限。x は減衰つきの勝率（未対戦 0.5）
    wts = []
    for pth in paths:
        w_, n_ = spar_wr.get(os.path.basename(pth), [0.5, 1.0])
        x = w_ / max(n_, 1e-9)
        wts.append((1 - x) ** 2 + 0.05)
    tw = sum(wts)
    cnt = [max(24, int(len(spar_idx) * w / tw)) for w in wts]
    cnt[int(max(range(len(cnt)), key=lambda i: wts[i]))] += len(spar_idx) - sum(cnt)
    chunks = torch.split(spar_idx, cnt)
    log('練習相手の配分', {os.path.basename(p_)[-1]: (c, round(1 - (spar_wr.get(os.path.basename(p_), [0.5, 1])[0] / max(spar_wr.get(os.path.basename(p_), [0.5, 1])[1], 1e-9)), 2)) for p_, c in zip(paths, cnt)})
    for j, (pth, ch) in enumerate(zip(paths, chunks)):
        spar_names.append(os.path.basename(pth))
        for t in (0, 1):
            idx = ch[(1 - ch % 2) == t]
            if len(idx):
                pol = load_opponent(pth, len(idx), 'cuda')
                pol.reset(torch.ones(len(idx), dtype=torch.bool, device=dev))
                spar.append((j, t, idx, pol))
    spar_stats[:] = [[0, 0, 0] for _ in spar_names]
    log('練習相手', spar_ver[0], spar_names, [len(x[2]) for x in spar])


if n_spar:
    sys.path.insert(0, args.spar_dir)
    build_spar()


def sub(o, idx):
    return {k: (v[idx] if torch.is_tensor(v) else v) for k, v in o.items()}


def cat_obs(a, b):
    return {k: (torch.cat([a[k], b[k]]) if torch.is_tensor(a[k]) else a[k]) for k in a}


@torch.no_grad()
def priv_enemy(env, team):
    """評価役用：敵 3 人を全部見えている扱いにした enemy (n,3,16)"""
    theirs = slice(3, 6) if team == 0 else slice(0, 3)
    o = api.observe(env, team)
    e = o['enemy'].clone()
    vf = env.alive[:, theirs].float()
    epos, evel, eface = env.pos[:, theirs], env.vel[:, theirs], env.face[:, theirs]
    efm = api._mang(eface, team)
    p_ = env.p
    e[..., 0] = vf
    e[..., 6] = vf * api._mx(epos[..., 0], team) / api.MW
    e[..., 7] = vf * epos[..., 1] / api.MH
    e[..., 8] = vf * efm.cos()
    e[..., 9] = vf * efm.sin()
    e[..., 10] = vf * api._mvx(evel[..., 0], team) / 3
    e[..., 11] = vf * evel[..., 1] / 3
    e[..., 12] = vf * env.hp[:, theirs].clamp(min=0) / p_['hp'][theirs]
    e[..., 13] = vf * env.shield[:, theirs] / api.ROLE['G']['shield']
    e[..., 14] = vf * env.shield_up[:, theirs].float()
    e[..., 15] = vf * (env.reload_t[:, theirs] > 0).float()
    return o, e


def flat(f):
    """(n,3,...) → (n*3,...)"""
    return {k: v.reshape(-1, *v.shape[2:]) for k, v in f.items()}


ROLE_ROW = torch.arange(3, device=dev).repeat(R)                           # 行×3 → 役


def empty_act(n):
    z = torch.zeros(n, 3, device=dev)
    zb = torch.zeros(n, 3, dtype=torch.bool, device=dev)
    return {'move': torch.zeros(n, 3, 2, device=dev), 'aim': z.clone(), 'fire': zb.clone(), 'ability': zb.clone(),
            'shield': zb.clone(), 'reload': zb.clone(), 'dash_dir': torch.zeros(n, 3, 2, device=dev)}


def put(dst, idx, src):
    for k in dst:
        if k in src:
            dst[k][idx] = src[k].to(dst[k].dtype)
        elif k == 'dash_dir':
            mv = src['move']
            dst[k][idx] = mv


h_pi = torch.zeros(B, M.H, device=dev)
h_v = torch.zeros(B, M.H, device=dev)
h_opp = [torch.zeros(N * 3, M.H, device=dev) for _ in range(args.K)]
prev_done = torch.zeros(B, dtype=torch.bool, device=dev)
stats = {'win': [0, 0, 0, 0], 'loss': [0, 0, 0, 0], 'draw': [0, 0, 0, 0]}   # 組 0=self,1=base,2=pool


def shaping(upd):
    return max(args.sh_min, 1.0 - upd / 3000)


def zone_bonus(upd):
    return max(0.0, 1.0 - upd / 1000)


@torch.no_grad()
def rollout(upd):
    global h_pi, h_v, prev_done
    T = args.T
    buf = {'f': [], 'act': [], 'logp': [], 'val': [], 'rew': [], 'done': [], 'start': [], 'aim_ok': []}
    h0p, h0v = h_pi.clone(), h_v.clone()
    sh, zb = shaping(upd), zone_bonus(upd)
    for t in range(T):
        o0, e0 = priv_enemy(env, 0)
        o1, e1 = priv_enemy(env, 1)
        obs = (o0, o1)
        oL = cat_obs(sub(o0, L[0]), sub(o1, L[1]))
        fa = [FT.build(o0, g, priv_enemy=e0), FT.build(o1, g, priv_enemy=e1)]
        f = {k: torch.cat([fa[0][0][k][L[0]], fa[1][0][k][L[1]]]) for k in fa[0][0]}
        aux = {k: torch.cat([fa[0][1][k][L[0]], fa[1][1][k][L[1]]]) for k in fa[0][1]}
        ff = flat(f)
        fv = dict(ff)
        fv['enemy'] = ff['enemy_v']
        start = prev_done.clone()
        h_pi = torch.where(start[:, None], 0.0, h_pi)
        h_v = torch.where(start[:, None], 0.0, h_v)
        logits, h_pi = net.pi_step(ff, h_pi)
        val, h_v = net.v_step(fv, h_v)
        aim_ok = aux['aim_ok'].reshape(B, -1)
        a, lp = M.sample(logits, aim_ok, ROLE_ROW)
        dec = FT.decode(a.view(R, 3, 6), aux, g)
        acts = [empty_act(N), empty_act(N)]
        nl0 = len(L[0])
        put(acts[0], L[0], {k: v[:nl0] for k, v in dec.items()})
        put(acts[1], L[1], {k: v[nl0:] for k, v in dec.items()})
        # 過去の自分（チームをまたいで 1 回で）
        for k in range(args.K):
            i0, i1 = pool_side[k]
            if len(i0) + len(i1) == 0:
                continue
            fo = {kk: torch.cat([fa[0][0][kk][i0], fa[1][0][kk][i1]]) for kk in fa[0][0] if kk != 'enemy_v'}
            ao = {kk: torch.cat([fa[0][1][kk][i0], fa[1][1][kk][i1]]) for kk in fa[0][1]}
            idx = torch.cat([i0, i1])
            rows = (idx[:, None] * 3 + torch.arange(3, device=dev)).reshape(-1)
            lo, hn = opps[k].pi_step(flat(fo), h_opp[k][rows])
            h_opp[k][rows] = hn
            ac, _ = M.sample(lo, ao['aim_ok'].reshape(-1, FT.N_AIM), torch.arange(3, device=dev).repeat(len(idx)))
            dk_ = FT.decode(ac.view(-1, 3, 6), ao, g)
            put(acts[0], i0, {kk: v[:len(i0)] for kk, v in dk_.items()})
            put(acts[1], i1, {kk: v[len(i0):] for kk, v in dk_.items()})
        rew = torch.zeros(R, 3, device=dev)
        done = torch.zeros(N, dtype=torch.bool, device=dev)
        winner = torch.full((N,), -2, dtype=torch.long, device=dev)
        for k_sub in range(2):
            if k_sub == 1:
                o0 = api.observe(env, 0)
                o1 = api.observe(env, 1)
                obs = (o0, o1)
            for tm in (0, 1):
                idx = base_side[tm]
                if len(idx):
                    put(acts[tm], idx, bot.act(sub(obs[tm], idx), bot_style[idx]))
            for j, tm, idx, pol in spar:
                put(acts[tm], idx, pol.act(sub(obs[tm], idx)))
            act_env = api.merge(api.to_env_actions(acts[0], 0, N, dev), api.to_env_actions(acts[1], 1, N, dev), env)
            live = ~done
            info = env.step(act_env, auto_reset=False)
            # 報酬（学習の行ごと）
            lv = live[row_env].float()
            dg = info['d_gauge'][row_env]
            own_g = torch.where(row_team == 0, dg[:, 0], dg[:, 1])
            opp_g = torch.where(row_team == 0, dg[:, 1], dg[:, 0])
            dk = info['d_kills'][row_env].view(R, 2, 3)
            dd = info['d_deaths'][row_env].view(R, 2, 3)
            dm = info['dmg'][row_env].view(R, 2, 3)
            mine = row_team[:, None].expand(R, 3)
            sel = lambda x, tm: torch.where((tm == 0)[:, None], x[:, 0], x[:, 1])  # noqa: E731
            my_k, my_d, my_dm = sel(dk, row_team), sel(dd, row_team), sel(dm, row_team)
            op_d = sel(dd, 1 - row_team)
            r = (own_g - opp_g)[:, None] / 100 * 1.0
            r = r + sh * 0.15 * (op_d.sum(1, keepdim=True) - my_d.sum(1, keepdim=True))
            r = r + sh * (0.003 * my_dm - 0.05 * my_d)
            # 部屋にいる（占拠が始まってから、最初のうちだけ）
            sp = oL['self'][..., :2] * g.scale
            inz = ((sp - g.zone).norm(dim=-1) < 1.0) & (oL['self'][..., 7] > 0.5) & (oL['glob'][:, 7:8] > 0.5)
            r = r + zb * 0.01 * inz.float()
            nd = info['newly_done'] & live
            w = info['winner']
            win = torch.where(w[row_env] == row_team, 1.0, torch.where(w[row_env] == 1 - row_team, -1.0, 0.0))
            r = r + 2.0 * (nd[row_env].float() * win)[:, None]
            rew += r * lv[:, None]
            winner = torch.where(nd, w, winner)
            done |= nd
            del mine
        # 終わった試合の集計と再開
        if done.any():
            di = done.nonzero().flatten()
            for j, tm, idx, pol in spar:
                dm_ = done[idx]
                if dm_.any():
                    wr_ = winner[idx[dm_]]
                    spar_stats[j][0] += int((wr_ == 1 - tm).sum())
                    spar_stats[j][1] += int((wr_ == tm).sum())
                    spar_stats[j][2] += int((wr_ == -1).sum())
                    pol.reset(dm_)
            for gi_, gname in enumerate(('self', 'base', 'pool', 'spar')):
                m = done[row_env] & (row_group == gi_)
                if m.any():
                    wr = winner[row_env[m]]
                    tr = row_team[m]
                    stats['win'][gi_] += int((wr == tr).sum())
                    stats['loss'][gi_] += int((wr == 1 - tr).sum())
                    stats['draw'][gi_] += int((wr == -1).sum())
            env.reset(di)
            dm3 = done.repeat_interleave(3)
            for k in range(args.K):
                h_opp[k] = torch.where(dm3[:, None], 0.0, h_opp[k])
        rdone = done[row_env].repeat_interleave(3)
        buf['f'].append({k: v for k, v in fv.items() if k != 'enemy_v'} | {'enemy_p': ff['enemy']})
        buf['act'].append(a)
        buf['logp'].append(lp)
        buf['val'].append(val)
        buf['rew'].append(rew.reshape(-1))
        buf['done'].append(rdone)
        buf['start'].append(start)
        buf['aim_ok'].append(aim_ok)
        prev_done = rdone
    # 最後の価値
    o0, e0 = priv_enemy(env, 0)
    o1, e1 = priv_enemy(env, 1)
    fa = [FT.build(o0, g, priv_enemy=e0), FT.build(o1, g, priv_enemy=e1)]
    f = {k: torch.cat([fa[0][0][k][L[0]], fa[1][0][k][L[1]]]) for k in fa[0][0]}
    ff = flat(f)
    fv = dict(ff)
    fv['enemy'] = ff['enemy_v']
    hv = torch.where(prev_done[:, None], 0.0, h_v)
    last_v, _ = net.v_step(fv, hv)
    last_v = torch.where(prev_done, 0.0, last_v)
    buf['last_self'] = ff['self']
    return buf, h0p, h0v, last_v


def stack_f(fs):
    return {k: torch.stack([f[k] for f in fs]) for k in fs[0]}


def train(buf, h0p, h0v, last_v, upd):
    T = args.T
    F = stack_f(buf['f'])                                   # (T,B,...)
    act = torch.stack(buf['act'])
    old_lp = torch.stack(buf['logp'])
    val = torch.stack(buf['val'])
    rew = torch.stack(buf['rew'])
    done = torch.stack(buf['done']).float()
    start = torch.stack(buf['start'])
    aim_ok = torch.stack(buf['aim_ok'])
    # 道のりの報酬（部屋までの道のりが縮むと得。生きている間だけ）
    S = torch.cat([F['self'], buf['last_self'][None]])           # (T+1,B,F)
    phi = -(S[..., 38] * 10)
    alive = S[..., 7]
    c = 0.1 * zone_bonus(upd) + 0.02
    rew = rew + c * (args.gamma * phi[1:] - phi[:-1]) * alive[1:] * alive[:-1] * (1 - done)
    # GAE
    adv = torch.zeros_like(rew)
    gae = torch.zeros(B, device=dev)
    nv = last_v
    for t in reversed(range(T)):
        nd = 1 - done[t]
        delta = rew[t] + args.gamma * nv * nd - val[t]
        gae = delta + args.gamma * args.lam * nd * gae
        adv[t] = gae
        nv = val[t]
    ret = adv + val
    # 正規化の更新（方策側は見える版、評価役は全部見える版）
    fp_all = {k: v.reshape(T * B, *v.shape[2:]) for k, v in F.items()}
    fpp = dict(fp_all)
    fpp['enemy'] = fp_all['enemy_p']
    net.update_norms(fpp, fp_all)
    perm = torch.randperm(B, device=dev)
    mbs = torch.chunk(perm, args.mb)
    st = {'pl': 0, 'vl': 0, 'ent': 0, 'kl': 0, 'cf': 0}
    cnt = 0
    for ep in range(args.epochs):
        for mb in mbs:
            nb = len(mb)
            fm = {k: v[:, mb].reshape(T * nb, *v.shape[2:]) for k, v in F.items()}
            fpm = dict(fm)
            fpm['enemy'] = fm['enemy_p']
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ep_ = net.pi_enc(fpm).float().view(T, nb, -1)
                ev_ = net.v_enc(fm).float().view(T, nb, -1)
            hp, hv = h0p[mb], h0v[mb]
            outs_p, outs_v = [], []
            for t in range(T):
                s = start[t, mb][:, None]
                hp = torch.where(s, 0.0, hp)
                hv = torch.where(s, 0.0, hv)
                hp = net.pi_rnn(ep_[t], hp)
                hv = net.v_rnn(ev_[t], hv)
                outs_p.append(hp)
                outs_v.append(hv)
            HP = torch.stack(outs_p).view(T * nb, -1)
            HV = torch.stack(outs_v).view(T * nb, -1)
            logits = net.pi_head(HP)
            v = net.v_head(HV)[:, 0]
            role = (mb % 3).repeat(T)
            lp, ent = M.logp_ent(logits, aim_ok[:, mb].reshape(T * nb, -1), role, act[:, mb].reshape(T * nb, -1))
            olp = old_lp[:, mb].reshape(-1)
            a_ = adv[:, mb].reshape(-1)
            a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
            ratio = (lp - olp).exp()
            pl = -torch.min(ratio * a_, ratio.clamp(1 - 0.2, 1 + 0.2) * a_).mean()
            r_ = ret[:, mb].reshape(-1)
            vo = val[:, mb].reshape(-1)
            vc = vo + (v - vo).clamp(-0.2, 0.2)
            vl = 0.5 * torch.max((v - r_) ** 2, (vc - r_) ** 2).mean()
            loss = pl + 0.5 * vl - args.ent * ent.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                st['pl'] += pl.item()
                st['vl'] += vl.item()
                st['ent'] += ent.mean().item()
                st['kl'] += (olp - lp).mean().item()
                st['cf'] += ((ratio - 1).abs() > 0.2).float().mean().item()
            cnt += 1
    return {k: v / cnt for k, v in st.items()}, rew.sum().item() / B


def save(path, upd):
    torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'upd': upd, 'pool': pool}, path)


t_start = time.time()
upd = start_upd
total_steps = 0
while upd < start_upd + args.updates and time.time() - t_start < args.hours * 3600:
    t0 = time.time()
    buf, h0p, h0v, last_v = rollout(upd)
    t1 = time.time()
    st, rsum = train(buf, h0p, h0v, last_v, upd)
    t2 = time.time()
    upd += 1
    total_steps += args.T * 2 * N
    if upd % 5 == 0:
        wr = []
        for i in range(4):
            tot = stats['win'][i] + stats['loss'][i] + stats['draw'][i]
            wr.append(f"{stats['win'][i]}/{stats['loss'][i]}/{stats['draw'][i]}")
        log(f'upd {upd} 試合手数 {total_steps / 1e6:.1f}M  集め {t1 - t0:.1f}s 学習 {t2 - t1:.1f}s  '
            f'pl {st["pl"]:.3f} vl {st["vl"]:.3f} ent {st["ent"]:.2f} kl {st["kl"]:.4f} cf {st["cf"]:.2f} '
            f'r/選手 {rsum:.3f}  勝/負/分 self {wr[0]} base {wr[1]} pool {wr[2]} spar {wr[3]}  相手 {opp_id}')
        if spar:
            log('  練習相手 勝/負/分 ' + '  '.join(f'{nm[-1]} {a}/{b}/{c}' for nm, (a, b, c) in zip(spar_names, spar_stats)))
            for nm, x in zip(spar_names, spar_stats):
                cur = spar_wr.get(nm, [0.5, 1.0])
                spar_wr[nm] = [cur[0] * 0.7 + x[0] + 0.5 * x[2], cur[1] * 0.7 + x[0] + x[1] + x[2]]
                x[:] = [0, 0, 0]
        for k in stats:
            stats[k] = [0, 0, 0, 0]
    if upd % 20 == 0:
        pool.append(copy.deepcopy({k: v.cpu() for k, v in net.state_dict().items()}))
        pick_opponents()
    if spar and upd % 5 == 0 and upd % 10 == 0:
        from load_opponent import manifest  # noqa: E402
        try:
            if upd % 20 == 0 or manifest('ppo').get('updated', '') != spar_ver[0]:
                build_spar()
                env.reset(spar_idx)
                prev_done = prev_done | (row_group == 3).repeat_interleave(3)
        except Exception as ex:  # 配り替えの最中など
            log('練習相手の読み直し失敗', ex)
    if upd % 50 == 0:
        save(os.path.join(OUT, 'ckpt', f'u{upd:05d}.pt'), upd)
        save(os.path.join(OUT, 'last.pt'), upd)
save(os.path.join(OUT, 'last.pt'), upd)
log('終了', upd)
