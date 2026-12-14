"""集団学習（Population Based Training, FTW 方式）で光弾アリーナの選手を作る。

  K 個体を同時に PPO で学習。相手は 集団の他の個体 / 過去の強い個体 / 基準ボット。
  試合の勝敗で Elo を付け、一定期間ごとに下位の個体は上位の個体の重み・学習設定・報酬の重みを写して少し変える。
  報酬 = 勝ち負け・ゲージ差・撃破・倒され・与えた傷・受けた傷・占拠中 の重み付き和（重みは個体ごとに進化）

  python train_pbt.py --core ~/arena/core --out runs/r1 --hours 16
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument('--core', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
ap.add_argument('--out', default='runs/test')
ap.add_argument('--K', type=int, default=12)
ap.add_argument('--N', type=int, default=4096)
ap.add_argument('--T', type=int, default=64)
ap.add_argument('--rep', type=int, default=2)
ap.add_argument('--R', type=int, default=19, help='1 期間（対戦の組み直し）あたりのロールアウト数')
ap.add_argument('--L', type=int, default=8, help='過去の個体の置き場の数')
ap.add_argument('--hours', type=float, default=1.0)
ap.add_argument('--periods', type=int, default=0)
ap.add_argument('--mem', type=float, default=0.29)
ap.add_argument('--resume', default='')
ap.add_argument('--init', default='', help='真似で作った出発点の重み（1 個体ぶん）')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--frac', default='0.5,0.25,0.25', help='集団どうし, 基準ボット, 過去の個体 の割合')
ap.add_argument('--epochs', type=int, default=3)
ap.add_argument('--mb', type=int, default=4)
ap.add_argument('--spar', default='', help='練習相手の置き場（sparring のフォルダ）。指定すると基準ボットの席を相手A〜Gに回す')
ap.add_argument('--spar_me', default='pbt')
args = ap.parse_args()

sys.path.insert(0, os.path.abspath(args.core))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import api  # noqa
import venv as V  # noqa
import game as G  # noqa
from pbt_feat import Feat, head_mask, F_TOTAL  # noqa
import pbt_net as PN  # noqa

dev = torch.device('cuda')
if args.mem < 1:
    torch.cuda.set_per_process_memory_fraction(args.mem)
torch.manual_seed(args.seed)
random.seed(args.seed)
os.makedirs(args.out, exist_ok=True)
LOG = open(os.path.join(args.out, 'log.txt'), 'a', encoding='utf-8')


def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


K, N, T, REP, L = args.K, args.N, args.T, args.rep, args.L
nav = api.Nav('cuda')
feat = Feat('cuda', nav)
HM = head_mask(dev)
base = api.BaselineBot(1, 'cuda', nav=nav)

# ---------------- 個体の設定（進化する） ----------------
RW_KEYS = ['win', 'gauge', 'kill', 'death', 'dmg', 'hurt', 'zone']
HP_RANGE = {'lr': (1e-4, 6e-4, 'log'), 'ent': (0.002, 0.02, 'log'), 'gamma': (0.99, 0.998, 'lin'),
            'win': (0.5, 2.0, 'lin'), 'gauge': (0.3, 2.0, 'lin'), 'kill': (0.0, 0.3, 'lin'), 'death': (0.0, 0.3, 'lin'),
            'dmg': (0.0, 0.3, 'lin'), 'hurt': (0.0, 0.2, 'lin'), 'zone': (0.0, 0.1, 'lin')}


def rand_hp():
    h = {}
    for k, (lo, hi, kind) in HP_RANGE.items():
        h[k] = math.exp(random.uniform(math.log(lo), math.log(hi))) if kind == 'log' else random.uniform(lo, hi)
    return h


def perturb(h):
    h = dict(h)
    for k, (lo, hi, kind) in HP_RANGE.items():
        if random.random() < 0.1 and kind == 'lin':
            h[k] = random.uniform(lo, hi)
        elif k == 'gamma':
            h[k] = min(0.999, max(0.98, 1 - (1 - h[k]) * random.choice([0.8, 1.25])))
        else:
            h[k] = h[k] * random.choice([0.8, 1.25])
            if kind == 'lin' and lo == 0.0 and h[k] < 0.005:
                h[k] = random.uniform(0.0, 0.03)
    return h


# ---------------- 状態 ----------------
params = PN.init_params(K, dev)
adam_m = {k: torch.zeros_like(v) for k, v in params.items()}
adam_v = {k: torch.zeros_like(v) for k, v in params.items()}
adam_t = torch.zeros(K, device=dev)
if args.init:
    ini = torch.load(args.init, map_location=dev)['params']
    params = {k: ini[k].to(dev).float().repeat(K, *[1] * (ini[k].dim() - 1)).contiguous() for k in params}
hps = [rand_hp() for _ in range(K)]
elo = [800.0] * K
age = [0] * K                     # 最後に写されてからの期間数
lineage = [f'm{k}' for k in range(K)]
ret_var = torch.ones(K, device=dev)
ret_acc = torch.zeros(K, 1, device=dev)   # 正規化用の割引累積（座席ごとに持つと重いので個体ごと近似）
snap = {k: v[:1].clone().repeat(L, *[1] * (v.dim() - 1)) for k, v in params.items()}
snap_elo = [800.0] * L
snap_name = ['init'] * L
snap_ptr = 0
BASE_ELO = 1000.0
period = 0
total_steps = 0
if args.resume:
    ck = torch.load(args.resume, map_location=dev)
    params, adam_m, adam_v, adam_t = ck['params'], ck['adam_m'], ck['adam_v'], ck['adam_t']
    hps, elo, age, lineage, ret_var = ck['hps'], ck['elo'], ck['age'], ck['lineage'], ck['ret_var']
    snap, snap_elo, snap_name, snap_ptr = ck['snap'], ck['snap_elo'], ck['snap_name'], ck['snap_ptr']
    period, total_steps = ck['period'], ck['total_steps']
    log('再開', args.resume, 'period', period)

fpp, fpb, fps = [float(x) for x in args.frac.split(',')]
Npp = int(N * fpp) // 2 * 2
Npb = int(N * fpb)
Nps = N - Npp - Npb
S = (2 * Npp + Npb + Nps) // K
assert S * K == 2 * Npp + Npb + Nps, '座席数が K で割り切れない'
log(f'K={K} N={N} 座席/個体={S} 集団戦={Npp} 基準={Npb} 過去={Nps}')

# ---------------- 練習相手（黒箱。api.play と同じく observe の結果だけを渡す） ----------------
SPAR = []          # [(名前, Policy)]
spar_elo = {}
spar_stamp = None
G_SP = 0
if args.spar:
    sys.path.insert(0, os.path.abspath(args.spar))
    import load_opponent as LO  # noqa


def load_spar():
    global SPAR, spar_stamp, G_SP
    try:
        man = LO.manifest(args.spar_me)
        stamp = man.get('updated')
        if stamp == spar_stamp:
            return
        paths = LO.list_opponents(args.spar_me)
        G_SP = Npb // max(1, len(paths))
        new = []
        for p_ in paths:
            nm = os.path.basename(p_)
            try:
                new.append((nm, LO.load_opponent(p_, G_SP, 'cuda')))
            except Exception as e:  # noqa
                log('  練習相手の読み込み失敗', nm, repr(e)[:200])
        if new:
            SPAR = new
            G_SP = G_SP if new else 0
            spar_stamp = stamp
            for nm, _ in SPAR:
                spar_elo.setdefault(nm, 1400.0)
            log('  練習相手を読み込み', stamp, [nm for nm, _ in SPAR], '1 相手あたり', G_SP, '試合')
        torch.cuda.empty_cache()
    except Exception as e:  # noqa
        log('  練習相手の確認に失敗', repr(e)[:200])


def make_matchups():
    """seat = side*N + env。返り値: 学習席 (K,S)、過去個体の席と番号、基準の席、各試合の (青の id, 橙の id)"""
    learn = []
    env_ids = list(range(N))
    random.shuffle(env_ids)
    pp, pb, ps = env_ids[:Npp], env_ids[Npp:Npp + Npb], env_ids[Npp + Npb:]
    owner = [[-1, -1] for _ in range(N)]
    for e in pp:
        learn += [e, N + e]
    base_seats, snap_seats = [], []
    spar_groups = []
    if SPAR:
        for j in range(len(SPAR)):
            es = pb[j * G_SP:(j + 1) * G_SP]
            side = random.randint(0, 1)
            for e in es:
                learn.append(side * N + e)
                owner[e][1 - side] = K + 1 + L + j
            spar_groups.append((1 - side, torch.tensor(es, device=dev, dtype=torch.long)))
        pb = pb[len(SPAR) * G_SP:]
    for e in pb:
        side = random.randint(0, 1)
        learn.append(side * N + e)
        base_seats.append((1 - side) * N + e)
        owner[e][1 - side] = K
    snap_ids = []
    for i, e in enumerate(ps):
        side = random.randint(0, 1)
        learn.append(side * N + e)
        snap_seats.append((1 - side) * N + e)
        j = i % L
        snap_ids.append(j)
        owner[e][1 - side] = K + 1 + j
    random.shuffle(learn)
    lt = torch.tensor(learn, device=dev).reshape(K, S)
    for k in range(K):
        for sidx in lt[k].tolist():
            owner[sidx % N][sidx // N] = k
    # 過去個体は番号ごとに同じ数の席にまとめる
    order = sorted(range(len(snap_seats)), key=lambda i: snap_ids[i])
    snap_seats = [snap_seats[i] for i in order]
    S2 = len(snap_seats) // L
    st = torch.tensor(snap_seats[:S2 * L], device=dev).reshape(L, S2)
    extra = snap_seats[S2 * L:]
    return lt, st, extra, torch.tensor(base_seats, device=dev, dtype=torch.long), torch.tensor(owner, device=dev), spar_groups


def cat_obs(o0, o1):
    return {k: torch.cat([o0[k], o1[k]], 0) for k in o0 if k != 'team'}


def sub_obs(o, idx):
    return {k: v[idx] for k, v in o.items()}


def seat_rewards(info, env):
    """座席ごとの報酬の部品 (2N,7): 勝ち, ゲージ差, 撃破, 倒され, 与えた傷, 受けた傷, 占拠中"""
    dg = info['d_gauge'] / 100
    kl, dt, dm = info['d_kills'], info['d_deaths'], info['dmg'] / 100
    out = []
    for team in (0, 1):
        own, opp = slice(0, 3) if team == 0 else slice(3, 6), slice(3, 6) if team == 0 else slice(0, 3)
        nd = info['newly_done']
        w = info['winner']
        win = nd.float() * ((w == team).float() - (w == 1 - team).float())
        out.append(torch.stack([win, dg[:, team] - dg[:, 1 - team], kl[:, own].sum(1), -dt[:, own].sum(1),
                                dm[:, own].sum(1), -dm[:, opp].sum(1), (env.owner == team).float() * G.DT], -1))
    return torch.cat(out, 0)


def elo_update(results):
    """results: list of (id_a, id_b, score_a)"""
    def get(i):
        if i > K + L:
            return spar_elo[SPAR[i - K - 1 - L][0]]
        return elo[i] if i < K else (BASE_ELO if i == K else snap_elo[i - K - 1])
    delta, cnt = {}, {}
    kf = 64.0      # 1 期間でまとめて: 平均の (結果 - 予想) × kf
    for a, b, s in results:
        if a == b:
            continue
        ea = 1 / (1 + 10 ** ((get(b) - get(a)) / 400))
        delta[a] = delta.get(a, 0) + (s - ea)
        delta[b] = delta.get(b, 0) - (s - ea)
        cnt[a] = cnt.get(a, 0) + 1
        cnt[b] = cnt.get(b, 0) + 1
    for i, d in delta.items():
        d = kf * d / cnt[i]
        if i < K:
            elo[i] += d
        elif i > K + L:
            spar_elo[SPAR[i - K - 1 - L][0]] += d
        elif i > K:
            snap_elo[i - K - 1] += d


def adam_step(grads, lr):
    global adam_t
    adam_t = adam_t + 1
    b1, b2 = 0.9, 0.999
    # 個体ごとの勾配の大きさで切る
    gn = torch.zeros(K, device=dev)
    for k, g in grads.items():
        gn += g.reshape(K, -1).pow(2).sum(1)
    gn = gn.sqrt()
    clip = (0.5 / (gn + 1e-6)).clamp(max=1.0)
    for k, g in grads.items():
        sh = (K,) + (1,) * (g.dim() - 1)
        g = g * clip.view(sh)
        adam_m[k].mul_(b1).add_(g, alpha=1 - b1)
        adam_v[k].mul_(b2).addcmul_(g, g, value=1 - b2)
        mh = adam_m[k] / (1 - b1 ** adam_t).view(sh)
        vh = adam_v[k] / (1 - b2 ** adam_t).view(sh)
        params[k].data.sub_(lr.view(sh) * mh / (vh.sqrt() + 1e-5))
    return gn


def save(path):
    torch.save({'params': params, 'adam_m': adam_m, 'adam_v': adam_v, 'adam_t': adam_t, 'hps': hps, 'elo': elo, 'age': age,
                'lineage': lineage, 'ret_var': ret_var, 'snap': snap, 'snap_elo': snap_elo, 'snap_name': snap_name,
                'snap_ptr': snap_ptr, 'period': period, 'total_steps': total_steps}, path + '.tmp')
    os.replace(path + '.tmp', path)


def export_member(k, path, info):
    torch.save({'params': {n: v[k:k + 1].detach().clone().cpu() for n, v in params.items()}, 'info': info}, path)


# ---------------- 学習ループ ----------------
t_start = time.time()
env = V.VecArena(N, 'cuda', seed=args.seed + period * 7919)
while True:
    if args.hours and time.time() - t_start > args.hours * 3600:
        break
    if args.periods and period >= args.periods:
        break
    tp0 = time.time()
    if args.spar:
        load_spar()
    lt, st, extra, bseats, owner, sgroups = make_matchups()
    for (nm_, pol_), (sd_, es_) in zip(SPAR, sgroups):
        pol_.reset(torch.ones(len(es_), dtype=torch.bool, device=dev))
    S2 = st.shape[1]
    env.reset()
    hold = torch.zeros(2 * N, 3, 7, dtype=torch.long, device=dev)
    gam = torch.tensor([h['gamma'] for h in hps], device=dev)
    lr = torch.tensor([h['lr'] for h in hps], device=dev)
    entc = torch.tensor([h['ent'] for h in hps], device=dev)
    rw = torch.tensor([[h[k] for k in RW_KEYS] for h in hps], device=dev)     # (K,7)
    stats = {'win': torch.zeros(K, device=dev), 'games_b': torch.zeros(K, device=dev), 'win_b': torch.zeros(K, device=dev),
             'games': torch.zeros(K, device=dev), 'kills': torch.zeros(K, device=dev)}
    results = []
    sel_seats = lt.reshape(-1)
    learn_mask = torch.zeros(2 * N, dtype=torch.bool, device=dev)
    learn_mask[sel_seats] = True
    seat_member = torch.full((2 * N,), -1, dtype=torch.long, device=dev)
    seat_member[sel_seats] = torch.arange(K, device=dev).repeat_interleave(S)
    ext_seats = torch.tensor(extra, device=dev, dtype=torch.long)
    for r in range(args.R):
        bufX = torch.zeros(T, K, S, 3, F_TOTAL, device=dev, dtype=torch.float16)
        bufA = torch.zeros(T, K, S, 3, 7, device=dev, dtype=torch.long)
        bufLP = torch.zeros(T, K, S, 3, device=dev)
        bufV = torch.zeros(T, K, S, 3, device=dev)
        bufR = torch.zeros(T, K, S, device=dev)
        bufD = torch.zeros(T, K, S, device=dev)
        for t in range(T):
            o = cat_obs(api.observe(env, 0), api.observe(env, 1))
            c = feat.prep(o)
            with torch.no_grad():
                x_all = feat.features(o, c)
                xl = x_all[lt]                                          # (K,S,3,F)
                lg, v = PN.forward(params, xl)
                a = PN.sample(lg)
                lp, _ = PN.logp_ent(lg, a, HM)
                hold[lt] = a
                xs = x_all[st]
                lgs, _ = PN.forward(snap, xs, value=False)
                hold[st] = PN.sample(lgs)
                if len(extra):
                    hold[ext_seats] = PN.sample(PN.forward({k_: v_[:1] for k_, v_ in snap.items()}, x_all[ext_seats][None], value=False)[0])[0]
            bufX[t], bufA[t], bufLP[t], bufV[t] = xl.half(), a, lp, v
            rsum = torch.zeros(2 * N, 7, device=dev)
            dflag = torch.zeros(2 * N, dtype=torch.bool, device=dev)
            for rep in range(REP):
                if rep > 0 or sgroups:
                    oo = (api.observe(env, 0), api.observe(env, 1))
                    o = cat_obs(*oo)
                    c = feat.prep(o)
                act = feat.decode(o, c, hold)
                if len(bseats):
                    ba = base.act(sub_obs(o, bseats))
                    for k_ in ('move', 'aim', 'fire', 'ability', 'shield', 'reload'):
                        act[k_] = act[k_].clone()
                        act[k_][bseats] = ba[k_].to(act[k_].dtype)
                a0 = api.to_env_actions({k_: v_[:N] for k_, v_ in act.items()}, 0, N, dev)
                a1 = api.to_env_actions({k_: v_[N:] for k_, v_ in act.items()}, 1, N, dev)
                for (nm_, pol_), (sd_, es_) in zip(SPAR, sgroups):
                    with torch.no_grad():
                        ob_ = {k_: (v_[es_] if torch.is_tensor(v_) and v_.dim() > 0 and v_.shape[0] == N else v_) for k_, v_ in oo[sd_].items()}
                        ea_ = api.to_env_actions(pol_.act(ob_), sd_, len(es_), dev)
                    tgt_ = a0 if sd_ == 0 else a1
                    if 'dash_dir' in ea_ and 'dash_dir' not in tgt_:
                        mv_ = tgt_['move']
                        n_ = mv_.norm(dim=-1, keepdim=True)
                        sl_ = slice(0, 3) if sd_ == 0 else slice(3, 6)
                        fv_ = torch.stack([env.face[:, sl_].cos(), env.face[:, sl_].sin()], -1)
                        tgt_['dash_dir'] = torch.where(n_ > 0.2, mv_ / n_.clamp(min=1e-9), fv_)
                    for k_ in list(tgt_.keys()):
                        if k_ in ea_:
                            tgt_[k_] = tgt_[k_].clone()
                            tgt_[k_][es_] = ea_[k_].to(tgt_[k_].dtype)
                info = env.step(api.merge(a0, a1, env), auto_reset=True)
                total_steps += N
                rsum += seat_rewards(info, env)
                nd = info['newly_done']
                dflag |= torch.cat([nd, nd])
                for (nm_, pol_), (sd_, es_) in zip(SPAR, sgroups):
                    m_ = nd[es_]
                    if m_.any():
                        pol_.reset(m_)
                if nd.any():
                    idx = nd.nonzero().flatten()
                    w = info['winner'][idx]
                    ob, oo = owner[idx, 0], owner[idx, 1]
                    sb = torch.where(w == 0, 1.0, torch.where(w == 1, 0.0, 0.5))
                    for a_, b_, s_ in zip(ob.tolist(), oo.tolist(), sb.tolist()):
                        results.append((a_, b_, s_))
            rl = rsum[lt]                                               # (K,S,7)
            bufR[t] = (rl * rw[:, None]).sum(-1)
            bufD[t] = dflag[lt].float()
            # 成績
            win_c = rl[..., 0]
            stats['kills'] += rl[..., 2].sum(1)
        # ---- 価値の見積もり（打ち切り用） ----
        with torch.no_grad():
            o = cat_obs(api.observe(env, 0), api.observe(env, 1))
            c = feat.prep(o)
            _, v_last = PN.forward(params, feat.features(o, c)[lt])
        last_round = (r == args.R - 1)
        # ---- 報酬の正規化（個体ごと） ----
        with torch.no_grad():
            g = torch.zeros(K, S, device=dev)
            rets = []
            for t in range(T):
                g = g * gam[:, None] * (1 - bufD[t]) + bufR[t]
                rets.append(g)
            rv = torch.stack(rets).var(dim=(0, 2))
            ret_var = 0.95 * ret_var + 0.05 * rv
            scale = ret_var.sqrt().clamp(min=1e-3)
            Rn = bufR / scale[None, :, None]
            # ---- GAE ----
            adv = torch.zeros(T, K, S, 3, device=dev)
            last = torch.zeros(K, S, 3, device=dev)
            nv = v_last
            lam = 0.95
            for t in reversed(range(T)):
                nonterm = (1 - bufD[t])[..., None]
                delta = Rn[t][..., None] + gam[:, None, None] * nv * nonterm - bufV[t]
                last = delta + gam[:, None, None] * lam * nonterm * last
                adv[t] = last
                nv = bufV[t]
            tgt = adv + bufV
        # ---- PPO（全個体同時） ----
        M = T * S
        X = bufX.permute(1, 0, 2, 3, 4).reshape(K, M, 3, F_TOTAL)
        A = bufA.permute(1, 0, 2, 3, 4).reshape(K, M, 3, 7)
        LP0 = bufLP.permute(1, 0, 2, 3).reshape(K, M, 3)
        ADV = adv.permute(1, 0, 2, 3).reshape(K, M, 3)
        TGT = tgt.permute(1, 0, 2, 3).reshape(K, M, 3)
        V0 = bufV.permute(1, 0, 2, 3).reshape(K, M, 3)
        ADV = (ADV - ADV.mean(dim=(1, 2), keepdim=True)) / (ADV.std(dim=(1, 2), keepdim=True) + 1e-6)
        mbs = M // args.mb
        ksum = {'pl': 0, 'vl': 0, 'ent': 0, 'kl': 0}
        for ep in range(args.epochs):
            perm = torch.randperm(M, device=dev)
            for i in range(args.mb):
                idx = perm[i * mbs:(i + 1) * mbs]
                for p_ in params.values():
                    p_.requires_grad_(True)
                lg, v = PN.forward(params, X[:, idx].float())
                lp, ent = PN.logp_ent(lg, A[:, idx], HM)
                ratio = (lp - LP0[:, idx]).exp()
                ad = ADV[:, idx]
                pl = -torch.minimum(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean(dim=(1, 2))
                vcl = V0[:, idx] + (v - V0[:, idx]).clamp(-0.2, 0.2)
                vl = torch.maximum((v - TGT[:, idx]) ** 2, (vcl - TGT[:, idx]) ** 2).mean(dim=(1, 2))
                el = ent.mean(dim=(1, 2))
                loss = (pl + 0.5 * vl - entc * el).sum()
                grads = torch.autograd.grad(loss, list(params.values()))
                for p_ in params.values():
                    p_.requires_grad_(False)
                adam_step(dict(zip(params.keys(), grads)), lr)
                with torch.no_grad():
                    ksum['pl'] += pl.mean().item()
                    ksum['vl'] += vl.mean().item()
                    ksum['ent'] += el.mean().item()
                    ksum['kl'] += (LP0[:, idx] - lp).mean().item()
        del X, A, bufX
    # ---- 期間の終わり: Elo・選抜 ----
    elo_update(results)
    res_t = torch.tensor(results, device=dev) if results else torch.zeros(0, 3, device=dev)
    wr_b = []
    for k in range(K):
        if len(results):
            a_, b_, s_ = res_t[:, 0], res_t[:, 1], res_t[:, 2]
            mb_ = ((a_ == k) & (b_ == K))
            mo_ = ((b_ == k) & (a_ == K))
            n_ = int(mb_.sum() + mo_.sum())
            w_ = float(s_[mb_].sum() + (1 - s_[mo_]).sum())
            wr_b.append(w_ / max(n_, 1))
        else:
            wr_b.append(0.0)
    for k in range(K):
        age[k] += 1
    order = sorted(range(K), key=lambda k: -elo[k])
    sps = (args.R * T * REP * N) / (time.time() - tp0)
    log(f'期間 {period}  {time.time() - tp0:.0f}s  {sps:.0f} 歩/s  試合 {len(results)}  計 {total_steps / 1e6:.0f}M 歩  '
        f"pl {ksum['pl'] / (args.epochs * args.mb):.3f} vl {ksum['vl'] / (args.epochs * args.mb):.3f} ent {ksum['ent'] / (args.epochs * args.mb):.2f} kl {ksum['kl'] / (args.epochs * args.mb):.4f}")
    for k in order:
        h = hps[k]
        log(f'  {k:2d} {lineage[k]:<14s} Elo {elo[k]:6.0f} 対基準 {wr_b[k]:.2f}  lr {h["lr"]:.1e} ent {h["ent"]:.3f} g {h["gamma"]:.4f}  '
            + ' '.join(f'{kk}={h[kk]:.2f}' for kk in RW_KEYS[:2]) + ' ' + ' '.join(f'{kk}={h[kk]:.3f}' for kk in RW_KEYS[2:]))
    log('  過去: ' + ' '.join(f'{snap_name[j]}:{snap_elo[j]:.0f}' for j in range(L)))
    if SPAR and len(results):
        a_, b_, s_ = res_t[:, 0], res_t[:, 1], res_t[:, 2]
        ws = []
        for j, (nm_, _) in enumerate(SPAR):
            oid = K + 1 + L + j
            m1, m2 = (b_ == oid) & (a_ < K), (a_ == oid) & (b_ < K)
            n_ = int(m1.sum() + m2.sum())
            w_ = float(s_[m1].sum() + (1 - s_[m2]).sum())
            ws.append(f'{nm_}:{spar_elo[nm_]:.0f}({w_ / max(n_, 1):.2f},{n_})')
        log('  練習相手 Elo(集団の勝率,試合): ' + ' '.join(ws))
    best = order[0]
    # 過去の置き場へ一番強い個体を入れる
    for kk in params:
        snap[kk][snap_ptr] = params[kk][best].detach().clone()
    snap_elo[snap_ptr] = elo[best]
    snap_name[snap_ptr] = f'p{period}k{best}'
    snap_ptr = (snap_ptr + 1) % L
    # 選抜: 下位 1/4 が上位 1/4 を写す（十分学習した個体どうし）
    q = max(1, K // 4)
    for k in order[-q:]:
        if age[k] < 3:
            continue
        src = random.choice(order[:q])
        if elo[src] - elo[k] < 50:
            continue
        for kk in params:
            params[kk][k] = params[kk][src].clone()
            adam_m[kk][k] = adam_m[kk][src].clone()
            adam_v[kk][k] = adam_v[kk][src].clone()
        adam_t[k] = adam_t[src]
        ret_var[k] = ret_var[src]
        hps[k] = perturb(hps[src])
        elo[k] = elo[src]
        age[k] = 0
        lineage[k] = f'{lineage[src].split("<")[0]}<{period}'
        log(f'  写す: {k} ← {src}')
    for k in range(K):
        export_member(k, os.path.join(args.out, f'member{k}.pt'), {'elo': elo[k], 'hp': hps[k], 'lineage': lineage[k], 'period': period})
    export_member(best, os.path.join(args.out, 'best.pt'), {'elo': elo[best], 'hp': hps[best], 'period': period, 'k': best})
    period += 1
    save(os.path.join(args.out, 'ckpt.pt'))
    if period % 10 == 0:
        save(os.path.join(args.out, f'ckpt_p{period}.pt'))
    json.dump({'period': period, 'elo': elo, 'wr_b': wr_b, 'hps': hps, 'lineage': lineage, 'steps': total_steps,
               'hours': (time.time() - t_start) / 3600}, open(os.path.join(args.out, 'status.json'), 'w'), ensure_ascii=False, indent=1)
log('終了')
