"""真似してから強化（imitation）の学習。

  段階 1（--bc_iters）: 手本の真似。DAgger 方式（学生が自分で動いた場面にも手本の答えを付けて覚える）
  段階 2（--rl_iters）: PPO。相手は 自分どうし・過去の自分・手本・基準ボット。
                         真似した直後の自分（ref）からずれすぎない罰（KL）を、少しずつ弱めながら付ける
  python train.py --out runs/a --n 1024
"""
import argparse
import copy
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for c in (os.path.join(HERE, '..', '..', 'core'), os.path.join(HERE, '..', '..')):
    if os.path.exists(os.path.join(c, 'api.py')):
        sys.path.insert(0, os.path.abspath(c))
        break
sys.path.insert(0, HERE)
import torch  # noqa
import torch.nn.functional as F  # noqa

import api  # noqa
import venv as V  # noqa
from common import Ctx, decode, features  # noqa
from net import Net, HEADS  # noqa
from teacher import Teacher  # noqa

KEYS = [k for k, _ in HEADS]


def sample(logits, greedy=False):
    out = {}
    for k in KEYS:
        lg = logits[k]
        if greedy:
            out[k] = lg.argmax(-1)
        else:
            out[k] = torch.distributions.Categorical(logits=lg.float()).sample()
    return out


def logprob(logits, acts):
    lp = 0
    for k in KEYS:
        lp = lp + torch.log_softmax(logits[k].float(), -1).gather(-1, acts[k][..., None])[..., 0]
    return lp                                        # (n,3)


def entropy(logits):
    e = 0
    for k in KEYS:
        p = torch.log_softmax(logits[k].float(), -1)
        e = e - (p.exp() * p).sum(-1)
    return e


def kl(ref_logits, logits):
    s = 0
    for k in KEYS:
        lp = torch.log_softmax(ref_logits[k].float(), -1)
        lq = torch.log_softmax(logits[k].float(), -1)
        s = s + (lp.exp() * (lp - lq)).sum(-1)
    return s


def opts_long(o):
    return {k: o[k].long() for k in KEYS}


def env_act(a, team, n, env):
    """チーム目線の操作 → 6 人ぶんの片側（dash_dir 付き）"""
    if 'dash_dir' not in a:
        mv = a['move']
        nn_ = mv.norm(dim=-1, keepdim=True)
        sl = slice(0, 3) if team == 0 else slice(3, 6)
        fv = torch.stack([env.face[:, sl].cos(), env.face[:, sl].sin()], -1)
        # face は環境の向き（鏡写し前）なので、鏡写しして渡す
        if team == 1:
            fv = torch.stack([-fv[..., 0], fv[..., 1]], -1)
        a = dict(a, dash_dir=torch.where(nn_ > 0.2, mv / nn_.clamp(min=1e-9), fv))
    return api.to_env_actions(a, team, n, env.dev)


def pick(mask, a, b):
    """mask (n,) で a/b を試合ごとに選ぶ"""
    out = {}
    for k in a:
        m = mask.view(-1, *([1] * (a[k].dim() - 1)))
        out[k] = torch.where(m, a[k], b[k])
    return out


def cat6(a0, a1):
    return {k: torch.cat([a0[k], a1[k]], 1) for k in a0}


class Frozen:
    def __init__(self, net, nav, greedy=False):
        self.net, self.nav, self.greedy = net, nav, greedy

    @torch.no_grad()
    def act(self, obs, c=None, f=None):
        c = c or Ctx(obs, self.nav)
        f = features(c) if f is None else f
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg, _ = self.net(f)
        return decode(c, sample(lg, self.greedy))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/a')
    ap.add_argument('--n', type=int, default=1024)
    ap.add_argument('--T', type=int, default=64)
    ap.add_argument('--bc_iters', type=int, default=300)
    ap.add_argument('--rl_iters', type=int, default=100000)
    ap.add_argument('--hours', type=float, default=14.0)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--rl_lr', type=float, default=1.5e-4)
    ap.add_argument('--h', type=int, default=384)
    ap.add_argument('--kl0', type=float, default=0.3)
    ap.add_argument('--kl1', type=float, default=0.01)
    ap.add_argument('--kl_iters', type=int, default=3000)
    ap.add_argument('--ent', type=float, default=0.002)
    ap.add_argument('--gamma', type=float, default=0.997)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--init', default='')
    ap.add_argument('--teacher_cfg', default='{}')
    ap.add_argument('--mem', type=float, default=0.28)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--focus', default='', help='常にこの練習相手を1枠に入れる')
    ap.add_argument('--spar', type=float, default=0.0, help='練習相手 A〜G と戦わせる試合の割合')
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, 'log.txt'), 'a')

    def P(*s):
        msg = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in s)
        print(msg, flush=True)
        log.write(msg + '\n')
        log.flush()

    P('args', json.dumps(vars(a)))
    load_opponent = list_opponents = None
    if a.spar > 0:
        for c in (os.path.join(HERE, '..', '..', 'sparring'), os.path.expanduser('~/arena/sparring')):
            if os.path.exists(os.path.join(c, 'load_opponent.py')):
                sys.path.insert(0, os.path.abspath(c))
                break
        from load_opponent import load_opponent, list_opponents
    dv = torch.device('cuda')
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    nav = api.Nav('cuda')
    N, T = a.n, a.T
    env = V.VecArena(N, 'cuda', seed=a.seed)
    tcfg = json.loads(a.teacher_cfg)
    teacher = Teacher(N, nav=nav, cfg=tcfg)
    base = api.BaselineBot(N, nav=nav)
    net = Net(a.h).to(dv)
    if a.init:
        sd = torch.load(a.init, map_location=dv)
        net.load_state_dict(sd['net'])
        P('init from', a.init)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    t_start = time.time()

    # ---------- 特徴の正規化（手本どうしの試合から） ----------
    if not a.init:
        fs = []
        for st in range(200):
            o0, o1 = api.observe(env, 0), api.observe(env, 1)
            c0, c1 = Ctx(o0, nav), Ctx(o1, nav)
            if st % 10 == 0:
                fs.append(features(c0)[::8].reshape(-1, features(c0).shape[-1]))
            a0 = env_act(decode(c0, teacher.options(c0)), 0, N, env)
            a1 = env_act(decode(c1, teacher.options(c1)), 1, N, env)
            env.step(cat6(a0, a1))
        fs = torch.cat(fs)
        net.mu.copy_(fs.mean(0))
        net.sd.copy_(fs.std(0).clamp(min=0.05))
        env.reset()

    def save(name, extra=None):
        torch.save({'net': net.state_dict(), 'h': a.h, **(extra or {})}, os.path.join(a.out, name))

    # ---------- 段階 1: 真似（DAgger） ----------
    it = 0
    if a.bc_iters > 0:
        opp_kind = torch.zeros(N, dtype=torch.long, device=dv)        # 0=手本, 1=基準, 2=学生
        for it in range(a.bc_iters):
            beta = max(0.0, 1.0 - it / (0.6 * a.bc_iters))            # 手本が動かす割合（だんだん学生に）
            r = torch.rand(N, device=dv)
            opp_kind = torch.where(r < 0.6, 0, torch.where(r < 0.8, 1, 2))
            feats, labels = [], []
            net.eval()
            with torch.no_grad():
                for st in range(T):
                    o0, o1 = api.observe(env, 0), api.observe(env, 1)
                    c0, c1 = Ctx(o0, nav), Ctx(o1, nav)
                    f0, f1 = features(c0), features(c1)
                    t0, t1 = teacher.options(c0), teacher.options(c1)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        lg, _ = net(torch.cat([f0, f1]))
                    s = sample(lg)
                    s0 = {k: v[:N] for k, v in s.items()}
                    s1 = {k: v[N:] for k, v in s.items()}
                    use_t = torch.rand(N, device=dv) < beta
                    m0 = pick(use_t, opts_long(t0), s0)
                    a0 = env_act(decode(c0, m0), 0, N, env)
                    # 相手
                    m1 = pick(opp_kind == 2, s1, opts_long(t1))
                    a1 = env_act(decode(c1, m1), 1, N, env)
                    ab = env_act(base.act(o1), 1, N, env)
                    a1 = pick(opp_kind == 1, ab, a1)
                    env.step(cat6(a0, a1))
                    feats.append(f0)
                    labels.append(opts_long(t0))
                    sel = opp_kind != 1                                 # 基準ボット以外の試合はオレンジ側も手本の答えで覚える
                    feats.append(f1[sel])
                    labels.append({k: v[sel] for k, v in opts_long(t1).items()})
            X = torch.cat(feats)
            Y = {k: torch.cat([l[k] for l in labels]) for k in KEYS}
            net.train()
            M = X.shape[0]
            bs = 8192
            tot, acc = 0.0, {k: 0.0 for k in KEYS}
            nb = 0
            for ep in range(2):
                perm = torch.randperm(M, device=dv)
                for b0 in range(0, M, bs):
                    idx = perm[b0:b0 + bs]
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        lg, _ = net(X[idx])
                    loss = 0
                    for k in KEYS:
                        l = lg[k].float().reshape(-1, lg[k].shape[-1])
                        y = Y[k][idx].reshape(-1)
                        w = 2.0 if k in ('fire', 'ability', 'shield') else 1.0
                        loss = loss + w * F.cross_entropy(l, y)
                        acc[k] += (l.argmax(-1) == y).float().mean().item()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    tot += loss.item()
                    nb += 1
            if it % 10 == 0 or it == a.bc_iters - 1:
                P(f'BC {it} beta {beta:.2f} loss {tot / nb:.3f} ' + ' '.join(f'{k} {acc[k] / nb:.3f}' for k in KEYS) +
                  f' 経過 {(time.time() - t_start) / 60:.1f}分')
            if it % 50 == 49 or it == a.bc_iters - 1:
                save('bc.pt')
        save('bc.pt')

    # ---------- 段階 2: PPO ----------
    ref = copy.deepcopy(net).eval()
    for p_ in ref.parameters():
        p_.requires_grad_(False)
    pool = [copy.deepcopy(net).eval()]
    for g in opt.param_groups:
        g['lr'] = a.rl_lr
    env.reset()
    stats = {k: [0, 0, 0] for k in ('self', 'teacher', 'base', 'past', 'sp1', 'sp2')}
    best_score = -1
    obs_state = None
    sp_pols, sp_names = [], []
    for rit in range(a.rl_iters):
        if (time.time() - t_start) / 3600 > a.hours:
            P('時間切れ')
            break
        alpha = a.kl1 + (a.kl0 - a.kl1) * max(0.0, 1 - rit / a.kl_iters)
        # 相手の割り当て（試合ごと、反復ごとに引き直す。試合の途中で相手が変わるのは許す）
        r = torch.rand(N, device=dv)
        kind = torch.where(r < 0.35, 0, torch.where(r < 0.55, 1, torch.where(r < 0.65, 2, 3)))   # 自分, 手本, 基準, 過去
        if a.spar > 0:
            if rit % 20 == 0:
                for o_ in sp_pols:
                    del o_
                allp = list_opponents('imitation')
                fp = [p_ for p_ in allp if a.focus and os.path.basename(p_) == a.focus]
                rest = [p_ for p_ in allp if p_ not in fp]
                paths = (fp[:1] + random.sample(rest, 2))[:2] if fp else random.sample(allp, 2)
                sp_pols = [load_opponent(p_, N, 'cuda') for p_ in paths]
                sp_names = [os.path.basename(p_) for p_ in paths]
                for q_ in sp_pols:
                    q_.reset(torch.ones(N, dtype=torch.bool, device=dv))
            r2 = torch.rand(N, device=dv)
            kind = torch.where(r2 < a.spar / 2, 4, torch.where(r2 < a.spar, 5, kind))
        past = Frozen(random.choice(pool), nav)
        self_m = kind == 0
        buf = {'f0': [], 'f1': [], 'a0': [], 'a1': [], 'lp0': [], 'lp1': [], 'v0': [], 'v1': [], 'r0': [], 'r1': [], 'd': []}
        net.eval()
        with torch.no_grad():
            for st in range(T):
                o0, o1 = api.observe(env, 0), api.observe(env, 1)
                c0, c1 = Ctx(o0, nav), Ctx(o1, nav)
                f0, f1 = features(c0), features(c1)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lg, v = net(torch.cat([f0, f1]))
                s = sample(lg)
                lp = logprob(lg, s)
                s0 = {k: x[:N] for k, x in s.items()}
                s1 = {k: x[N:] for k, x in s.items()}
                a0 = env_act(decode(c0, s0), 0, N, env)
                a1 = env_act(decode(c1, s1), 1, N, env)
                at = env_act(decode(c1, teacher.options(c1)), 1, N, env)
                ab = env_act(base.act(o1), 1, N, env)
                ap_ = env_act(past.act(o1, c1, f1), 1, N, env)
                a1 = pick(kind == 1, at, pick(kind == 2, ab, pick(kind == 3, ap_, a1)))
                if a.spar > 0:
                    for j_, q_ in enumerate(sp_pols):
                        asp = env_act(q_.act(o1), 1, N, env)
                        a1 = pick(kind == 4 + j_, asp, a1)
                info = env.step(cat6(a0, a1))
                dg = info['d_gauge'] / 100
                dk = info['d_kills']
                rr0 = (dg[:, 0] - dg[:, 1]) * 1.0 + 0.03 * (dk[:, :3].sum(1) - dk[:, 3:].sum(1))
                done = info['newly_done']
                w = info['winner']
                win0 = (w == 0).float() - (w == 1).float()
                rr0 = rr0 + done.float() * win0 * 2.0
                buf['f0'].append(f0); buf['f1'].append(f1)
                buf['a0'].append(s0); buf['a1'].append(s1)
                buf['lp0'].append(lp[:N]); buf['lp1'].append(lp[N:])
                buf['v0'].append(v[:N].float()); buf['v1'].append(v[N:].float())
                buf['r0'].append(rr0); buf['r1'].append(-rr0)
                buf['d'].append(done.float())
                if a.spar > 0 and done.any():
                    for q_ in sp_pols:
                        q_.reset(done)
                if done.any():
                    names = ['self', 'teacher', 'base', 'past', 'sp1', 'sp2']
                    for ki in range(6):
                        m = done & (kind == ki)
                        stats[names[ki]][0] += int((m & (w == 0)).sum())
                        stats[names[ki]][1] += int((m & (w == 1)).sum())
                        stats[names[ki]][2] += int((m & (w == -1)).sum())
            o0, o1 = api.observe(env, 0), api.observe(env, 1)
            c0, c1 = Ctx(o0, nav), Ctx(o1, nav)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _, vl = net(torch.cat([features(c0), features(c1)]))
            vl = vl.float()
        # GAE（両チームぶん）
        def gae(rk, vk, last):
            R = torch.stack(buf[rk])
            Vv = torch.stack(buf[vk])
            D = torch.stack(buf['d'])
            adv = torch.zeros_like(R)
            g = torch.zeros(N, device=dv)
            for t in reversed(range(T)):
                nv = last if t == T - 1 else Vv[t + 1]
                delta = R[t] + a.gamma * nv * (1 - D[t]) - Vv[t]
                g = delta + a.gamma * a.lam * (1 - D[t]) * g
                adv[t] = g
            return adv, adv + Vv
        adv0, ret0 = gae('r0', 'v0', vl[:N])
        adv1, ret1 = gae('r1', 'v1', vl[N:])
        # 平らにする（オレンジ側は自分どうしの試合だけ使う）
        F0 = torch.stack(buf['f0']).reshape(T * N, 3, -1)
        F1 = torch.stack(buf['f1'])[:, self_m].reshape(-1, 3, F0.shape[-1])
        X = torch.cat([F0, F1])
        A = {k: torch.cat([torch.stack([x[k] for x in buf['a0']]).reshape(T * N, 3),
                           torch.stack([x[k] for x in buf['a1']])[:, self_m].reshape(-1, 3)]) for k in KEYS}
        LP = torch.cat([torch.stack(buf['lp0']).reshape(T * N, 3), torch.stack(buf['lp1'])[:, self_m].reshape(-1, 3)])
        ADV = torch.cat([adv0.reshape(-1), adv1[:, self_m].reshape(-1)])
        RET = torch.cat([ret0.reshape(-1), ret1[:, self_m].reshape(-1)])
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-6)
        del buf
        net.train()
        M = X.shape[0]
        bs = 16384
        logs = {'pg': 0, 'v': 0, 'ent': 0, 'kl': 0, 'clip': 0}
        nb = 0
        for ep in range(2):
            perm = torch.randperm(M, device=dv)
            for b0 in range(0, M, bs):
                idx = perm[b0:b0 + bs]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lg, v = net(X[idx])
                    with torch.no_grad():
                        rl, _ = ref(X[idx])
                nlp = logprob(lg, {k: A[k][idx] for k in KEYS})
                ratio = (nlp - LP[idx]).exp()
                ad = ADV[idx][:, None]
                pg = -torch.minimum(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean()
                vloss = F.mse_loss(v.float(), RET[idx])
                ent = entropy(lg).mean()
                klv = kl(rl, lg).mean()
                loss = pg + 0.5 * vloss - a.ent * ent + alpha * klv
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                logs['pg'] += pg.item(); logs['v'] += vloss.item(); logs['ent'] += ent.item(); logs['kl'] += klv.item()
                logs['clip'] += ((ratio - 1).abs() > 0.2).float().mean().item()
                nb += 1
        if rit % 20 == 0:
            ws = ' '.join(f"{k} {v[0]}-{v[1]}-{v[2]}" for k, v in stats.items()) + (' ' + '/'.join(sp_names) if a.spar > 0 else '')
            P(f'RL {rit} a {alpha:.3f} ' + ' '.join(f'{k} {v / nb:.3f}' for k, v in logs.items()) + f' | {ws} | '
              f'{(time.time() - t_start) / 60:.1f}分')
        if rit % 100 == 99:
            # 勝率（手本・基準）で一番良いものを残す
            def wr(k):
                w_, l_, d_ = stats[k]
                return (w_ + d_ / 2) / max(1, w_ + l_ + d_)
            P(f'  勝率 手本 {wr("teacher"):.3f} 基準 {wr("base"):.3f} 過去 {wr("past"):.3f} 練習相手 {wr("sp1"):.3f} {wr("sp2"):.3f}')
            save(f'rl_{rit + 1}.pt')
            save('last.pt')
            pool.append(copy.deepcopy(net).eval())
            if len(pool) > 12:
                pool.pop(1)
            stats = {k: [0, 0, 0] for k in stats}
    save('last.pt')
    P('終わり')


if __name__ == '__main__':
    main()
