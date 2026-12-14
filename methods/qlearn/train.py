"""qlearn の学習: PQN（並列 Q 学習、リプレイなし・ターゲットネットなし・LayerNorm・Q(λ)）を
自己対戦＋過去の自分＋基準ボット＋決め打ち作戦との対戦で回す。

  python train.py --out runs/a --hours 6
研究室では ~/arena/entries/qlearn/ に置き、PYTHONPATH=~/arena/core で動かす。
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import api  # noqa: E402
import venv as V  # noqa: E402
import qcore as Q  # noqa: E402


def sub(obs, idx):
    return {k: (v[idx] if torch.is_tensor(v) else v) for k, v in obs.items()}


def put_act(dst, src, idx):
    for k in dst:
        dst[k][idx] = src[k].to(dst[k].dtype)


PFSP_POW = 2.0


class MultiOpp:
    """練習相手 A〜G（黒箱）を同時に読み込み、試合を相手ごとに分けて動かす。
    負けている相手ほど多く（PFSP: AlphaStar の (1-p)^2）、遅い相手は少なくする。"""

    def __init__(self, n, dev, names, loader, win, slow, seed_sizes=None):
        self.n, self.dev = n, dev
        w = [(1 - win.get(os.path.basename(x), 0.5)) ** PFSP_POW + 0.02 for x in names]
        cap = [64 if slow.get(os.path.basename(x), 0) > 0.3 else n for x in names]   # 1 試合あたり 0.3ms 超は遅い相手
        tot = sum(w)
        sz = [max(32, min(c, int(n * wi / tot) // 8 * 8)) for wi, c in zip(w, cap)]
        # 余りは速い相手に配る
        fast = [i for i in range(len(names)) if cap[i] == n]
        k = 0
        while sum(sz) < n and fast:
            sz[fast[k % len(fast)]] += min(8, n - sum(sz))
            k += 1
        while sum(sz) > n:
            i = max(range(len(sz)), key=lambda j: sz[j])
            sz[i] -= min(8, sum(sz) - n)
        self.parts = []
        a = 0
        for x, m in zip(names, sz):
            pol = loader(x, m, 'cuda')
            pol.reset(torch.ones(m, dtype=torch.bool, device=dev))
            self.parts.append((os.path.basename(x), pol, a, a + m))
            a += m
        self.ms = {nm: 0.0 for nm, *_ in self.parts}

    def sizes(self):
        return {nm: b - a for nm, _, a, b in self.parts}

    def reset(self, mask):
        for _, pol, a, b in self.parts:
            mm = mask[a:b]
            if mm.any():
                pol.reset(mm)

    def act(self, obs):
        outs = []
        for nm, pol, a, b in self.parts:
            o = {k: (v[a:b] if torch.is_tensor(v) and v.shape[:1] == (self.n,) else v) for k, v in obs.items()}
            t0 = time.time()
            outs.append(pol.act(o))
            self.ms[nm] += time.time() - t0
        return {k: torch.cat([o[k].to(outs[0][k].dtype) for o in outs]) for k in outs[0]}


class ScriptOpp:
    """決め打ちの選択肢を出す練習相手"""

    def __init__(self, kind):
        self.kind = kind

    def options(self, n, dev):
        o = torch.zeros(n, 3, 3, dtype=torch.long, device=dev)
        o[..., 0] = 9          # 部屋へ
        o[..., 1] = 3          # 一番近い敵
        if self.kind == 'rush_shield':
            o[:, 2, 2] = 3
        if self.kind == 'flank':
            o[:, 0, 0] = 15    # 射手は北の陣地
            o[:, 1, 0] = 10    # 突撃は敵へ
            o[:, 1, 2] = 2
        return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/a')
    ap.add_argument('--n', type=int, default=4096)
    ap.add_argument('--T', type=int, default=32)
    ap.add_argument('--hours', type=float, default=6.0)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--lam', type=float, default=0.8)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--mb', type=int, default=8)
    ap.add_argument('--hidden', type=int, default=512)
    ap.add_argument('--depth', type=int, default=3)
    ap.add_argument('--eps_warm', type=float, default=0.04, help='全体の何割で探索の上乗せを 0 にするか')
    ap.add_argument('--frac_sp', type=float, default=0.5)
    ap.add_argument('--frac_bb', type=float, default=0.2)
    ap.add_argument('--eval_min', type=float, default=15.0)
    ap.add_argument('--snap_every', type=int, default=40)
    ap.add_argument('--init', default='')
    ap.add_argument('--pool_from', default='', help='この run の ck_*.pt を置き場に最初から入れる')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--w_kill', type=float, default=0.5)
    ap.add_argument('--w_dmg', type=float, default=0.3)
    ap.add_argument('--w_gauge', type=float, default=5.0)
    ap.add_argument('--w_win', type=float, default=5.0)
    ap.add_argument('--tgt_every', type=int, default=4)
    ap.add_argument('--mem', type=float, default=0.28)
    ap.add_argument('--spar', type=int, default=0, help='1 なら基準ボットの枠を配られた練習相手 A〜G（黒箱）に替え、spar_every 巡ごとに入れ替える')
    ap.add_argument('--spar_every', type=int, default=8)
    ap.add_argument('--pfsp_pow', type=float, default=2.0)
    ap.add_argument('--spar_mode', default='pair', help='pair: 2 体ずつ入れ替え / all: 7 体同時＋PFSP')
    a = ap.parse_args()

    global PFSP_POW
    PFSP_POW = a.pfsp_pow
    torch.cuda.set_per_process_memory_fraction(a.mem)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = torch.device('cuda')
    out = os.path.join(HERE, a.out)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, 'log.txt'), 'a')

    def log(*s):
        msg = time.strftime('%m-%d %H:%M:%S ') + ' '.join(str(x) for x in s)
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    log('args', json.dumps(vars(a)))
    nav = api.Nav(dev)
    geo = Q.Geo(dev, nav)
    N = a.n
    env = V.VecArena(N, dev, seed=a.seed)
    # 試合の割り当て
    n_sp = int(N * a.frac_sp) // 2 * 2
    n_bb = int(N * a.frac_bb) // 2 * 2
    n_pl = (N - n_sp - n_bb) // 8 * 8
    n_sp = N - n_bb - n_pl
    ar = torch.arange(N, device=dev)
    SP = ar[:n_sp]
    BB0, BB1 = ar[n_sp:n_sp + n_bb // 2], ar[n_sp + n_bb // 2:n_sp + n_bb]
    PLs = ar[n_sp + n_bb:]
    PL0, PL1 = PLs[:n_pl // 2], PLs[n_pl // 2:]
    L = [torch.cat([SP, BB0, PL0]), torch.cat([SP, BB1, PL1])]      # 学ぶ側が動かす試合（チームごと）
    Bt = [BB1, BB0]                                                    # 基準ボットが動かす試合（チームごと）
    Pt = [PL1, PL0]                                                    # 練習相手置き場が動かす試合
    R0, R1 = len(L[0]), len(L[1])
    R = R0 + R1
    log(f'試合 {N}: 自己対戦 {n_sp} 基準 {n_bb} 置き場 {n_pl}  学ぶ行 {R}')
    base = [api.BaselineBot(N, dev, nav=nav), api.BaselineBot(N, dev, nav=nav)]
    spar_names = []
    if a.spar:
        sys.path.insert(0, os.path.expanduser('~/arena/sparring'))
        from load_opponent import list_opponents, load_opponent
        spar_names = list_opponents('qlearn')
        log('練習相手', [os.path.basename(x) for x in spar_names])

    spar_win = {}      # 相手ごとの学ぶ側の勝率（指数移動平均）
    spar_slow = {}     # 相手ごとの act 1 回の ms
    spar_cnt = {}

    def spar_swap():
        import gc
        if a.spar_mode == 'all':
            for t in range(2):
                base[t] = None
            gc.collect()
            torch.cuda.empty_cache()
            names = list_opponents('qlearn')
            for t in range(2):
                base[t] = MultiOpp(len(Bt[t]), dev, names, load_opponent, spar_win, spar_slow)
            return base[0].sizes()
        for t in range(2):
            base[t] = None
        gc.collect()
        torch.cuda.empty_cache()
        pick = random.sample(spar_names, 2)
        for t in range(2):
            n_t = len(Bt[t])
            base[t] = load_opponent(pick[t], n_t, 'cuda')
            base[t].reset(torch.ones(n_t, dtype=torch.bool, device=dev))
        return [os.path.basename(x) for x in pick]
    acts_calls = [0]
    if a.spar:
        log('練習相手の割り当て', spar_swap())
    # 行ごとの探索率（Ape-X 方式）
    u = torch.rand(R, device=dev)
    eps_row = 0.4 ** (1 + 7 * u)

    net = Q.QNet(Q.FEAT_DIM, a.hidden, a.depth).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev))
        log('初期値', a.init)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    tnet = copy.deepcopy(net)          # 目標用（Double Q: 選ぶのは今のネット、値は目標用）
    for p_ in tnet.parameters():
        p_.requires_grad_(False)
    # 練習相手置き場: 過去の自分（CPU に保持）と決め打ち作戦
    pool = []
    if a.pool_from:
        import glob
        for fn in sorted(glob.glob(os.path.join(HERE, a.pool_from, 'ck_*.pt')))[-30:]:
            pool.append(torch.load(fn, map_location=dev))
        log('置き場に入れた過去の重み', len(pool))
    scripts = [ScriptOpp('rush'), ScriptOpp('rush_shield'), ScriptOpp('flank')]
    opp_net = Q.QNet(Q.FEAT_DIM, a.hidden, a.depth).to(dev)
    n_sub = 4
    sub_assign = [None] * n_sub

    def reassign():
        for i in range(n_sub):
            r = random.random()
            if pool and r < 0.75:
                # 新しいものほど選ばれやすい
                k = min(len(pool) - 1, int(len(pool) * (random.random() ** 0.5)))
                sub_assign[i] = ('net', k)
            elif r < 0.95 or not pool:
                sub_assign[i] = ('script', random.randrange(len(scripts)))
            else:
                sub_assign[i] = ('rand', 0)
    reassign()

    prev = [torch.full((N, 3, 3), -1, dtype=torch.long, device=dev) for _ in range(2)]
    cur = [torch.zeros(N, 3, 3, dtype=torch.long, device=dev) for _ in range(2)]
    T = a.T
    D = Q.FEAT_DIM
    buf_f = torch.zeros(T + 1, R, D, device=dev)
    buf_a = torch.zeros(T, R, 3, 3, dtype=torch.long, device=dev)
    buf_r = torch.zeros(T, R, device=dev)
    buf_d = torch.zeros(T, R, device=dev)
    buf_q = torch.zeros(T + 1, R, device=dev)
    t_start = time.time()
    budget = a.hours * 3600
    last_eval = time.time()
    it = 0
    decisions = 0
    stats = {'bb_w': 0, 'bb_l': 0, 'bb_d': 0, 'pl_w': 0, 'pl_l': 0, 'pl_d': 0}
    best = -1.0

    def pool_options(team, f_all):
        """チーム team の置き場の試合の選択肢を決めて cur[team] に入れる"""
        idx = Pt[team]
        chunks = idx.chunk(n_sub)
        for i, ch in enumerate(chunks):
            kind, k = sub_assign[i]
            if kind == 'net':
                opp_net.load_state_dict(pool[k], strict=True)
                with torch.no_grad():
                    v, parts = opp_net(f_all[ch])
                o = Q.explore(Q.QNet.greedy(parts), 0.02)
            elif kind == 'script':
                o = scripts[k].options(len(ch), dev)
            else:
                o = Q.explore(torch.zeros(len(ch), 3, 3, dtype=torch.long, device=dev), 1.0)
            cur[team][ch] = o
            prev[team][ch] = o

    def evaluate():
        net.eval()
        res = {}
        ag = Q.Agent(128, dev, net, geo)
        for name, mk in (('基準', lambda: api.BaselineBot(128, dev, nav=nav)),):
            w = l = d = 0
            for sw in (False, True):
                r = api.play(ag, mk(), 128, dev, seed=1000 + it + sw, swap=sw)
                w, l, d = w + r['a_win'], l + r['b_win'], d + r['draw']
            res[name] = (w + 0.5 * d) / (w + l + d)
        if pool:
            # 30 分前ごろの自分
            k = max(0, len(pool) - 1 - 6)
            old = Q.QNet(Q.FEAT_DIM, a.hidden, a.depth).to(dev)
            old.load_state_dict(pool[k])
            w = l = d = 0
            for sw in (False, True):
                r = api.play(ag, Q.Agent(128, dev, old, geo), 128, dev, seed=2000 + it + sw, swap=sw)
                w, l, d = w + r['a_win'], l + r['b_win'], d + r['draw']
            res[f'過去{k}'] = (w + 0.5 * d) / (w + l + d)
        net.train()
        return res

    while time.time() - t_start < budget:
        frac = (time.time() - t_start) / budget
        eps_glob = max(0.0, 1.0 - frac / a.eps_warm) if a.eps_warm > 0 else 0.0
        eps = torch.maximum(eps_row, torch.full_like(eps_row, eps_glob))
        for g in opt.param_groups:
            g['lr'] = a.lr * (1 - 0.8 * frac)
        t0 = time.time()
        for k in range(T + 1):
            obs = [api.observe(env, 0), api.observe(env, 1)]
            with torch.no_grad():
                fa = [Q.features(obs[t], prev[t], geo) for t in range(2)]
                f = torch.cat([fa[0][L[0]], fa[1][L[1]]])
                v, parts = net(f)
                tv_, tparts = tnet(f)
                qmax = Q.QNet.value_of(tv_, tparts, Q.QNet.greedy(parts))
                buf_f[k] = f
                buf_q[k] = qmax
                if k == T:
                    break
                o = Q.explore(Q.QNet.greedy(parts), eps)
                buf_a[k] = o
                for t in range(2):
                    ot = o[:R0] if t == 0 else o[R0:]
                    cur[t][L[t]] = ot
                    prev[t][L[t]] = ot
                    pool_options(t, fa[t])
            rew = torch.zeros(2, N, device=dev)
            dn = torch.zeros(N, dtype=torch.bool, device=dev)
            for tick in range(Q.Agent.HOLD):
                if tick > 0:
                    obs = [api.observe(env, 0), api.observe(env, 1)]
                acts = []
                for t in range(2):
                    at = Q.control(obs[t], cur[t], geo)
                    bi = Bt[t]
                    with torch.no_grad():
                        ab = base[t].act(sub(obs[t], bi) if not a.spar else {k_: (v_[bi] if torch.is_tensor(v_) and v_.shape[:1] == (N,) else v_) for k_, v_ in obs[t].items()})
                    if 'dash_dir' not in ab or not a.spar:
                        ab['dash_dir'] = at['dash_dir'][bi]
                    acts_calls[0] += 1
                    put_act(at, ab, bi)
                    acts.append(api.to_env_actions(at, t, N, dev))
                info = env.step(api.merge(acts[0], acts[1], env), auto_reset=True)
                live = (~dn).float()
                for t in range(2):
                    m, th = slice(3 * t, 3 * t + 3), slice(3 - 3 * t, 6 - 3 * t)
                    r = a.w_gauge * (info['d_gauge'][:, t] - info['d_gauge'][:, 1 - t]) / 100
                    r = r + a.w_kill * (info['d_deaths'][:, th].sum(1) - info['d_deaths'][:, m].sum(1))
                    r = r + a.w_dmg * (info['dmg'][:, m].sum(1) - info['dmg'][:, th].sum(1)) / 100
                    nd = info['newly_done']
                    win = info['winner']
                    r = r + a.w_win * nd.float() * ((win == t).float() - (win == 1 - t).float())
                    rew[t] += r * live
                nd = info['newly_done']
                if nd.any():
                    win = info['winner']
                    for t in range(2):
                        for grp, key in ((L[t][len(SP):len(SP) + len(Bt[1 - t])], 'bb'),
                                         (L[t][len(SP) + len(Bt[1 - t]):], 'pl')):
                            m_ = nd[grp]
                            stats[key + '_w'] += int((m_ & (win[grp] == t)).sum())
                            stats[key + '_l'] += int((m_ & (win[grp] == 1 - t)).sum())
                            stats[key + '_d'] += int((m_ & (win[grp] == -1)).sum())
                    for t in range(2):
                        prev[t][nd] = -1
                        if a.spar and nd[Bt[t]].any():
                            base[t].reset(nd[Bt[t]])
                            if a.spar_mode == 'all':
                                # 相手ごとの勝ち負け（base[t] の相手と戦うのは 1-t）
                                bt = Bt[t]
                                for nm_, _, a0, b0 in base[t].parts:
                                    g = bt[a0:b0]
                                    m_ = nd[g]
                                    if m_.any():
                                        wv = ((win[g] == 1 - t).float() + 0.5 * (win[g] == -1).float())[m_]
                                        c = spar_cnt.get(nm_, [0.0, 0])
                                        spar_cnt[nm_] = [c[0] + float(wv.sum()), c[1] + int(m_.sum())]
                dn |= nd
            buf_r[k] = torch.cat([rew[0][L[0]], rew[1][L[1]]])
            buf_d[k] = torch.cat([dn[L[0]], dn[L[1]]]).float()
            decisions += R
        t_roll = time.time() - t0
        # Q(λ) の目標
        with torch.no_grad():
            G_ = buf_q[T]
            tgt = torch.zeros(T, R, device=dev)
            for k in reversed(range(T)):
                nb = 1 - buf_d[k]
                G_ = buf_r[k] + a.gamma * nb * (a.lam * G_ + (1 - a.lam) * buf_q[k + 1])
                tgt[k] = G_
        F = buf_f[:T].reshape(T * R, D)
        A = buf_a.reshape(T * R, 3, 3)
        Y = tgt.reshape(T * R)
        tot = T * R
        mbs = tot // a.mb
        losses = []
        for ep in range(a.epochs):
            perm = torch.randperm(tot, device=dev)
            for i in range(a.mb):
                ix = perm[i * mbs:(i + 1) * mbs]
                v, parts = net(F[ix])
                q = Q.QNet.value_of(v, parts, A[ix])
                loss = torch.nn.functional.smooth_l1_loss(q, Y[ix], beta=2.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                losses.append(loss.item())
        # 次の巡回のため、最後の特徴量を作り直す必要はない（次の巡回の最初で作る）
        it += 1
        if it % a.tgt_every == 0:
            tnet.load_state_dict(net.state_dict())
        # 新しい重みで最後の状態の選択肢を出すため、prev はそのまま
        if it % a.snap_every == 0:
            pool.append({k_: v_.detach().clone() for k_, v_ in net.state_dict().items()})
            if len(pool) > 60:
                pool.pop(0)
        if it % 10 == 0:
            reassign()
        if a.spar and it % a.spar_every == 0:
            if a.spar_mode == 'all':
                for t in range(2):
                    sz_ = base[t].sizes()
                    for nm_, v_ in base[t].ms.items():
                        spar_slow[nm_] = 1000 * v_ / max(1, acts_calls[0] // 2) / sz_[nm_]
                    base[t].ms = {k_: 0.0 for k_ in base[t].ms}
                acts_calls[0] = 0
                for nm_ in list(spar_cnt):
                    wsum, cn = spar_cnt[nm_]
                    spar_win[nm_] = (wsum + 0.4 * 20) / (cn + 20)      # 事前 0.4 を 20 試合ぶん
                log('練習相手の勝率', json.dumps({k_: [round(spar_win.get(k_, -1), 3), round(spar_cnt.get(k_, [0, 0])[1]), round(spar_slow.get(k_, 0), 3)] for k_ in sorted(spar_win)}, ensure_ascii=False))
                for nm_ in spar_cnt:
                    spar_cnt[nm_] = [spar_cnt[nm_][0] * 0.85, spar_cnt[nm_][1] * 0.85]
            log('練習相手の割り当て', spar_swap())
        if it % 5 == 0:
            el = time.time() - t_start
            bbn = stats['bb_w'] + stats['bb_l'] + stats['bb_d']
            pln = stats['pl_w'] + stats['pl_l'] + stats['pl_d']
            log(f'it {it} {el / 3600:.2f}h dec {decisions / 1e6:.1f}M roll {t_roll:.1f}s loss {sum(losses) / len(losses):.3f} '
                f'q {buf_q.mean().item():.2f} r {buf_r.sum(0).mean().item():.2f} eps {eps_glob:.2f} '
                f'基準戦 {stats["bb_w"]}/{bbn} 引分{stats["bb_d"]} 置き場戦 {stats["pl_w"]}/{pln} 引分{stats["pl_d"]} 置き場{len(pool)}')
            for k_ in stats:
                stats[k_] = 0
        if time.time() - last_eval > a.eval_min * 60:
            res = evaluate()
            last_eval = time.time()
            log('評価', it, json.dumps(res, ensure_ascii=False))
            torch.save(net.state_dict(), os.path.join(out, 'latest.pt'))
            torch.save(net.state_dict(), os.path.join(out, f'ck_{it:06d}.pt'))
            sc = res['基準']
            if sc >= best:
                best = sc
                torch.save(net.state_dict(), os.path.join(out, 'best_bb.pt'))
    torch.save(net.state_dict(), os.path.join(out, 'latest.pt'))
    res = evaluate()
    log('最終評価', it, json.dumps(res, ensure_ascii=False))
    log('終わり', f'{(time.time() - t_start) / 3600:.2f}h')


if __name__ == '__main__':
    main()
