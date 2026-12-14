"""リーグ戦（AlphaStar 方式）の学習。1 つのプロセスで 3 種類の学習者を同時に育てる。

  本命 M        : 35% 自分（今の自分）と、50% リーグ全員から PFSP、15% 本命つぶし係（の過去）から PFSP
  本命つぶし ME : 今の本命だけを相手にする（勝てなさすぎるときは本命の過去も混ぜる）。
                  本命に 7 割勝てたら（または時間切れで）リーグに登録して、基準の重みに戻す
  リーグつぶし LE: リーグ全員から PFSP。全体に 7 割勝てたら（または時間切れで）登録し、25% で基準に戻す
  PFSP の重み    : (1 - 勝率)^2 ＋ 少し（勝ちにくい相手ほど多く当たる）
  リーグの最初   : 基準ボット・でたらめ・手書き作戦 5 種

  python train_league.py --core ~/arena/core --out runs/r1 --hours 16
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--core', default=os.path.join(HERE, '..', '..'))
ap.add_argument('--out', default=os.path.join(HERE, 'runs', 'test'))
ap.add_argument('--sizes', default='4096,2048,2048')     # M, ME, LE の同時試合数
ap.add_argument('--group', type=int, default=256)
ap.add_argument('--T', type=int, default=32)
ap.add_argument('--hours', type=float, default=16.0)
ap.add_argument('--mem', type=float, default=0.29)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--target_kl', type=float, default=0.015)
ap.add_argument('--epochs', type=int, default=3)
ap.add_argument('--mb', type=int, default=4)
ap.add_argument('--gamma', type=float, default=0.995)
ap.add_argument('--lam', type=float, default=0.95)
ap.add_argument('--ent', type=float, default=0.01)
ap.add_argument('--snap_min', type=float, default=30.0)
ap.add_argument('--exp_timeout_min', type=float, default=150.0)
ap.add_argument('--me_timeout_min', type=float, default=75.0)
ap.add_argument('--eval_min', type=float, default=45.0)
ap.add_argument('--group_decisions', type=int, default=1500)   # 1 つの組が同じ相手と戦う長さ（判断の回数）
ap.add_argument('--resume', action='store_true')
ap.add_argument('--reset_me_now', action='store_true')
ap.add_argument('--init', default='')                 # 出発点の重み（bc.py の結果）
ap.add_argument('--value_warmup', type=int, default=15)   # 最初は価値だけ学ぶ回数
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--max_iters', type=int, default=0)
ap.add_argument('--spar', default='')                 # 練習相手の置き場（~/arena/sparring）。黒箱の対戦相手としてだけ使う
ap.add_argument('--spar_me', default='league')
ap.add_argument('--spar_max', type=int, default=8)    # 練習相手と戦う組の上限（遅い相手で学習が止まらないように）
ap.add_argument('--spar_per', type=int, default=1)
ap.add_argument('--spar_pow', type=float, default=2.0)
ap.add_argument('--spar_frac_le', type=float, default=0.0)
ap.add_argument('--spar_frac', type=float, default=0.2)  # 本命が練習相手を選ぶ割合
args = ap.parse_args()

sys.path.insert(0, os.path.abspath(args.core))
sys.path.insert(0, HERE)
import api  # noqa: E402
import venv as V  # noqa: E402
import league_core as LC  # noqa: E402
import scripted as SC  # noqa: E402

os.makedirs(args.out, exist_ok=True)
dev = torch.device('cuda')
torch.cuda.set_per_process_memory_fraction(args.mem)
torch.manual_seed(args.seed)
random.seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
LOG = open(os.path.join(args.out, 'log.jsonl'), 'a')
T0 = time.time()


def log(**kw):
    kw['h'] = round((time.time() - T0) / 3600, 3)
    LOG.write(json.dumps(kw, ensure_ascii=False) + '\n')
    LOG.flush()


nav = LC.FastNav(dev)
core = LC.Core(dev, nav)
apinav = api.Nav(dev)
REPEAT = 2
sizes = [int(x) for x in args.sizes.split(',')]
NAMES = ['M', 'ME', 'LE']
NT = sum(sizes)
starts = np.cumsum([0] + sizes)
SL = {nm: slice(int(starts[i]), int(starts[i + 1])) for i, nm in enumerate(NAMES)}
env = V.VecArena(NT, dev, seed=args.seed)
side = (torch.arange(NT, device=dev) % 2) == 1          # 学習者がオレンジ側
Lt = side.long()


class Learner:
    def __init__(self, name):
        self.name = name
        self.net = LC.Net().to(dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, eps=1e-5)
        self.sl = SL[name]
        self.n = sizes[NAMES.index(name)]
        self.gen = 0
        self.t_reset = time.time()
        self.updates = 0

    def reset_to(self, sd):
        if sd is None:
            self.net = LC.Net().to(dev)
        else:
            self.net.load_state_dict(sd)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, eps=1e-5)
        self.t_reset = time.time()
        self.gen += 1


L = {nm: Learner(nm) for nm in NAMES}
# ---------- リーグ ----------
league = {}      # key -> dict(kind, sd, owner)
for plan in SC.PLANS:
    league[f'script_{plan}'] = dict(kind='script', plan=plan, owner='fixed')
league['baseline'] = dict(kind='baseline', owner='fixed')
league['random'] = dict(kind='random', owner='fixed')
payoff = {nm: {} for nm in NAMES}      # learner -> key -> [ema 勝率, 試合数]
since_reset = {nm: {} for nm in NAMES}  # ME/LE の今の世代での成績
base_sd = None
counters = dict(M=0, ME=0, LE=0)
last_snap = time.time()
last_eval = time.time() - args.eval_min * 60 + 10 * 60   # 最初の評価は 10 分後
total_steps = 0
it = 0


def cpu_sd(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def save_ckpt():
    ck = dict(learners={nm: dict(net=L[nm].net.state_dict(), opt=L[nm].opt.state_dict(), gen=L[nm].gen) for nm in NAMES},
              league=league, payoff=payoff, base_sd=base_sd, counters=counters, total_steps=total_steps, it=it,
              elapsed=time.time() - T0)
    tmp = os.path.join(args.out, 'ckpt.tmp')
    torch.save(ck, tmp)
    os.replace(tmp, os.path.join(args.out, 'ckpt.pt'))
    torch.save({'net': L['M'].net.state_dict()}, os.path.join(args.out, 'main_latest.pt'))


if args.init and not args.resume:
    sd0 = torch.load(args.init, map_location=dev)['net']
    sd0 = {k: v for k, v in sd0.items() if not k.startswith('v.')}
    for nm in NAMES:
        L[nm].net.load_state_dict(sd0, strict=False)
    base_sd = cpu_sd(L['M'].net)
    log(event='init', path=args.init)

if args.resume and os.path.exists(os.path.join(args.out, 'ckpt.pt')):
    ck = torch.load(os.path.join(args.out, 'ckpt.pt'), map_location=dev, weights_only=False)
    for nm in NAMES:
        L[nm].net.load_state_dict(ck['learners'][nm]['net'])
        L[nm].opt.load_state_dict(ck['learners'][nm]['opt'])
        L[nm].gen = ck['learners'][nm]['gen']
    league, payoff, base_sd, counters = ck['league'], ck['payoff'], ck['base_sd'], ck['counters']
    total_steps, it = ck['total_steps'], ck['it']
    T0 = time.time() - ck['elapsed']
    log(event='resume', it=it)


def latest_main_sd():
    """本命つぶし係の出発点: 一番新しい本命の写し（なければ出発点の重み）"""
    ms = sorted(k for k in league if league[k]['owner'] == 'M')
    return league[ms[-1]]['sd'] if ms else base_sd


def pget(nm, key):
    return payoff[nm].get(key, [0.5, 0])


def pupdate(nm, key, outcome):
    e = payoff[nm].setdefault(key, [0.5, 0])
    e[1] += 1
    a = max(0.01, 1.0 / e[1])
    e[0] += a * (outcome - e[0])
    s = since_reset[nm].setdefault(key, [0, 0])
    s[0] += outcome
    s[1] += 1


def pfsp(nm, keys, pw=2.0):
    if not keys:
        return None
    w = np.array([(1 - pget(nm, k)[0]) ** pw + 0.02 for k in keys])
    return random.choices(keys, weights=w / w.sum())[0]


def spar_keys():
    return [k for k in league if league[k]['kind'] == 'spar' and not league[k].get('bad')]


def choose_opp(nm):
    k = _choose_opp(nm)
    if k in league and league[k]['kind'] == 'spar':
        cnt = {}
        for g in groups:
            if g['key'] in league and league[g['key']]['kind'] == 'spar':
                cnt[g['key']] = cnt.get(g['key'], 0) + 1
        if sum(cnt.values()) >= args.spar_max:
            k = pfsp(nm, [x for x in league if league[x]['kind'] != 'spar' and not league[x].get('bad')])
        elif cnt.get(k, 0) >= args.spar_per:      # 1 人の練習相手は同時に spar_per 組まで
            free = [x for x in spar_keys() if cnt.get(x, 0) < args.spar_per]
            k = pfsp(nm, free, args.spar_pow) if free else pfsp(nm, [x for x in league if league[x]['kind'] != 'spar' and not league[x].get('bad')])
    return k


def _choose_opp(nm):
    r = random.random()
    allk = [k for k in league.keys() if not league[k].get('bad')]
    sk = spar_keys()
    if nm == 'M':
        if sk and r < args.spar_frac:
            return pfsp(nm, sk, args.spar_pow)
        r = random.random()
        if r < 0.35:
            return 'M_live'
        if r < 0.85:
            return pfsp(nm, allk)
        ex = [k for k in allk if league[k]['owner'] == 'ME']
        return pfsp(nm, ex) if ex else pfsp(nm, allk)
    if nm == 'ME':
        if pget('ME', 'M_live')[0] < 0.15 and r < 0.5:
            ms = [k for k in allk if league[k]['owner'] == 'M']
            if ms:
                return pfsp(nm, ms)
        return 'M_live'
    if sk and r < args.spar_frac_le:
        return pfsp(nm, sk, args.spar_pow)
    return pfsp(nm, allk)


if args.reset_me_now:
    L['ME'].reset_to(latest_main_sd())
    log(event='reset', who='ME', to='latest_main', why='restart')

# 組ごとの相手
groups = []
SPAR_MTIME = [0.0]


def spar_refresh():
    """練習相手の配布（MANIFEST）が変わったらリーグに入れ直す。版が変わった相手は成績を消す"""
    if not args.spar:
        return
    mf = os.path.join(args.spar, args.spar_me, 'MANIFEST.json')
    try:
        mt = os.path.getmtime(mf)
        if mt == SPAR_MTIME[0]:
            return
        man = json.load(open(mf, encoding='utf-8'))['opponents']
    except Exception as e:  # noqa: BLE001
        log(event='spar_err', err=str(e)[:200])
        return
    SPAR_MTIME[0] = mt
    for name, info in man.items():
        key = 'spar_' + name
        path = os.path.join(args.spar, args.spar_me, name)
        ver = info.get('version')
        old = league.get(key)
        if old is None or old.get('version') != ver:
            league[key] = dict(kind='spar', path=path, version=ver, owner='fixed')
            for nm in NAMES:
                payoff[nm].pop(key, None)
            log(event='spar', key=key, version=ver)


if args.spar:
    sys.path.insert(0, os.path.abspath(args.spar))
    from load_opponent import load_opponent  # noqa: E402
    spar_refresh()


def spar_attach(g):
    """組に練習相手を割り当てたら、その組の試合数ぶんの相手を作る"""
    g['pol'] = None
    key = g['key']
    if key in league and league[key]['kind'] == 'spar':
        try:
            g['pol'] = load_opponent(league[key]['path'], g['hi'] - g['lo'], dev)
            g['pol'].reset(torch.ones(g['hi'] - g['lo'], dtype=torch.bool, device=dev))
        except Exception as e:  # noqa: BLE001
            league[key]['bad'] = True
            log(event='spar_bad', key=key, err=str(e)[:200])
            g['key'] = pfsp(g['learner'], [x for x in league if league[x]['kind'] != 'spar'])


for nm in NAMES:
    s = SL[nm]
    for g0 in range(s.start, s.stop, args.group):
        groups.append(dict(learner=nm, lo=g0, hi=min(g0 + args.group, s.stop), key=None, left=0))
for i, g in enumerate(groups):
    g['key'] = choose_opp(g['learner'])
    spar_attach(g)
    g['left'] = args.group_decisions * (i + 1) // len(groups) + 50      # ずらして交代させる
env_learner = torch.zeros(NT, dtype=torch.long, device=dev)
env_gid = torch.zeros(NT, dtype=torch.long, device=dev)
for i, g in enumerate(groups):
    env_gid[g['lo']:g['hi']] = i
for i, nm in enumerate(NAMES):
    env_learner[SL[nm]] = i

net_cache = {}


def opp_net(key):
    if key == 'M_live':
        return L['M'].net
    if key not in net_cache:
        n_ = LC.Net().to(dev)
        n_.load_state_dict(league[key]['sd'])
        n_.eval()
        net_cache[key] = n_
    return net_cache[key]


scripts = {plan: SC.Scripted(plan, dev, core) for plan in SC.PLANS}
class _NavShim:      # 学習中だけ基準ボットの道探しを速い版に（同じ距離表）
    direction = staticmethod(nav.direction)


baseline = api.BaselineBot(NT, dev, nav=_NavShim())
randbot = api.RandomBot(NT, dev)


def sel(a, b, m):
    out = {}
    for k, v in a.items():
        if torch.is_tensor(v):
            mm = m.view(-1, *([1] * (v.dim() - 1)))
            out[k] = torch.where(mm, b[k], v)
        else:
            out[k] = v
    return out


def sub(o, idx):
    return {k: (v[idx] if torch.is_tensor(v) else v) for k, v in o.items()}


def mirror_act(a, m):
    """チーム目線の操作 → 環境の座標（m=True はオレンジ側として鏡写し）"""
    sgn = torch.where(m, -1.0, 1.0)[:, None]
    mv = a['move'].float().clone()
    mv[..., 0] = mv[..., 0] * sgn
    aim = torch.where(m[:, None], V.angwrap(math.pi - a['aim'].float()), V.angwrap(a['aim'].float()))
    dd = a['dash_dir'].float().clone()
    dd[..., 0] = dd[..., 0] * sgn
    return dict(move=mv, aim=aim, fire=a['fire'].bool(), ability=a['ability'].bool(), shield=a['shield'].bool(),
                reload=a['reload'].bool(), dash_dir=dd)


def direct_fill(aO, oO, keyidx):
    """基準ボット・でたらめの操作を上書き"""
    for key, idx in keyidx.items():
        kind = league[key]['kind'] if key in league else 'net'
        if kind not in ('baseline', 'random', 'spar'):
            continue
        if kind == 'spar':
            for g in groups:
                if g['key'] != key or g.get('pol') is None:
                    continue
                gi = torch.arange(g['lo'], g['hi'], device=dev)
                o = sub(oO, gi)
                try:
                    a = g['pol'].act(o)
                except Exception as e:  # noqa: BLE001
                    league[key]['bad'] = True
                    log(event='spar_bad', key=key, err=str(e)[:200])
                    g['pol'] = None
                    a = baseline_sub(o)
                fill_one(aO, a, o, gi)
            continue
        o = sub(oO, idx)
        if kind == 'baseline':
            a = baseline.act(o)
        else:
            randbot.n = idx.numel()
            a = randbot.act(o)
        fill_one(aO, a, o, idx)


def baseline_sub(o):
    b = api.BaselineBot(o['self'].shape[0], dev, nav=_NavShim())
    return b.act(o)


def fill_one(aO, a, o, idx):
    if True:
        if 'dash_dir' not in a:
            mv = a['move']
            n_ = mv.norm(dim=-1, keepdim=True)
            pos_face = torch.atan2(o['self'][..., 3], o['self'][..., 2])
            fv = torch.stack([pos_face.cos(), pos_face.sin()], -1)
            a['dash_dir'] = torch.where(n_ > 0.2, mv / n_.clamp(min=1e-9), fv)
        for k in aO:
            aO[k][idx] = a[k].to(aO[k].dtype)


def key_index():
    d = {}
    for g in groups:
        d.setdefault(g['key'], []).append(torch.arange(g['lo'], g['hi'], device=dev))
    return {k: torch.cat(v) for k, v in d.items()}


def play_eval(pol_factory, n=128):
    """本命を基準ボットと戦わせる（左右入れ替え）"""
    a = pol_factory(n)
    b = api.BaselineBot(n, dev, nav=apinav)
    r1 = api.play(a, b, n, seed=777)
    r2 = api.play(a, b, n, seed=778, swap=True)
    return (r1['a_win'] + r2['a_win']) / (2 * n), (r1['draw'] + r2['draw']) / (2 * n)


class NetPol:
    def __init__(self, net, n, greedy=False):
        self.net, self.n, self.greedy = net, n, greedy
        self.ch = torch.zeros(n, 3, LC.NH, dtype=torch.long, device=dev)
        self.k = 0

    def reset(self, mask):
        self.k = 0

    @torch.no_grad()
    def act(self, obs):
        if self.k % REPEAT == 0:
            lg, _ = self.net(core.features(obs))
            self.ch, _ = LC.sample(lg, self.greedy)
        self.k += 1
        return core.low_level(obs, self.ch)


# ---------- 学習の 1 回分の置き場 ----------
T = args.T
F = LC.FEAT
buf = dict(f=torch.zeros(T, NT, F, device=dev), ch=torch.zeros(T, NT, 3, LC.NH, dtype=torch.long, device=dev),
           lp=torch.zeros(T, NT, device=dev), v=torch.zeros(T, NT, device=dev), r=torch.zeros(T, NT, device=dev),
           d=torch.zeros(T, NT, device=dev))
opp_ch = torch.zeros(NT, 3, LC.NH, dtype=torch.long, device=dev)
ep_ret = torch.zeros(NT, device=dev)
fin_ret = {nm: [] for nm in NAMES}
results_recent = {nm: [0, 0, 0] for nm in NAMES}
deadline = T0 + args.hours * 3600
zone_c = torch.tensor([8.0, 5.0], device=dev)


def shaping_coef():
    frac = min(1.0, (time.time() - T0) / (args.hours * 3600))
    return 1.0 - 0.7 * frac


def ppo_update(lr_):
    stats = {}
    for nm in NAMES:
        ln = L[nm]
        s = ln.sl
        f, ch, lp0, v0, r, d = (buf[k][:, s] for k in ('f', 'ch', 'lp', 'v', 'r', 'd'))
        with torch.no_grad():
            _, vlast = ln.net(core_feat_last[s])
            adv = torch.zeros_like(r)
            gae = torch.zeros_like(vlast)
            for t in reversed(range(T)):
                nv = vlast if t == T - 1 else v0[t + 1]
                nonterm = 1.0 - d[t]
                delta = r[t] + args.gamma * nv * nonterm - v0[t]
                gae = delta + args.gamma * args.lam * nonterm * gae
                adv[t] = gae
            ret = adv + v0
        N = T * ln.n
        f, ch, lp0, adv, ret, v0 = f.reshape(N, F), ch.reshape(N, 3, LC.NH), lp0.reshape(N), adv.reshape(N), ret.reshape(N), v0.reshape(N)
        for g_ in ln.opt.param_groups:
            g_['lr'] = lr_
        ent_c = args.ent * (1.0 - 0.6 * min(1.0, (time.time() - T0) / (args.hours * 3600)))
        mbs = N // args.mb
        kl_sum, ent_sum, cnt, vl_sum, cf = 0.0, 0.0, 0, 0.0, 0.0
        stop = False
        for ep in range(args.epochs):
            if stop:
                break
            perm = torch.randperm(N, device=dev)
            for i in range(args.mb):
                if stop:
                    break
                idx = perm[i * mbs:(i + 1) * mbs]
                logits, v = ln.net(f[idx])
                lp, ent = LC.logp_ent(logits, ch[idx])
                a = adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = (lp - lp0[idx]).exp()
                pg = -torch.min(ratio * a, ratio.clamp(1 - 0.2, 1 + 0.2) * a).mean()
                vl = 0.5 * (v - ret[idx]).pow(2).mean()
                pw = 0.0 if it < args.value_warmup else 1.0
                loss = pw * (pg - ent_c * ent.mean()) + 0.5 * vl
                ln.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ln.net.parameters(), 0.5)
                ln.opt.step()
                with torch.no_grad():
                    kl_now = float((lp0[idx] - lp).mean())
                    kl_sum += kl_now
                    if pw > 0 and kl_now > args.target_kl:
                        stop = True
                    cf += float(((ratio - 1).abs() > 0.2).float().mean())
                    ent_sum += float(ent.mean())
                    vl_sum += float(vl)
                cnt += 1
        ln.updates += 1
        stats[nm] = dict(kl=round(kl_sum / cnt, 4), ent=round(ent_sum / cnt, 3), vl=round(vl_sum / cnt, 4), clip=round(cf / cnt, 3))
    return stats


# ---------- 本体 ----------
env.reset()
last_ck = time.time()
last_print = time.time()
core_feat_last = None
while time.time() < deadline and (args.max_iters == 0 or it < args.max_iters):
    t_it = time.time()
    spar_refresh()
    keyidx = key_index()
    for t in range(T):
        o0, o1 = api.observe(env, 0), api.observe(env, 1)
        oL, oO = sel(o0, o1, side), sel(o1, o0, side)
        fL = core.features(oL)
        chL = torch.zeros(NT, 3, LC.NH, dtype=torch.long, device=dev)
        with torch.no_grad():
            for nm in NAMES:
                s = L[nm].sl
                lg, v = L[nm].net(fL[s])
                c, lp = LC.sample(lg)
                chL[s] = c
                buf['lp'][t, s] = lp
                buf['v'][t, s] = v
            buf['f'][t] = fL
            buf['ch'][t] = chL
            need_f = [k for k in keyidx if k == 'M_live' or league[k]['kind'] == 'net']
            fO = core.features(oO) if need_f else None
            for key, idx in keyidx.items():
                kind = 'net' if key == 'M_live' else league[key]['kind']
                if kind == 'net':
                    lg, _ = opp_net(key)(fO[idx])
                    opp_ch[idx] = LC.sample(lg)[0]
                elif kind == 'script':
                    opp_ch[idx] = scripts[league[key]['plan']].choose(sub(oO, idx))
        rew = torch.zeros(NT, device=dev)
        done = torch.zeros(NT, dtype=torch.bool, device=dev)
        for rr in range(REPEAT):
            if rr > 0:
                o0, o1 = api.observe(env, 0), api.observe(env, 1)
                oL, oO = sel(o0, o1, side), sel(o1, o0, side)
            aL = core.low_level(oL, chL)
            aO = core.low_level(oO, opp_ch)
            direct_fill(aO, oO, keyidx)
            eL, eO = mirror_act(aL, side), mirror_act(aO, ~side)
            acts = {}
            for k in eL:
                a_blue, a_or = (eL[k], eO[k])
                # 青 3 人: 学習者が青なら eL、オレンジ 3 人: 学習者がオレンジなら eL
                blue = torch.where(side.view(-1, *([1] * (a_blue.dim() - 1))), a_or, a_blue)
                orng = torch.where(side.view(-1, *([1] * (a_blue.dim() - 1))), a_blue, a_or)
                acts[k] = torch.cat([blue, orng], 1)
            info = env.step(acts, auto_reset=True)
            for g in groups:
                if g.get('pol') is not None:
                    m_ = info['newly_done'][g['lo']:g['hi']]
                    if m_.any():
                        g['pol'].reset(m_)
            total_steps += NT
            dg = info['d_gauge']
            myg = torch.where(side, dg[:, 1], dg[:, 0])
            opg = torch.where(side, dg[:, 0], dg[:, 1])
            k6 = info['d_kills']
            kb, ko = k6[:, :3].sum(1), k6[:, 3:].sum(1)
            myk, opk = torch.where(side, ko, kb), torch.where(side, kb, ko)
            dm = info['dmg']
            db, do = dm[:, :3].sum(1), dm[:, 3:].sum(1)
            mydm, opdm = torch.where(side, do, db), torch.where(side, db, do)
            sc = shaping_coef()
            inz = env.alive & ((env.pos - zone_c).norm(dim=-1) < 1.0)
            zb, zo = inz[:, :3].float().sum(1), inz[:, 3:].float().sum(1)
            myz, opz = torch.where(side, zo, zb), torch.where(side, zb, zo)
            r = sc * ((myg - opg) / 100 + 0.05 * (myk - opk) + 0.0004 * (mydm - opdm) + 0.001 * (myz - opz))
            nd = info['newly_done'] & ~done
            w = info['winner']
            outcome = torch.where(w == Lt, 1.0, torch.where(w == 1 - Lt, 0.0, 0.5))
            r = r + nd.float() * (outcome * 2 - 1)
            rew += torch.where(done, torch.zeros_like(r), r)
            if nd.any():
                ndi = nd.nonzero().flatten()
                oc = outcome[ndi].tolist()
                ln_ = env_learner[ndi].tolist()
                gi_ = env_gid[ndi].tolist()
                for gi, o_, l_ in zip(gi_, oc, ln_):
                    nm = NAMES[l_]
                    pupdate(nm, groups[gi]['key'], o_)
                    results_recent[nm][0 if o_ == 1.0 else (2 if o_ == 0.0 else 1)] += 1
            done |= nd
        ep_ret += rew
        if done.any():
            for i, nm in enumerate(NAMES):
                s = L[nm].sl
                dd = done[s]
                if dd.any():
                    fin_ret[nm] += ep_ret[s][dd].tolist()[:64]
            ep_ret = torch.where(done, torch.zeros_like(ep_ret), ep_ret)
        # 相手の交代（組ごと）
        for g in groups:
            g['left'] -= 1
            if g['left'] <= 0:
                idx = torch.arange(g['lo'], g['hi'], device=dev)
                env.reset(idx)
                # 打ち切り: 価値で埋める
                rew[idx] += torch.where(done[idx], torch.zeros_like(rew[idx]), args.gamma * buf['v'][t, idx])
                done[idx] = True
                ep_ret[idx] = 0
                g['key'] = choose_opp(g['learner'])
                spar_attach(g)
                g['left'] = args.group_decisions
                keyidx = key_index()
        buf['r'][t] = rew
        buf['d'][t] = done.float()
    o0, o1 = api.observe(env, 0), api.observe(env, 1)
    core_feat_last = core.features(sel(o0, o1, side))
    t_roll = time.time() - t_it
    frac = min(1.0, (time.time() - T0) / (args.hours * 3600))
    st = ppo_update(args.lr * (1.0 - 0.8 * frac))
    it += 1
    # ---------- リーグの管理 ----------
    now = time.time()
    if now - last_snap > args.snap_min * 60:
        counters['M'] += 1
        key = f"M_{counters['M']:03d}"
        league[key] = dict(kind='net', sd=cpu_sd(L['M'].net), owner='M', added=round((now - T0) / 3600, 2))
        last_snap = now
        log(event='snapshot', key=key)
        if base_sd is None and (pget('M', 'baseline')[0] > 0.6 or now - T0 > 2 * 3600):
            base_sd = cpu_sd(L['M'].net)
            log(event='base_set', key=key)
    # 本命つぶし
    me = L['ME']
    sME = since_reset['ME'].get('M_live', [0, 0])
    if (sME[1] >= 3000 and sME[0] / sME[1] > 0.7) or now - me.t_reset > args.me_timeout_min * 60:
        counters['ME'] += 1
        key = f"ME_{counters['ME']:03d}"
        league[key] = dict(kind='net', sd=cpu_sd(me.net), owner='ME', added=round((now - T0) / 3600, 2))
        log(event='snapshot', key=key, winrate=round(sME[0] / max(1, sME[1]), 3), games=sME[1])
        if base_sd is not None:
            me.reset_to(latest_main_sd())
            log(event='reset', who='ME', to='latest_main')
        else:
            me.t_reset = now
        since_reset['ME'] = {}
    # リーグつぶし
    le = L['LE']
    sLE = since_reset['LE']
    tot_n = sum(v[1] for v in sLE.values())
    if tot_n > 0:
        keys = [k for k in sLE if k in league]
        w = np.array([(1 - pget('LE', k)[0]) ** 2 + 0.02 for k in keys]) if keys else np.array([1.0])
        wr = float(sum(wi * sLE[k][0] / max(1, sLE[k][1]) for wi, k in zip(w, keys)) / w.sum()) if keys else 0
    else:
        wr = 0
    if (tot_n >= 4000 and wr > 0.7) or now - le.t_reset > args.exp_timeout_min * 60:
        counters['LE'] += 1
        key = f"LE_{counters['LE']:03d}"
        league[key] = dict(kind='net', sd=cpu_sd(le.net), owner='LE', added=round((now - T0) / 3600, 2))
        log(event='snapshot', key=key, winrate=round(wr, 3), games=tot_n)
        if base_sd is not None and random.random() < 0.25:
            le.reset_to(base_sd if random.random() < 0.5 else latest_main_sd())
            log(event='reset', who='LE')
        else:
            le.t_reset = now
        since_reset['LE'] = {}
    # 記録
    if now - last_print > 60:
        fps = total_steps / max(1, now - T0)
        pm = {k: [round(v[0], 3), v[1]] for k, v in sorted(payoff['M'].items(), key=lambda kv: kv[1][0])[:8]}
        log(it=it, steps=total_steps, fps=round(fps), t_roll=round(t_roll, 2), t_it=round(time.time() - t_it, 2), stats=st,
            res={k: v for k, v in results_recent.items()},
            ret={k: round(float(np.mean(v)), 3) if v else None for k, v in fin_ret.items()},
            M_vs=pm, M_vs_base=[round(x, 3) for x in pget('M', 'baseline')], ME_vs_M=[round(x, 3) for x in pget('ME', 'M_live')],
            league=len(league), shaping=round(shaping_coef(), 3))
        results_recent = {nm: [0, 0, 0] for nm in NAMES}
        fin_ret = {nm: [] for nm in NAMES}
        last_print = now
    if now - last_eval > args.eval_min * 60:
        ev = play_eval(lambda n: NetPol(L['M'].net, n))
        evg = play_eval(lambda n: NetPol(L['M'].net, n, greedy=True))
        log(event='eval', vs_baseline=ev, vs_baseline_greedy=evg)
        torch.save({'net': L['M'].net.state_dict()}, os.path.join(args.out, f'main_eval_{it:06d}.pt'))
        last_eval = time.time()
    if now - last_ck > 15 * 60:
        save_ckpt()
        last_ck = now
save_ckpt()
log(event='end', it=it, steps=total_steps)
