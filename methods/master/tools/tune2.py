"""練習相手 A〜G への成績で数値を山登り（相手は黒箱）。
1 世代: 王者＋変異 M 個を同じまとめ計算に入れ、相手 2 人と左右入れ替えで G 試合ずつ。
上位 top 個を王者と一緒に相手 4 人と G2 試合ずつで確かめ直し、王者を上回れば交代。
採点 = 勝ち点 + ゲージ差/200（ほぼ全敗の段階でも差が出るように）。
"""
import argparse, json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tune import SPACE, mutate, batch_vs, load_file, torch  # noqa
SP = os.environ.get('ARENA_SPAR', os.path.expanduser('~/arena/sparring'))
sys.path.insert(0, SP)
from load_opponent import load_opponent, list_opponents  # noqa


def key(s, g):
    return s + g / 200


def vs_pool(cls, sets, opps, G, seed, dev):
    tot = [0.0] * len(sets)
    per = {}
    for j, path in enumerate(opps):
        try:
            sc, gd = batch_vs(cls, sets, lambda n, p=path: load_opponent(p, n, dev), G, seed + 17 * j, dev)
        except Exception as e:  # 入れ替え中など
            print('skip', path, e, flush=True)
            continue
        per[os.path.basename(path)] = [round(s, 3) for s in sc]
        for i in range(len(sets)):
            tot[i] += key(sc[i], gd[i]) / len(opps)
        torch.cuda.empty_cache()
    return tot, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='run2')
    ap.add_argument('--M', type=int, default=15)
    ap.add_argument('--G', type=int, default=16)
    ap.add_argument('--G2', type=int, default=48)
    ap.add_argument('--top', type=int, default=3)
    ap.add_argument('--k1', type=int, default=2)
    ap.add_argument('--k2', type=int, default=4)
    ap.add_argument('--start', default=None)
    ap.add_argument('--policy', default=os.path.join(HERE, '..', 'policy.py'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hours', type=float, default=99)
    ap.add_argument('--skip', default='相手C', help='すでに圧勝している相手（カンマ区切り）')
    ap.add_argument('--scale', type=float, default=1.5)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.29)
    dev = 'cuda'
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    base = load_file(a.policy, 8, dev)
    cls = type(base)
    champ = dict(base.P)
    if a.start:
        champ.update(json.load(open(a.start)))
    for i, s in enumerate(SPACE):
        SPACE[i] = (s[0], s[1], s[2] * a.scale, s[3], s[4])
    log = open(os.path.join(a.out, 'log.jsonl'), 'a')
    t_start, gen = time.time(), 0
    while time.time() - t_start < a.hours * 3600:
        gen += 1
        t0 = time.time()
        opps = [o for o in list_opponents('master') if os.path.basename(o) not in a.skip.split(',')]
        o1 = rng.sample(opps, min(a.k1, len(opps)))
        muts = [mutate(champ, rng, rng.choice([1, 2, 3, 4, 6])) for _ in range(a.M)]
        sets = [champ] + [m[0] for m in muts]
        k1, per1 = vs_pool(cls, sets, o1, a.G, 1000 * gen + a.seed, dev)
        order = sorted(range(1, len(sets)), key=lambda i: -k1[i])[:a.top]
        o2 = o1 + rng.sample([o for o in opps if o not in o1], min(a.k2 - len(o1), len(opps) - len(o1)))
        sets2 = [champ] + [sets[i] for i in order]
        k2, per2 = vs_pool(cls, sets2, o2, a.G2, 500000 + 1000 * gen + a.seed, dev)
        best = max(range(1, len(sets2)), key=lambda i: k2[i])
        accept = k2[best] > k2[0] + 0.02
        rec = dict(gen=gen, t=round(time.time() - t0), opp1=[os.path.basename(o) for o in o1],
                   k1_champ=round(k1[0], 3), k1=[round(x, 3) for x in k1[1:]],
                   top=[(muts[i - 1][1], round(k2[j + 1], 3)) for j, i in enumerate(order)],
                   k2_champ=round(k2[0], 3), per2=per2, accept=accept)
        if accept:
            champ = sets2[best]
            json.dump(champ, open(os.path.join(a.out, f'champ_{gen:03d}.json'), 'w'), ensure_ascii=False, indent=1)
            json.dump(champ, open(os.path.join(a.out, 'champ.json'), 'w'), ensure_ascii=False, indent=1)
        log.write(json.dumps(rec, ensure_ascii=False) + '\n')
        log.flush()


if __name__ == '__main__':
    main()
