"""学習の途中の重みを順に評価し、一番良いものを submit.pt に写す（研究室で常駐）。
  python evalw.py runs/m1 [n]
評価: 基準ボット・手本と、それぞれ左右入れ替えで n 試合ずつ（決まった手＝最も確率の高い手で）。点数は 2 つの勝率の平均。"""
import glob
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for c in (os.path.join(HERE, '..', '..', 'core'), os.path.join(HERE, '..', '..')):
    if os.path.exists(os.path.join(c, 'api.py')):
        sys.path.insert(0, os.path.abspath(c))
        break
sys.path.insert(0, HERE)
import torch  # noqa

import api  # noqa
from common import Ctx, decode, features  # noqa
from net import Net, HEADS  # noqa
from teacher import Teacher  # noqa


class NetPol:
    def __init__(self, path, n, nav):
        sd = torch.load(path, map_location='cuda')
        self.net = Net(sd.get('h', 384)).cuda().eval()
        self.net.load_state_dict(sd['net'])
        self.nav = nav

    def reset(self, m):
        pass

    @torch.no_grad()
    def act(self, obs):
        c = Ctx(obs, self.nav)
        lg, _ = self.net(features(c))
        return decode(c, {k: lg[k].argmax(-1) for k, _ in HEADS})


def wr(a, b, n, seed):
    r1 = api.play(a, b, n, seed=seed)
    r2 = api.play(a, b, n, seed=seed + 1, swap=True)
    w = r1['a_win'] + r2['a_win']
    d = r1['draw'] + r2['draw']
    return (w + d / 2) / (2 * n)


def main():
    run = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    torch.cuda.set_per_process_memory_fraction(0.1)
    nav = api.Nav('cuda')
    base = api.BaselineBot(n, nav=nav)
    teach = Teacher(n, nav=nav)
    done = {}
    state = os.path.join(run, 'eval.json')
    if os.path.exists(state):
        done = json.load(open(state))
    best = max([v["score"] for v in done.values()] + [0.62])   # 手本そのもの（基準に約 0.77、手本に 0.5）より良いときだけ出す
    seed = 100
    while True:
        cks = sorted(glob.glob(os.path.join(run, 'rl_*.pt')), key=lambda p: int(p.split('_')[-1][:-3]))
        if os.path.exists(os.path.join(run, 'bc.pt')) and os.path.exists(os.path.join(run, 'rl_100.pt')):
            cks = [os.path.join(run, 'bc.pt')] + cks
        todo = [p for p in cks if os.path.basename(p) not in done]
        if not todo:
            time.sleep(60)
            continue
        p = todo[-1] if len(todo) > 2 else todo[0]          # 溜まったら新しいものを優先
        tmp = p + '.eval'
        shutil.copy(p, tmp)
        pol = NetPol(tmp, n, nav)
        t0 = time.time()
        wb = wr(pol, base, n, seed)
        wt = wr(pol, teach, n, seed + 10)
        sc = (wb + wt) / 2
        sub = os.path.join(HERE, 'submit.pt')
        wp = None
        if os.path.exists(sub) and sc >= best - 0.05:
            wp = wr(pol, NetPol(sub, n, nav), n, seed + 20)     # 今の提出用の重みとの直接対決
        done[os.path.basename(p)] = {'base': wb, 'teacher': wt, 'score': sc, 'vs_best': wp, 'sec': time.time() - t0}
        msg = f"{time.strftime('%H:%M')} {os.path.basename(p)} 基準 {wb:.3f} 手本 {wt:.3f} 点 {sc:.3f}" + \
            (f" 今の最良に {wp:.3f}" if wp is not None else '')
        # 入れ替え: まだ提出用が無ければ点で。あれば「今の最良に 55% 以上勝ち、点も大きく落ちない」
        better = (sc > best) if wp is None else (wp >= 0.55 and sc >= best - 0.05)
        if better:
            best = max(best, sc) if wp is None else sc
            shutil.copy(tmp, os.path.join(HERE, 'submit.pt.tmp'))
            os.replace(os.path.join(HERE, 'submit.pt.tmp'), os.path.join(HERE, 'submit.pt'))
            msg += ' ★ submit.pt を更新'
        os.remove(tmp)
        print(msg, flush=True)
        json.dump(done, open(state, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
