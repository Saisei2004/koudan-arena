"""m2 用の評価係: 新しい重みを練習相手 A〜G と戦わせ、平均勝率が最良を上回れば submit.pt に写す
  python evalw2.py runs/m2 [n]"""
import glob, json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalw, api, torch  # noqa
for c in (os.path.join(HERE, '..', '..', 'sparring'), os.path.expanduser('~/arena/sparring')):
    if os.path.exists(os.path.join(c, 'load_opponent.py')):
        sys.path.insert(0, os.path.abspath(c)); break
from load_opponent import load_opponent, list_opponents  # noqa
run = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 32
torch.cuda.set_per_process_memory_fraction(0.15)
nav = api.Nav('cuda')
base = api.BaselineBot(n, nav=nav)
state = os.path.join(run, 'eval2.json')
done = json.load(open(state)) if os.path.exists(state) else {}
best = max([v['score'] for v in done.values() if v.get('taken')] + [float(os.environ.get('BEST','0.62'))])
opps = [load_opponent(p, n, 'cuda') for p in list_opponents('imitation')]
names = [os.path.basename(p) for p in list_opponents('imitation')]
while True:
    cks = sorted(glob.glob(os.path.join(run, 'rl_*.pt')), key=lambda p: int(p.split('_')[-1][:-3]))
    todo = [p for p in cks if os.path.basename(p) not in done]
    if not todo:
        time.sleep(60); continue
    p = todo[-1]
    tmp = p + '.eval'; shutil.copy(p, tmp)
    pol = evalw.NetPol(tmp, n, nav)
    t0 = time.time()
    ws = [evalw.wr(pol, o, n, 900 + len(done)) for o in opps]
    wb = evalw.wr(pol, base, n, 77)
    sc = sum(ws) / len(ws)
    taken = sc > best + 0.01 and wb > 0.9
    done[os.path.basename(p)] = {'score': sc, 'base': wb, 'each': dict(zip(names, ws)), 'taken': taken}
    msg = f"{time.strftime('%H:%M')} {os.path.basename(p)} 練習相手平均 {sc:.3f} (" + ' '.join(f'{x:.2f}' for x in ws) + f") 基準 {wb:.2f}"
    if taken:
        best = sc
        shutil.copy(tmp, os.path.join(HERE, 'submit.pt.tmp')); os.replace(os.path.join(HERE, 'submit.pt.tmp'), os.path.join(HERE, 'submit.pt'))
        msg += ' ★ submit.pt を更新'
    os.remove(tmp)
    print(msg, flush=True)
    json.dump(done, open(state, 'w'), ensure_ascii=False, indent=1)
