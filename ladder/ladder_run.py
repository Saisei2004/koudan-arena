"""研究室で常駐する定点観測の対戦係。~/arena/submissions/<手法>/<時刻>/READY を見つけたら対戦を組む。
各担当には結果を返さない（~/arena/ladder は担当が見てはいけない場所）。

新しい提出 1 つにつき:
  - 基準ボット
  - 他の各手法の最新の提出（まだ当たっていなければ）
  - 自分の 1 つ前の提出
  - 他の手法の過去の提出から 2 つ（時間をまたいだ強さを比べられるように）
"""
import json
import os
import random
import subprocess
import sys
import time

ROOT = os.path.expanduser('~/arena')
SUB = os.path.join(ROOT, 'submissions')
OUT = os.path.join(ROOT, 'ladder')
PY = os.path.expanduser('~/hns-next/.venv/bin/python')
HERE = os.path.dirname(os.path.abspath(__file__))
N = 10           # 1 組あたり 10 試合 × 左右 = 20 試合（12/14 04:25 16→10、提出の数に審判が追いつかないため）
PAR = 6          # 同時に回す組の数
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, 'matches.jsonl')


def snapshots():
    out = []
    if not os.path.isdir(SUB):
        return out
    for m in sorted(os.listdir(SUB)):
        d = os.path.join(SUB, m)
        if not os.path.isdir(d):
            continue
        for s in sorted(os.listdir(d)):
            p = os.path.join(d, s)
            if os.path.exists(os.path.join(p, 'READY')):
                out.append((m, s, p))
    return out


def done_pairs():
    pairs = set()
    if os.path.exists(LOG):
        for line in open(LOG, encoding='utf-8'):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get('ok'):      # 失敗した組（GPU 故障など）はやり直す
                continue
            pairs.add((r['a'], r['b']))
            pairs.add((r['b'], r['a']))
    return pairs


def plan(snaps, done, seen):
    jobs = []
    by = {}
    for m, s, p in snaps:
        by.setdefault(m, []).append(p)
    for m, s, p in snaps:
        if p in seen:
            continue
        opp = ['builtin:baseline']
        for m2, lst in by.items():
            if m2 != m:
                opp.append(lst[-1])
        mine = by[m]
        i = mine.index(p)
        if i > 0:
            opp.append(mine[i - 1])
        # 12/14 04:25 古い提出との 1 組は外した（審判が追いつかないため）
        for q in opp:
            if (p, q) not in done:
                jobs.append((p, q))
                done.add((p, q))
                done.add((q, p))
        seen.add(p)
    return jobs


def main():
    # 再起動しても、もう対戦を組んだ提出は組み直さない（組み直すと過去の提出 × 最新の相手が大量に増える）
    seen = set()
    if os.path.exists(LOG):
        for line in open(LOG, encoding='utf-8'):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get('ok') and r.get('time', '') < time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time() - 5400)):
                seen.add(r['a'])     # 直近 90 分の提出は組み直す（済んだ組は done_pairs で除かれる）
    running = []
    queue = []
    while True:
        snaps = snapshots()
        queue += plan(snaps, done_pairs() | {(a, b) for a, b in queue} | {(b, a) for a, b in queue}, seen)
        try:   # 同時数は ~/arena/ladder/par.txt で変えられる（GPU の混み具合に合わせる）
            par = int(open(os.path.expanduser('~/arena/ladder/par.txt')).read().strip())
        except Exception:
            par = PAR
        # 新しい提出の対戦から先に回す（グラフの最新が遅れないように。古い提出の対戦は空いたときに片付く）
        queue.sort(key=lambda ab: os.path.basename(ab[0]), reverse=True)
        while queue and len(running) < par:
            a, b = queue.pop(0)
            seed = random.randint(0, 10 ** 6)
            pr = subprocess.Popen([PY, os.path.join(HERE, 'match_one.py'), a, b, str(N), str(seed)],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=os.path.join(ROOT, 'core'))
            running.append((pr, a, b, time.time()))
        still = []
        for pr, a, b, t0 in running:
            if pr.poll() is None and time.time() - t0 < 1800:
                still.append((pr, a, b, t0))
                continue
            if pr.poll() is None:
                pr.kill()
            txt = pr.stdout.read() if pr.stdout else ''
            line = [l for l in txt.splitlines() if l.startswith('RESULT ')]
            if line:
                r = json.loads(line[-1][7:])
            else:
                r = {'a': a, 'b': b, 'ok': False, 'error': 'no result', 'tb': txt[-1500:]}
            r['time'] = time.strftime('%Y-%m-%d %H:%M:%S')
            with open(LOG, 'a', encoding='utf-8') as f:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        running = still
        with open(os.path.join(OUT, 'status.txt'), 'w') as f:
            f.write(f'{time.strftime("%H:%M:%S")} 提出 {len(snaps)}  対戦中 {len(running)}  待ち {len(queue)}\n')
        time.sleep(20)


if __name__ == '__main__':
    main()
