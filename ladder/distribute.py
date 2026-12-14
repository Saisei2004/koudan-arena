"""練習相手の配布: 各担当に、自分以外の 7 手法それぞれの「いま一番強い途中提出」を名前を伏せて配る。
1 時間に 1 回、審判の点数（Elo）でその時点の最良を配り、替わった相手だけ入れ替える。

手元:   arena2/sparring/<担当>/相手A … 相手G/   （中身は提出物の写し。説明書きなどは除く）
        arena2/sparring/<担当>/MANIFEST.json   （相手ごとの版番号と配った時刻。手法名は書かない）
        arena2/sparring/load_opponent.py         （相手どうしの補助ファイルが混ざらない読み込み）
研究室: ~/arena/sparring_pool/<中身の短いハッシュ>/ に実体、~/arena/sparring/<担当>/相手X → そこへのリンク
"""
import hashlib
import sys
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ARENA = os.path.dirname(HERE)
SUB = os.path.join(ARENA, 'submissions')
SPAR = os.path.join(ARENA, 'sparring')
OUT = os.path.join(HERE, 'out')
STATE = os.path.join(OUT, 'distribute_state.json')
METHODS = ['master', 'ppo', 'league', 'pbt', 'imitation', 'search', 'codeevo', 'qlearn']
LABELS = list('ABCDEFG')
MARGIN = 0     # 12/14 ユーザー指示: 1 時間に 1 回、その時点の最良を配る（差の条件なし）
MIN_GAMES = 64
SKIP = ('README', 'selfcheck', 'source.txt', 'CANDIDATE', 'autosubmit', '.log', '.ps1', '.sh', '.list', 'evalb.py', 'evald.py', 'timing.py')
HOSTS = ['user@gpu-a', 'user@gpu-b']
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=30', '-J', 'jumphost', '-i', os.path.expanduser('~/.ssh/id_ed25519')]
SCP = ['scp', '-q', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=30', '-J', 'jumphost', '-i', os.path.expanduser('~/.ssh/id_ed25519')]

LOADER = '''"""練習相手の読み込み。相手どうし・自分の補助ファイル（同じ名前の model.py など）が混ざらないようにする。
使い方:
    import sys; sys.path.insert(0, <core のフォルダ>)   # api.py のある場所
    from load_opponent import load_opponent, list_opponents
    for path in list_opponents('<あなたの名前>'):
        pol = load_opponent(path, n, 'cuda')               # api.play(自分, pol, n) などで使う
相手の中身（コード）は読まないこと。黒箱の対戦相手としてだけ使う。
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_k = [0]


def list_opponents(me):
    d = os.path.join(HERE, me)
    return [os.path.join(d, x) for x in sorted(os.listdir(d)) if x.startswith('相手') and os.path.exists(os.path.join(d, x, 'policy.py'))]


def manifest(me):
    return json.load(open(os.path.join(HERE, me, 'MANIFEST.json'), encoding='utf-8'))


def load_opponent(path, n, device='cuda'):
    path = os.path.realpath(path)
    _k[0] += 1
    before = set(sys.modules)
    sys.path.insert(0, path)
    try:
        spec = importlib.util.spec_from_file_location(f'opp_{_k[0]}', os.path.join(path, 'policy.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        pol = mod.Policy(n, device)
    finally:
        sys.path.remove(path)
        for k in set(sys.modules) - before:
            f = getattr(sys.modules[k], '__file__', '') or ''
            if os.path.realpath(f).startswith(path):
                sys.modules[f'opp_{_k[0]}_{k}'] = sys.modules.pop(k)
    return pol
'''


def label_for(me, other):
    """担当ごとに固定の並べ替え（手法名が分からないように、担当ごとに違う割り当て）"""
    others = [m for m in METHODS if m != me]
    order = sorted(others, key=lambda m: hashlib.sha256(f'{me}|{m}|arena-sparring'.encode()).hexdigest())
    return LABELS[order.index(other)]


def best_snapshots():
    table = json.load(open(os.path.join(OUT, 'elo.json'), encoding='utf-8'))
    best = {}
    for t in table:
        if t['method'] in METHODS and t['games'] >= MIN_GAMES and os.path.exists(os.path.join(SUB, t['method'], t['snap'], 'READY')):
            if t['method'] not in best or t['elo'] > best[t['method']]['elo']:
                best[t['method']] = t
    return best


def digest(path):
    h = hashlib.sha256()
    for f in sorted(os.listdir(path)):
        if f == 'READY' or f == '__pycache__' or any(s in f for s in SKIP):
            continue
        h.update(f.encode())
        h.update(open(os.path.join(path, f), 'rb').read())
    return h.hexdigest()[:12]


STUB = '''"""練習相手（中身は bundle.zip。開いて読まないこと）。初めて読み込むときにこのフォルダの .x/ へ展開して使う。"""
import importlib.util
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.realpath(__file__))
_k = [0]


def _inner():
    d = os.path.join(HERE, '.x')
    if not os.path.exists(os.path.join(d, 'policy.py')):
        tmp = d + f'.{os.getpid()}'
        with zipfile.ZipFile(os.path.join(HERE, 'bundle.zip')) as z:
            z.extractall(tmp)
        try:
            os.replace(tmp, d)
        except OSError:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
    return d


class Policy:
    def __new__(cls, n, device='cuda'):
        d = _inner()
        _k[0] += 1
        # 呼び出し側がすでに同じ名前の補助ファイル（common.py など）を読み込んでいると、相手がそれを使ってしまう。
        # 読み込みの間だけ、包みの中と同じ名前のものを sys.modules から外しておき、後で戻す。
        mine = {f[:-3] for f in os.listdir(d) if f.endswith('.py')} | {f for f in os.listdir(d) if os.path.isdir(os.path.join(d, f))}
        hidden = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split('.')[0] in mine}
        before = set(sys.modules)
        sys.path.insert(0, d)
        try:
            spec = importlib.util.spec_from_file_location(f'oppin_{id(HERE)}_{_k[0]}', os.path.join(d, 'policy.py'))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.Policy(n, device)
        finally:
            sys.path.remove(d)
            for k in set(sys.modules) - before:
                f = getattr(sys.modules[k], '__file__', '') or ''
                if os.path.realpath(f).startswith(d):
                    sys.modules[f'oppin_{id(HERE)}_{_k[0]}_{k}'] = sys.modules.pop(k)
            sys.modules.update(hidden)       # 呼び出し側の同名モジュールを元に戻す
'''


def copy_clean(src, dst):
    """中身を bundle.zip にまとめ、読み込み用の policy.py だけを外に置く（ファイル名から手法が分からないように）"""
    import zipfile
    tmp = dst + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    if os.path.exists(os.path.join(src, 'bundle.zip')):      # すでに包んだもの（プール）からの写し
        shutil.copy2(os.path.join(src, 'bundle.zip'), os.path.join(tmp, 'bundle.zip'))
    else:
        with zipfile.ZipFile(os.path.join(tmp, 'bundle.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
            for f in os.listdir(src):
                if f == 'READY' or f == '__pycache__' or any(s in f for s in SKIP):
                    continue
                p = os.path.join(src, f)
                if os.path.isfile(p):
                    z.write(p, arcname=f)
    with open(os.path.join(tmp, 'policy.py'), 'w', encoding='utf-8') as f:
        f.write(STUB)
    shutil.rmtree(dst, ignore_errors=True)
    os.replace(tmp, dst)


def run(cmd, timeout=900):
    return subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)


def push_lab(pool_new, links):
    """pool_new: {hash: 手元の写しのパス}, links: [(担当, ラベル, hash)]"""
    for host in HOSTS:
        try:
            if pool_new:
                tmp = os.path.join(tempfile.gettempdir(), 'spar_pool.tgz')
                with tarfile.open(tmp, 'w:gz') as t:
                    for h, p in pool_new.items():
                        t.add(p, arcname=h)
                r = run(SCP + [tmp, f'{host}:/tmp/spar_pool.tgz'])
                if r.returncode:
                    print('配布: 送れない', host, r.stderr[-200:], flush=True)
                    continue
                run(SSH + [host, 'mkdir -p ~/arena/sparring_pool && tar xzf /tmp/spar_pool.tgz -C ~/arena/sparring_pool && rm /tmp/spar_pool.tgz'])
            cmds = ['mkdir -p ~/arena/sparring']
            for me, lab, h in links:
                cmds.append(f'mkdir -p ~/arena/sparring/{me} && ln -sfn ~/arena/sparring_pool/{h} ~/arena/sparring/{me}/相手{lab}')
            cmds.append('cp /tmp/spar_meta/* ~/arena/sparring/ -r 2>/dev/null; true')
            # MANIFEST と読み込み係
            meta = os.path.join(tempfile.gettempdir(), 'spar_meta.tgz')
            with tarfile.open(meta, 'w:gz') as t:
                t.add(os.path.join(SPAR, 'load_opponent.py'), arcname='load_opponent.py')
                for me in METHODS:
                    mf = os.path.join(SPAR, me, 'MANIFEST.json')
                    if os.path.exists(mf):
                        t.add(mf, arcname=f'{me}/MANIFEST.json')
            run(SCP + [meta, f'{host}:/tmp/spar_meta.tgz'])
            cmds = cmds[:-1] + ['tar xzf /tmp/spar_meta.tgz -C ~/arena/sparring && rm /tmp/spar_meta.tgz']
            r = run(SSH + [host, ' && '.join(cmds)])
            if r.returncode:
                print('配布: リンクできない', host, r.stderr[-200:], flush=True)
        except Exception as e:
            print('配布: エラー', host, repr(e), flush=True)


def update():
    os.makedirs(SPAR, exist_ok=True)
    with open(os.path.join(SPAR, 'load_opponent.py'), 'w', encoding='utf-8') as f:
        f.write(LOADER)
    state = json.load(open(STATE, encoding='utf-8')) if os.path.exists(STATE) else {'given': {}, 'pool': {}}
    best = best_snapshots()
    changed = []
    for m, t in best.items():
        cur = state['given'].get(m)
        if cur is None or cur['snap'] != t['snap']:
            changed.append(m)
        # 配っている版の今の点数を覚えておく（付け直しで動くため）
        if cur is not None:
            for row in json.load(open(os.path.join(OUT, 'elo.json'), encoding='utf-8')):
                if row['method'] == m and row['snap'] == cur['snap']:
                    cur['elo_now'] = row['elo']
    if not changed:
        json.dump(state, open(STATE, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        return []
    now = time.strftime('%Y-%m-%d %H:%M')
    pool_new = {}
    for m in changed:
        t = best[m]
        src = os.path.join(SUB, m, t['snap'])
        h = digest(src)
        pdir = os.path.join(OUT, 'sparring_pool', h)
        if not os.path.exists(pdir):
            copy_clean(src, pdir)
        if h not in state['pool']:
            pool_new[h] = pdir
            state['pool'][h] = m
        prev = state['given'].get(m, {})
        state['given'][m] = {'snap': t['snap'], 'elo': t['elo'], 'hash': h, 'at': now, 'version': prev.get('version', 0) + 1}
    links = []
    for me in METHODS:
        d = os.path.join(SPAR, me)
        os.makedirs(d, exist_ok=True)
        man = {'updated': now, 'opponents': {}}
        for m in METHODS:
            if m == me or m not in state['given']:
                continue
            g = state['given'][m]
            lab = label_for(me, m)
            if m in changed or not os.path.exists(os.path.join(d, f'相手{lab}')):
                copy_clean(os.path.join(OUT, 'sparring_pool', g['hash']), os.path.join(d, f'相手{lab}'))
            man['opponents'][f'相手{lab}'] = {'version': g['version'], 'given_at': g['at']}
            links.append((me, lab, g['hash']))
        man['opponents'] = dict(sorted(man['opponents'].items()))
        json.dump(man, open(os.path.join(d, 'MANIFEST.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    # 研究室のプールに無いものは全部送る（初回）
    for h, m in state['pool'].items():
        if h not in pool_new and not state.get('pushed', {}).get(h):
            pool_new[h] = os.path.join(OUT, 'sparring_pool', h)
    push_lab(pool_new, links)
    state.setdefault('pushed', {}).update({h: True for h in pool_new})
    json.dump(state, open(STATE, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(now, '練習相手を配り直し:', ', '.join(f'{m}→{best[m]["snap"]}' for m in changed), flush=True)
    return changed


def refresh_stubs():
    """配布済みの入口（policy.py）だけを新しい版に書き直す。手元と研究室の両方"""
    for me in METHODS:
        d = os.path.join(SPAR, me)
        if not os.path.isdir(d):
            continue
        for x in os.listdir(d):
            if x.startswith('相手'):
                open(os.path.join(d, x, 'policy.py'), 'w', encoding='utf-8').write(STUB)
    pool = os.path.join(OUT, 'sparring_pool')
    for h in os.listdir(pool):
        open(os.path.join(pool, h, 'policy.py'), 'w', encoding='utf-8').write(STUB)
    tmp = os.path.join(tempfile.gettempdir(), 'stub.py')
    open(tmp, 'w', encoding='utf-8').write(STUB)
    for host in HOSTS:
        run(SCP + [tmp, f'{host}:/tmp/stub.py'])
        r = run(SSH + [host, 'for d in ~/arena/sparring_pool/*/; do cp /tmp/stub.py $d/policy.py; done; ls ~/arena/sparring_pool | wc -l'])
        print(host, r.stdout.strip(), r.stderr[-200:])


if __name__ == '__main__':
    if 'refresh' in sys.argv:
        refresh_stubs()
        raise SystemExit
    print(update())
