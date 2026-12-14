"""候補を「単体で動く選手」に組み立てる。

  python build.py <候補> <出力フォルダ>      # policy.py・codeevo_common.py・nav_codeevo.pt を置く
  python build.py <候補> --entry             # entries/codeevo/policy.py（提出物）を作る
  python build.py <候補> --submit            # submissions/codeevo/<YYYYMMDD-HHMM>/ に途中提出（最後に READY）

他の手法と同じ 1 つのプロセスで読まれても名前がぶつからないよう、共通の道具は codeevo_common という名前で写す。
"""
import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CANDS = os.path.join(HERE, 'cands')
ARENA = os.path.abspath(os.path.join(HERE, '..', '..'))


def flatten(name):
    js = os.path.join(CANDS, name + '.json')
    if os.path.exists(js):
        c = json.load(open(js, encoding='utf-8'))
        base, p = flatten(c['base'])
        p = dict(p)
        p.update(c.get('params', {}))
        return base, p
    return name, {}


def policy_source(name):
    base, params = flatten(name)
    src = open(os.path.join(CANDS, base + '.py'), encoding='utf-8').read()
    src = src.replace('sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))',
                      'sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))')
    src = src.replace('from common import', 'from codeevo_common import')
    assert 'from codeevo_common import' in src, '共通の道具の読み込みが見つからない'
    head = f'# codeevo の提出物。元の候補: {name}（コード {base} ＋ 数の調整 {len(params)} 個）。build.py で自動生成。\n'
    tail = f'\n\n# ---- 進化で決まった数 ----\nPARAMS.update({json.dumps(params, ensure_ascii=False)})\n' if params else ''
    return head + src + tail


def build(name, out):
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, 'policy.py'), 'w', encoding='utf-8').write(policy_source(name))
    shutil.copy(os.path.join(HERE, 'common.py'), os.path.join(out, 'codeevo_common.py'))
    nav = os.path.join(HERE, 'nav_codeevo.pt')
    if os.path.exists(nav) and os.path.abspath(out) != HERE:
        shutil.copy(nav, os.path.join(out, 'nav_codeevo.pt'))
    open(os.path.join(out, 'CANDIDATE.txt'), 'w', encoding='utf-8').write(name + '\n')


def check(out, n=8):
    """そのフォルダだけで Policy が動くか（別プロセスで確かめる）"""
    import subprocess
    code = ('import importlib.util,sys,torch;'
            f'sys.path.insert(0, r"{ARENA}");import api;'
            f'spec=importlib.util.spec_from_file_location("p", r"{os.path.join(out, "policy.py")}");'
            f'sys.path.insert(0, r"{out}");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);'
            f'p=m.Policy({n},"cuda");b=api.BaselineBot({n});r=api.play(p,b,{n},max_steps=60);print("ok",r["steps"])')
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=os.path.dirname(out))
    return r.returncode == 0 and 'ok' in r.stdout, (r.stdout + r.stderr)[-1500:]


def submit(name):
    ts = time.strftime('%Y%m%d-%H%M')
    out = os.path.join(ARENA, 'submissions', 'codeevo', ts)
    build(name, out)
    ok, msg = check(out)
    if not ok:
        raise RuntimeError('提出物が動かない: ' + msg)
    open(os.path.join(out, 'READY'), 'w').close()
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('out', nargs='?')
    ap.add_argument('--entry', action='store_true')
    ap.add_argument('--submit', action='store_true')
    a = ap.parse_args()
    if a.submit:
        print(submit(a.name))
    elif a.entry:
        build(a.name, HERE)
        print(check(HERE))
    else:
        build(a.name, a.out)
        print(check(a.out))
