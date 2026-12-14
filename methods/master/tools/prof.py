import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, HERE)
import torch, api, venv as V
from ev import load_file
n = 64
pol = load_file(os.path.join(HERE, '..', 'policy.py'), n, 'cuda')
env = V.VecArena(n, 'cuda', seed=0)
bb = api.BaselineBot(n)
for i in range(150):
    o0, o1 = api.observe(env, 0), api.observe(env, 1)
    a0 = api.to_env_actions(pol.act(o0), 0, n, env.dev)
    a1 = api.to_env_actions(bb.act(o1), 1, n, env.dev)
    env.step(api.merge(a0, a1, env))
o0 = api.observe(env, 0)
torch.cuda.synchronize(); t0 = time.perf_counter()
for i in range(20): pol.act(o0)
torch.cuda.synchronize(); print('act ms', (time.perf_counter() - t0) / 20 * 1000)
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for i in range(5): pol.act(o0)
print(prof.key_averages().table(sort_by='cpu_time_total', row_limit=25))
