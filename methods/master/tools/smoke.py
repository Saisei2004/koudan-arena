import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, HERE)
import torch, api, venv as V
from ev import load_file
n = 64
pol = load_file(os.path.join(HERE, '..', 'policy.py'), n, 'cuda')
import importlib
mod = type(pol)
pol2 = mod(n, 'cuda', param_batch=[{}, {'zone_w': 3.0}, {'w_danger': [0.0, 0.0, 0.0]}, {'lead': 0.5}])
env = V.VecArena(n, 'cuda', seed=0)
for i in range(300):
    o0, o1 = api.observe(env, 0), api.observe(env, 1)
    a0 = api.to_env_actions(pol.act(o0), 0, n, env.dev)
    a1 = api.to_env_actions(pol2.act(o1), 1, n, env.dev)
    env.step(api.merge(a0, a1, env))
torch.cuda.synchronize(); t0 = time.perf_counter()
for i in range(20): pol.act(o0)
torch.cuda.synchronize(); print('ok act ms', (time.perf_counter() - t0) / 20 * 1000, 'kills', env.kills.sum().item())
