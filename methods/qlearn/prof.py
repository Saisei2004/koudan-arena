import sys, time, os
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import api, venv as V, qcore as Q

torch.cuda.set_per_process_memory_fraction(0.28)
dev = torch.device('cuda')
nav = api.Nav(dev)
geo = Q.Geo(dev, nav)
for N in [int(x) for x in sys.argv[1:]] or [4096]:
    env = V.VecArena(N, dev)
    prev = torch.full((N, 3, 3), -1, dtype=torch.long, device=dev)
    opt = torch.randint(0, 4, (N, 3, 3), device=dev)
    net = Q.QNet().to(dev)
    bb = api.BaselineBot(N, dev, nav=nav)

    def tm(name, f, k=10):
        f()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(k):
            r = f()
        torch.cuda.synchronize()
        print(N, name, f'{(time.time() - t0) / k * 1000:.1f} ms')
        return r
    obs = tm('observe', lambda: api.observe(env, 0))
    f = tm('features', lambda: Q.features(obs, prev, geo))
    tm('net', lambda: net(f))
    a = tm('control', lambda: Q.control(obs, opt, geo))
    tm('baseline', lambda: bb.act(obs))
    ea = api.to_env_actions(a, 0, N, dev)
    tm('step', lambda: env.step(api.merge(ea, ea, env)))
