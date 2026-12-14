"""自分と対戦する PPO（ppo）の大会用の選手。

注意機構＋GRU の方策（見えるものだけを入力）で 3 人を動かす。判断は 0.1 秒（2 ステップ）ごと、
その間は同じ操作を続ける（学習のときと同じ）。重みは weights.pt。
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ppo_feat as FT  # noqa: E402
import ppo_model as M  # noqa: E402

SKIP = 2


class Policy:
    name = 'ppo'

    def __init__(self, n, device='cuda', weights=None, greedy=True):
        self.n, self.dev = n, torch.device(device)
        self.g = FT.Geo(self.dev)
        self.net = M.ActorCritic().to(self.dev)
        sd = torch.load(weights or os.path.join(HERE, 'weights.pt'), map_location=self.dev, weights_only=False)
        if isinstance(sd, dict) and 'net' in sd:
            sd = sd['net']
        self.net.load_state_dict(sd)
        self.net.eval()
        self.greedy = greedy
        self.role = torch.arange(3, device=self.dev).repeat(n)
        self.h = torch.zeros(n * 3, M.H, device=self.dev)
        self.cnt = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.cache = None

    def reset(self, mask):
        mask = mask.to(self.dev)
        self.cnt = torch.where(mask, 0, self.cnt)
        m3 = mask.repeat_interleave(3)
        self.h = torch.where(m3[:, None], 0.0, self.h)

    @torch.no_grad()
    def act(self, obs):
        n = self.n
        dec = (self.cnt % SKIP) == 0
        if self.cache is None or bool(dec.any()):
            f, aux = FT.build(obs, self.g)
            ff = {k: v.reshape(-1, *v.shape[2:]) for k, v in f.items()}
            logits, hn = self.net.pi_step(ff, self.h)
            d3 = dec.repeat_interleave(3)
            self.h = torch.where(d3[:, None], hn, self.h)
            a, _ = M.sample(logits, aux['aim_ok'].reshape(n * 3, -1), self.role, greedy=self.greedy)
            new = FT.decode(a.view(n, 3, 6), aux, self.g)
            if self.cache is None:
                self.cache = new
            else:
                self.cache = {k: torch.where(dec.view(n, *([1] * (v.dim() - 1))), v, self.cache[k])
                              for k, v in new.items()}
        self.cnt = self.cnt + 1
        return dict(self.cache)
