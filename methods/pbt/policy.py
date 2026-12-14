"""集団学習（pbt）の選手。集団の中で一番強かった個体の重み（weights.pt）を読み込んで動く。
obs だけを使う。2 手（0.1 秒）に 1 回ネットで選び、狙い・道探しは毎手やり直す。"""
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
import pbt_feat as PF  # noqa: E402
import pbt_net as PN  # noqa: E402

REP = 2
GREEDY = False


class Policy:
    name = 'pbt'

    def __init__(self, n, device='cuda'):
        self.n, self.dev = n, torch.device(device)
        ck = torch.load(os.path.join(HERE, 'weights.pt'), map_location=self.dev)
        self.p = {k: v.to(self.dev).float() for k, v in ck['params'].items()}
        self.greedy = ck.get('greedy', GREEDY)
        self.feat = PF.Feat(self.dev)
        self.hold = torch.zeros(n, 3, 7, dtype=torch.long, device=self.dev)
        self.cnt = torch.zeros(n, dtype=torch.long, device=self.dev)

    def reset(self, mask):
        self.cnt[mask.to(self.dev)] = 0

    @torch.no_grad()
    def act(self, obs):
        c = self.feat.prep(obs)
        need = (self.cnt % REP) == 0
        if bool(need.any()):
            x = self.feat.features(obs, c)
            lg, _ = PN.forward(self.p, x[None], value=False)
            a = PN.sample(lg[0], greedy=self.greedy)
            self.hold = torch.where(need[:, None, None], a, self.hold)
        self.cnt += 1
        return self.feat.decode(obs, c, self.hold)
