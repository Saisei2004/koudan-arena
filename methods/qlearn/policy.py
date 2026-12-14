"""qlearn（経験を貯めて学ぶ: PQN 系の並列 Q 学習）の選手。

0.2 秒ごとに、3 人それぞれの [移動・狙い・動作] を Q 値の最大で選び、間の 0.05 秒ごとの操作は
qcore.control が観測だけから作る（道探し・先読み射撃・弾避けの向きなど）。
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import qcore as Q  # noqa: E402

WEIGHTS = 'weights.pt'


class Policy:
    name = 'qlearn'

    def __init__(self, n, device='cuda'):
        self.dev = torch.device(device)
        ck = torch.load(os.path.join(HERE, WEIGHTS), map_location=self.dev)
        cfg = ck.get('cfg', {'hidden': 512, 'depth': 3})
        net = Q.QNet(Q.FEAT_DIM, cfg['hidden'], cfg['depth']).to(self.dev)
        net.load_state_dict(ck['net'])
        net.eval()
        self.agent = Q.Agent(n, self.dev, net, Q.Geo(self.dev))

    def reset(self, mask):
        self.agent.reset(mask)

    @torch.no_grad()
    def act(self, obs):
        return self.agent.act(obs)
