"""真似してから強化（imitation）の選手。
同じフォルダに weights.pt があればニューラルネット、なければ手本（teacher.py）で動く。"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch  # noqa

import api  # noqa
from common import Ctx, decode, features  # noqa
from net import Net, HEADS  # noqa
from teacher import Teacher  # noqa


class Policy:
    name = 'imitation'

    def __init__(self, n, device='cuda'):
        self.n, self.dev = n, torch.device(device)
        self.nav = api.Nav(device)
        w = os.path.join(HERE, 'weights.pt')
        self.net = None
        if os.path.exists(w):
            sd = torch.load(w, map_location=self.dev)
            self.net = Net(sd.get('h', 384)).to(self.dev).eval()
            self.net.load_state_dict(sd['net'])
            self.greedy = sd.get('greedy', True)
        else:
            self.teacher = Teacher(n, device, nav=self.nav)

    def reset(self, mask):
        pass

    @torch.no_grad()
    def act(self, obs):
        c = Ctx(obs, self.nav)
        if self.net is None:
            return decode(c, self.teacher.options(c))
        lg, _ = self.net(features(c))
        o = {}
        for k, _ in HEADS:
            o[k] = lg[k].argmax(-1) if self.greedy else torch.distributions.Categorical(logits=lg[k].float()).sample()
        return decode(c, o)
