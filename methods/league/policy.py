"""リーグ戦（AlphaStar 方式）で育てた本命の選手。中身は league_core.py。"""
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import league_core as LC  # noqa: E402


class Policy:
    name = 'league'
    REPEAT = 2          # 選択を何ステップ保持するか（学習と同じ）
    GREEDY = False      # 大会では学習と同じく確率で選ぶ（読まれにくい）

    def __init__(self, n, device='cuda', weights='main.pt'):
        self.n, self.dev = n, torch.device(device)
        self.core = LC.Core(self.dev)
        self.net = LC.Net().to(self.dev)
        sd = torch.load(os.path.join(_HERE, weights), map_location=self.dev)
        self.net.load_state_dict(sd['net'] if 'net' in sd else sd)
        self.net.eval()
        self.ch = torch.zeros(n, 3, LC.NH, dtype=torch.long, device=self.dev)
        self.k = torch.zeros(n, dtype=torch.long, device=self.dev)

    def reset(self, mask):
        self.k = torch.where(mask, torch.zeros_like(self.k), self.k)

    @torch.no_grad()
    def act(self, obs):
        new = (self.k % self.REPEAT) == 0
        if new.any():
            f = self.core.features(obs)
            logits, _ = self.net(f)
            ch, _ = LC.sample(logits, greedy=self.GREEDY)
            self.ch = torch.where(new[:, None, None], ch, self.ch)
        self.k = self.k + 1
        return self.core.low_level(obs, self.ch)
