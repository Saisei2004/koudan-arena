"""学生ネット: 3 人それぞれの特徴 → 共有の MLP → 味方の埋め込みを混ぜる → 選択肢ごとの確率と価値"""
import torch
import torch.nn as nn

from common import NFEAT, NMOVE, NAIM

HEADS = [('move', NMOVE), ('aim', NAIM), ('fire', 2), ('ability', 2), ('shield', 2), ('reload', 2)]


class Net(nn.Module):
    def __init__(self, h=384):
        super().__init__()
        self.register_buffer('mu', torch.zeros(NFEAT))
        self.register_buffer('sd', torch.ones(NFEAT))
        self.enc = nn.Sequential(nn.Linear(NFEAT, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.mix = nn.Sequential(nn.Linear(3 * h, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.heads = nn.ModuleDict({k: nn.Linear(h, m) for k, m in HEADS})
        self.v = nn.Sequential(nn.Linear(3 * h, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, f):
        """f (n,3,F) → logits dict (n,3,·), value (n,)"""
        x = (f - self.mu) / self.sd
        z = self.enc(x)                                     # (n,3,h)
        team = z.mean(1, keepdim=True).expand_as(z)
        mx = z.amax(1, keepdim=True).expand_as(z)
        y = self.mix(torch.cat([z, team, mx], -1))
        out = {k: self.heads[k](y) for k, _ in HEADS}
        v = self.v(torch.cat([z.mean(1), z.amax(1), y.mean(1)], -1))[:, 0]
        return out, v
