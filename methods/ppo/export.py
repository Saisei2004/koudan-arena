"""学習の記録（ckpt）から重みだけを書き出す。 python export.py <ckpt> <out.pt>"""
import sys
import torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
torch.save(ck['net'] if 'net' in ck else ck, sys.argv[2])
print('upd', ck.get('upd'))
