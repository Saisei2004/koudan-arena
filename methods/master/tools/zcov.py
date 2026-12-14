import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, HERE)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import api
from ev import load_file
p = load_file(os.path.join(HERE, '..', 'policy.py'), 1, 'cuda')
c = p.cand.cpu().numpy(); z = p.cand_zlos.cpu().numpy(); dz = p.cand_dz.cpu().numpy()
fig, ax = plt.subplots(figsize=(16, 10))
for r in api.WALLS: ax.add_patch(plt.Rectangle((r[0], r[1]), r[2]-r[0], r[3]-r[1], color='#444'))
for cc in api.CRATES: ax.add_patch(plt.Rectangle((cc[0]-.32, cc[1]-.32), .64, .64, color='#a87', alpha=.5))
sc = ax.scatter(c[:, 0], c[:, 1], c=z, s=60, cmap='viridis'); plt.colorbar(sc)
ax.set_xlim(0, 16); ax.set_ylim(0, 10); ax.set_aspect('equal'); ax.grid(alpha=.3)
plt.savefig(os.path.join(HERE, 'zcov.png'), dpi=50)
import numpy as np
o = np.argsort(-(z * (dz > 3)))[:20]
for i in o: print(c[i], round(float(z[i]), 2), round(float(dz[i]), 1))
