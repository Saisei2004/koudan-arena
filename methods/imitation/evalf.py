import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import evalw, api, torch
for c in (os.path.join(HERE,'..','..','sparring'), os.path.expanduser('~/arena/sparring')):
    if os.path.exists(os.path.join(c,'load_opponent.py')): sys.path.insert(0, os.path.abspath(c)); break
from load_opponent import load_opponent, list_opponents
torch.cuda.set_per_process_memory_fraction(0.15)
n=int(sys.argv[3]) if len(sys.argv)>3 else 32
nav=api.Nav('cuda'); pol=evalw.NetPol(sys.argv[1], n, nav)
p=[x for x in list_opponents('imitation') if x.endswith(sys.argv[2])][0]
print(sys.argv[1], sys.argv[2], round(evalw.wr(pol, load_opponent(p,n,'cuda'), n, 5),3))
