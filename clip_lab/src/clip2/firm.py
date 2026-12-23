import sys
from think import *
h=int(sys.argv[1]);o=[]
for A in pm3.ALT[h::3]:
    for sp in(5.,6.):
        R=analyse(A,sp);g=lambda ks:float(np.median([R[k]['D']-R[k]['carry'] for k in ks]));o.append((g(range(542,555,2)),g(range(562,575,2)),g(range(614,627,2)),max([p['better'] for k in range(620,640,2) for p in R[k]['P'].values()]+[0])))
print(json.dumps(o))
