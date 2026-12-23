import json,glob,sys,numpy as np
from collections import Counter
B=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/brain/')
for n in sys.argv[1:] or('c1','g1','g2'):
    R=sum((json.load(open(f)) for f in sorted(glob.glob(B+f'why_{n}_*.json'),key=lambda f:int(f.split('_')[-1][:-5]))),[]);print('\n==',n,len(R),'runs; top',dict(Counter((o['top'][1]['kind'],str(o['top'][1]['who'])) for o in R)))
    for q in dict.fromkeys(k for o in R for k in o):
        v=[o[q] for o in R if q in o];ok=sum(a[0] for a in v)/len(R);g=v[0][1]
        print(('KEEP ' if ok>=.9 else 'drop '),q,'%.0f%%'%(100*ok),{k:(np.round(np.percentile([a[1][k] for a in v if a[1].get(k) is not None],[10,50,90]),1).tolist() if isinstance(x,(int,float)) and not isinstance(x,bool) and k not in('id','past','who','frm') else x) for k,x in g.items()})
