"""pass options for every frame of each spell on the ball. label: on / tight / covered / offside. smoothed over +-4 frames. writes passlive.json"""
import json,itertools,numpy as np,passes as p
from multiprocessing import Pool
from tactics import PL,ballpos
from geom import isdup
SP=[(50,87,1),(124,176,4),(200,229,11),(250,301,6),(326,333,13),(350,386,30)]
ALT=[(r,v,a,l) for r,v,a,l in itertools.product((.15,.35),(6.5,8.5),(5,7),(.6,1.))]
def off(k,i,j):
    q={x['id']:x for x in PL[k]}; me,r=q[i],q[j]
    if me['team']!='MCI': return False        # Chelsea receivers here are all in their own half
    y=sorted(x['p'][1] for x in PL[k] if x['team']=='CHE'); return r['p'][1]<min(y[1],ballpos(k)[1])-.5 and r['p'][1]<52.5
def one(a):
    k,i=a; o=p.options(k,i,n=24,seed=k); s={j:0 for j in o}
    for r,v,c,l in ALT:
        p.REACT,p.VMAX,p.ACC,p.REACH=r,v,c,l; p.t_arrive.__defaults__=(r,l)
        for j,x in p.options(k,i,n=1,seed=0).items(): s[j]+=x['m']>0
    p.REACT,p.VMAX,p.ACC,p.REACH=.25,7.5,6.,.8; p.t_arrive.__defaults__=(.25,.8)
    return k,i,{j:dict(s=min(x['prob'],s[j]/len(ALT)),kind=x['kind'],target=[float(z) for z in x['target']],off=bool(off(k,i,j)),L=x['L']) for j,x in o.items()}
if __name__=='__main__':
    with Pool(4) as P: R=P.map(one,[(k,i) for a,b,i in SP for k in range(a,b+1) if not isdup(k) and any(q['id']==i for q in PL[k])])
    D={k:(i,o) for k,i,o in R}; out={}
    for k,(i,o) in D.items():
        out[k]=dict(holder=i,opt={})
        for j,x in o.items():
            W=[D[q][1][j] for q in range(k-4,k+5) if q in D and D[q][0]==i and j in D[q][1]]; s=float(np.mean([w['s'] for w in W])); of=np.mean([w['off'] for w in W])>.5
            out[k]['opt'][j]=dict(s=round(s,2),lab='offside' if of else 'on' if s>=.8 else 'tight' if s>=.25 else 'covered',kind=x['kind'],target=x['target'],L=round(x['L'],1))
    json.dump(out,open('passlive.json','w'))
    for a,b,i in SP:
        print('\nholder',i,'%.1f-%.1f'%(a/30,b/30))
        F=[k for k in sorted(out) if a<=k<=b]
        for j in sorted({j for k in F for j in out[k]['opt']}):
            print('  %3d '%j,''.join({'on':'#','tight':'+','covered':'.','offside':'x'}[out[k]['opt'][j]['lab']] if j in out[k]['opt'] else ' ' for k in F))
