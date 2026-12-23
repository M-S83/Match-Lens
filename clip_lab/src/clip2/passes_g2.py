"""available passes for the second goal (white #9's first-time ball): the corrected time-race model from the first clip, on this pitch. half the frames, labels smoothed over +-5"""
import sys,types,json,itertools,numpy as np
from geo_g2 import *
_t=types.ModuleType('tactics');_t.PL={};_t.ballpos=lambda k:None;sys.modules['tactics']=_t
src=open((__import__('os').environ.get('CLIP_LAB_DIR','.')+'/work/passes.py')).read()
src=src.replace("np.clip(p+q['v']*l,[-33.7,.5],[33.7,104.5])","np.clip(p+q['v']*l,LO,HI)");assert 'LO,HI' in src
p=types.ModuleType('p');p.LO=[-LH+.5,.5];p.HI=[LH-.5,W-.5];exec(compile(src.split("if __name__")[0],'passes','exec'),p.__dict__)
O=json.load(open('g2/T.json'));by={t['id']:t for t in O}
HEAD={}
def pos(t,k):
    a=np.array(t['k'])
    if k<a[0] or k>a[-1] or abs(a-k).min()>8:return None
    P=np.array(t['p']);f=lambda q:np.array([np.interp(q,a,P[:,i]) for i in(0,1)])
    if t['id'] in HEAD and HEAD[t['id']][0]<=k<=HEAD[t['id']][1]:
        m=[ground([(b[0]+b[2])/2,b[1]],q,1.76)[0] for q,b in zip(t['k'],t['b']) if abs(q-k)<=6 and HEAD[t['id']][0]<=q<=HEAD[t['id']][1]];return np.mean(m,0),np.zeros(2)
    lo,hi=max(a[0],k-6),min(a[-1],k+6);v=(f(hi)-f(lo))/max((hi-lo)/30,.1);n=np.linalg.norm(v);return f(k),v*min(1,8/(n+1e-6))
def frame(k):
    r=[]
    for t in O:
        if t['team'] not in 'YWK':continue
        q=pos(t,k)
        if q is None or not(-.5<q[0][1]<W-1.5):continue
        tm='Y' if t['team']=='K' else t['team']
        if any(e['team']==tm and np.linalg.norm(e['p']-q[0])<.6 for e in r):continue        # one player tracked twice
        r.append(dict(id=t['id'],team=tm,p=q[0],v=q[1],gk=t['team']=='K'))
    return r
def ballg(k):
    me=[q for q in p.PL[k] if q['team']=='Y'];return me
def off(k,i,j,b):
    q={x['id']:x for x in p.PL[k]};r=q[j]['p'];w=sorted(x['p'][0] for x in p.PL[k] if x['team']=='Y' and not x['gk'])
    return bool(r[0]<min(w[0],b[0])-.5 and r[0]<0)                    # goalkeeper taken as the last player
ALT=[(r,v,a,l) for r,v,a,l in itertools.product((.15,.35),(6.5,8.5),(5,7),(.6,1.))]
def one(a):
    k,i,b=a;p.PL[k]=frame(k);b=np.array(b);f=p.options;o=f(k,i,n=24,seed=k,sd=.45,ball=b);s={j:0 for j in o}
    for r,v,c,l in ALT:
        p.REACT,p.VMAX,p.ACC,p.REACH=r,v,c,l;p.t_arrive.__defaults__=(r,l)
        for j,x in f(k,i,n=1,seed=0,ball=b).items():s[j]+=x['m']>0
    p.REACT,p.VMAX,p.ACC,p.REACH=.25,7.5,6.,.8;p.t_arrive.__defaults__=(.25,.8)
    return k,i,b.tolist(),{j:dict(s=min(x['prob'],s[j]/16),kind=x['kind'],target=[float(z) for z in x['target']],off=off(k,i,j,b),L=x['L'],p=[float(z) for z in next(q['p'] for q in p.PL[k] if q['id']==j)]) for j,x in o.items()}
def smooth(R):
    D={k:(i,b,o) for k,i,b,o in R};out={}
    for k,(i,b,o) in D.items():
        out[k]=dict(holder=i,ball=b,opt={})
        for j,x in o.items():
            Q=[D[q][2][j] for q in range(k-5,k+6) if q in D and D[q][0]==i and j in D[q][2]];s=float(np.mean([w['s'] for w in Q]));of=np.mean([w['off'] for w in Q])>.5
            out[k]['opt'][j]=dict(s=round(s,2),lab='offside' if of else 'on' if s>=.8 else 'tight' if s>=.25 else 'covered',kind=x['kind'],target=x['target'],L=round(x['L'],1),p=x['p'])
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    b=ground((1060,445),146)[0];K=[(k,20,[float(v) for v in b]) for k in range(134,148,2)]
    print('ball played from',b.round(1));print({q['id']:(q['team'],q['p'].round(1).tolist()) for q in frame(144)})
    with Pool(4) as P:out=smooth(P.map(one,K))
    json.dump(out,open('g2/passlive.json','w'))
    for k in out:print(k,{j:(o['lab'],o['s'],o['kind'],o['L']) for j,o in out[k]['opt'].items()})
