import sys,think as T,numpy as np
from think import *
if sys.argv[1]=='sw':
    # same method for #4 throughout, later switch, and #4 moved about by up to a metre
    base=T.OFF4.copy();rng=np.random.default_rng(0);o=[]
    pre=[]
    for k in range(536,556,4):
        s=pos(by[45],k)[0];p=pos(by[57],k)[0];pre.append((k,*(p-s)))
    print('#4 from feet, relative to scorer',np.round(pre,1).tolist());print('#4 from head after',base[:4].tolist())
    for n in range(24):
        T.OFF4=base+np.c_[np.zeros(len(base)),np.tile(rng.normal(0,.7,2),(len(base),1))];x=T.turning(T.analyse());o.append((x[0],x[1],round(x[2],1)))
    print('#4 moved by about 0.7 m at random, 24 runs: start of window',sorted(a for a,_,_ in o),'metres opened',sorted(d for *_,d in o))
if sys.argv[1]=='led':
    ks=range(560,640,6);tr={}
    for k in ks:
        F,c,b=state(k)
        for q in F:
            if q['team']=='W' and not q['gk']:tr.setdefault(q['id'],[]).append((k,np.linalg.norm(q['p']-b),np.linalg.norm(q['p']-GOAL)-np.linalg.norm(b-GOAL),-(q['v']@(q['p']-b))/max(np.linalg.norm(q['p']-b),.1),*q['p']))
    for i,r in tr.items():
        r=np.array(r);print(i,'frames',int(r[0,0]),int(r[-1,0]),'dist to ball',r[:,1].round(1).tolist(),'| speed toward ball',r[:,3].round(1).tolist(),'| own movement %.1f m, net toward goal %.1f m'%(np.linalg.norm(np.diff(r[:,4:],axis=0),axis=1).sum(),np.linalg.norm(r[0,4:]-GOAL)-np.linalg.norm(r[-1,4:]-GOAL)))
    for k in(610,622,634,638):
        F,_,b=state(k);n=next(q for q in F if q['id']==95);print(k,'#9 to',{q['id']:round(float(np.linalg.norm(q['p']-n['p'])),1) for q in F if q['team']=='W' and np.linalg.norm(q['p']-n['p'])<5})
