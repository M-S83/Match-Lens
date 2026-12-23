"""tactical engine. input: any passage in the common form. output: ranked findings.
one scale: the nearest to goal the ball could be run before an opponent (goalkeeper included) met it, turned into threat = exp(-metres/S).
a ball being fought over in the air counts half. nothing in here knows which passage it is looking at."""
import json,sys,numpy as np,pm3
B=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/brain/')
class Passage:
    def __init__(s,n,A=pm3.BASE,speed=5.5,S=12.,noise=0.,seed=0):
        d=json.load(open(B+n+'.json'));s.n=n;s.A=A;s.sp=speed;s.S=S;s.goal={k:np.array(v,float) for k,v in d['goal'].items()};s.T=d['touch'];s.F={};r=np.random.default_rng(seed);sh={}
        for k,f in d['frames'].items():
            for q in f['pl']:
                q['p']=np.array(q['p'])+(sh.setdefault(q['id'],r.normal(0,noise,2)) if noise else 0);q['v']=np.array(q['v'])
            f['ball']=None if f['ball'] is None else np.array(f['ball']);s.F[int(k)]=f
        s.K=sorted(s.F);s.mem={}
    def other(s,t):return next(x for x in s.goal if x!=t)
    def opp(s,k,t):
        E=[q for q in s.F[k]['pl'] if q['team']!=t]
        if not any(q['gk'] for q in E):E=E+[dict(id=-1,team=s.other(t),gk=True,p=s.goal[t]+(s.goal[s.other(t)]-s.goal[t])/np.linalg.norm(s.goal[s.other(t)]-s.goal[t])*1.5,v=np.zeros(2))]   # goalkeeper out of shot: assumed on the line
        return E
    def reach(s,k,b,t,T=0.):
        g=s.goal[t]-b;D=np.linalg.norm(g);u=g/D;x=np.arange(.5,max(D-.5,.6),.5);Q=[q for q in s.opp(k,t) if (q['p']-b)@u>1.];a=pm3.arr(b+x[:,None]*u,np.array([q['p'] for q in Q]),np.array([q['v'] for q in Q]),s.A) if Q else np.full((len(x),1),9e9);h=np.where(a.min(1)<=T+x/s.sp)[0]
        return (.5,None) if not len(h) else (float(D-x[h[0]]),Q[int(a[h[0]].argmin())]['id'])
    def pl(s,k,i):return next((q for q in s.F[k]['pl'] if q['id']==i),None)
    def spells(s):
        o=[]
        for k in s.K:
            i=s.F[k]['holder']
            if i is None or s.pl(k,i) is None or s.F[k]['ball'] is None:continue
            if o and o[-1]['id']==i:o[-1]['ks'].append(k)
            else:o.append(dict(id=i,team=s.pl(k,i)['team'],ks=[k]))
        for p in o:
            e=[s.reach(k,s.F[k]['ball'],p['team']) for k in p['ks']];c=np.array([x[0] for x in e]);p['C']=np.array([np.median(c[max(0,i-3):i+4]) for i in range(len(c))]);p['met']=[x[1] for x in e];p['D']=np.array([np.linalg.norm(s.F[k]['ball']-s.goal[p['team']]) for k in p['ks']])
        return o
    def near(s,k,p,t):return sorted((float(np.linalg.norm(q['p']-p)),q['id']) for q in s.F[k]['pl'] if q['team']!=t)
    def goalside(s,k,b,t):D=np.linalg.norm(b-s.goal[t]);return [q['id'] for q in s.F[k]['pl'] if q['team']!=t and not q['gk'] and np.linalg.norm(q['p']-s.goal[t])<D]
    def tt(s,k):return s.F[min(s.K,key=lambda x:abs(x-k))]['t']
    def moments(s):
        """every change in threat: inside a spell on the ball, between spells, and touch to touch"""
        th=lambda c,q=1.:q*float(np.exp(-c/s.S));M=[];P=s.spells()
        for p in P:
            t=np.array([s.tt(k) for k in p['ks']])
            for i in range(0,len(t),1):
                j=int(np.searchsorted(t,t[i]+.65))
                if j>=len(t) or t[j]-t[i]>.8:continue
                run=p['D'][i]-p['D'][j];M.append(dict(kind='opened' if p['C'][i]-run>p['C'][j] else 'closed',team=p['team'],id=p['id'],k0=p['ks'][i],k1=p['ks'][j],c0=p['C'][i],c1=p['C'][j],dv=th(p['C'][j])-th(p['C'][i]-run),past=p['met'][i] if p['met'][i]!=p['met'][j] else None))
        for a,b in zip(P[:-1],P[1:]):
            same=a['team']==b['team'];M.append(dict(kind='pass' if same else 'won',team=b['team'],id=b['id'],frm=a['id'],k0=a['ks'][-1],k1=b['ks'][0],c0=float(a['C'][-1]),c1=float(b['C'][0]),dv=th(b['C'][0])-(th(a['C'][-1]) if same else 0)))
        T=s.T
        for a,b in zip(T[:-1],T[1:]):
            if a['team']!=b['team']:continue
            pa,pb=np.array(a['p']),np.array(b['p']);G=s.goal[b['team']];f=lambda x:.5 if x['kind']!='high ball' else 1.;ca,cb=np.linalg.norm(pa-G),np.linalg.norm(pb-G);M.append(dict(kind='touch',team=b['team'],who=b['who'],frm=a['who'],how=a['kind'],k0=a['k'],k1=b['k'],c0=ca,c1=cb,dv=th(cb,.5)-th(ca,.5)))
        return M,P
if __name__=='__main__':
    n=sys.argv[1]
    if len(sys.argv)>2:                      # how firm is the pick: other running models, ball speeds, scales, and players moved about
        from collections import Counter
        c=Counter()
        for a in range(int(sys.argv[2]),32,4):
            for S in(8,12,18):
                s=Passage(n,pm3.ALT[a],(5.,6.)[a%2],S,.4,a);M,_=s.moments();x=max(M,key=lambda m:m['dv']);c[(x['kind'],round((s.tt(x['k0'])+s.tt(x['k1']))/2*2)/2)]+=1
        print(n,dict(c));sys.exit()
    s=Passage(n);M,P=s.moments()
    for p in P:print('spell',p['id'],p['team'],round(s.tt(p['ks'][0]),1),round(s.tt(p['ks'][-1]),1),'to goal',p['D'][[0,-1]].round(0),'run-to',p['C'][::max(1,len(p['C'])//8)].round(0),'met by',list(dict.fromkeys(p['met'])))
    M.sort(key=lambda m:-m['dv']);seen=[]
    for m in M:
        if all(m['k0']>x['k1'] or m['k1']<x['k0'] for x in seen):seen.append(m);print({a:(round(float(b),3) if a=='dv' else round(float(b),1) if isinstance(b,(float,np.floating)) else b) for a,b in m.items()},round(s.tt(m['k0']),1),round(s.tt(m['k1']),1))
        if len(seen)>5:break
