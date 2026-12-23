"""why it happened. each question is asked of every passage; an answer is a claim with a test. a claim is kept only if its test holds in 9 of 10 reruns
with the players moved about, other running speeds and another scale. wording is filled in from the numbers (middle of the reruns)."""
import sys,json,re,numpy as np,pm3
from brain import Passage,B
NAMES=dict(c1=dict(MCI='City',CHE='Chelsea',id={0:'#6',4:'#31',1:'the goalkeeper'}),g1=dict(Y='yellow',W='white',id={57:'#4',54:'#12',0:'#8',101:'#2',96:'#5',95:'#9',3:'#11'}),g2=dict(W='white',Y='yellow',id={20:'#9'}))
NUM=lambda n:['no','one','two','three','four','five','six','seven','eight','nine','ten','eleven'][int(round(n))]
def ask(s):
    M,P=s.moments();o={};top=max(M,key=lambda m:m['dv']);t=top['team'];x=s.other(t);k0,k1=top['k0'],top['k1'];o['top']=(True,dict(kind=top['kind'],team=t,c0=top['c0'],c1=top['c1'],at=(s.tt(k0)+s.tt(k1))/2,who=top.get('who') or top['id'],frm=top.get('frm'),past=top.get('past')))
    dist=lambda k,p,T:sorted((float(np.linalg.norm(q['p']-p)),q['id']) for q in s.F[k]['pl'] if q['team']==T and not q['gk'])
    # 1. how the side that lost it got into trouble
    if top['kind']=='won':
        L=next(p for p in P if p['id']==top['frm'] and p['ks'][-1]==k0);a,b=L['ks'][0],L['ks'][-1];n0,n1=[min(np.linalg.norm(q['p']-s.pl(k,L['id'])['p']) for q in s.F[k]['pl'] if q['team']==t) for k in(a,b)]
        back=float(L['D'][-1]-L['D'][0]);on=lambda k:{j for j,v in s.F[k]['opt'].items() if v['lab']=='on'};late=[on(k) for k in L['ks'] if s.tt(b)-s.tt(k)<.5];stay=set.intersection(*late);fwd={j for j in stay if np.linalg.norm(np.array(s.F[b]['opt'][j]['p'])-s.goal[x])<L['D'][-1]-1}
        o['closed']=(n0-n1>1.2 and n1<2,dict(n0=n0,n1=n1,sec=s.tt(b)-s.tt(a),back=back));o['pushed_back']=(back>2,dict(back=back,sec=s.tt(b)-s.tt(a)));o['ways_out']=(len(stay)>0,dict(n=len(stay),ids=sorted(stay),fwd=len(fwd)))
        chain=[p for p in P if p['team']==x and p['ks'][-1]<=k0];r=lambda k:(len([d for d,_ in dist(k,s.F[k]['ball'],t) if d<15]),len([d for d,_ in dist(k,s.F[k]['ball'],x) if d<15]));A,Z=r(chain[0]['ks'][0]),r(k0);o['crowd']=(Z[0]-A[0]>=2,dict(a=A[0],z=Z[0],own=Z[1],sec=s.tt(k0)-s.tt(chain[0]['ks'][0])))
        w=s.F[k1]['ball'];gs=s.goalside(k1,w,t);al=[q for q in s.F[k1]['pl'] if q['team']==x and not q['gk']];o['caught']=(len(gs)<=2 and len(al)>=6,dict(gs=len(gs),n=len(al),up=len(al)-len(gs)))
        nx=[p for p in P if p['team']==t and p['ks'][0]>k1]
        if nx:
            n=nx[0];d=dist(n['ks'][0],s.F[n['ks'][0]]['ball'],x);o['free']=(d[0][0]>2.5,dict(d=d[0][0],D=float(n['D'][0])))
    # 2. how the space opened, and what the next defender did
    if top['kind']=='opened':
        o['past']=(top['past'] is not None and top['c1']<top['c0']-3,dict(id=top['past'],r0=float(np.linalg.norm(s.F[k0]['ball']-s.goal[t])-top['c0']),r1=float(np.linalg.norm(s.F[k1]['ball']-s.goal[t])-top['c1'])))
        p=next(p for p in P if p['id']==top['id']);after=[(k,m) for k,m in zip(p['ks'],p['met']) if k>k1 and m not in(None,-1,top['past'])];main=max({m for _,m in after},key=[m for _,m in after].count) if after else None
        if main is not None:
            K=[k for k in p['ks'] if k>k1 and s.pl(k,main)];G=[np.linalg.norm(s.pl(k,main)['p']-s.goal[t]) for k in K];d=[float(np.linalg.norm(s.pl(k,main)['p']-s.F[k]['ball'])) for k in K];i=int(np.argmin([g if g>min(G)+.3 else 9e9 for g in G]));held=G[i]-G[-1]
            o['dropped']=(G[0]-G[-1]>3 and min(d[:-1])>3.5,dict(id=main,m=float(G[0]-G[-1]),sec=s.tt(K[i])-s.tt(K[0]),near=min(d)))
    # 3. the last picture with the ball under control
    lp=[p for p in P if p['team']==t]
    if lp:
        p=lp[-1];k=p['ks'][-1];b=s.F[k]['ball'];G=s.goal[t];E=[q for q in s.F[k]['pl'] if q['team']==x and not q['gk']]
        h=max([(sum(np.linalg.norm(e['p']-q['p'])<4 for e in E if e['id']!=top.get('past')),q['id']) for q in s.F[k]['pl'] if q['team']==t and q['id']!=p['id'] and not q['gk'] and np.linalg.norm(q['p']-G)<np.linalg.norm(b-G)+2] or [(0,None)]);o['held']=(h[0]>=2,dict(n=h[0],id=h[1]))
        B_=[]
        for q in p['ks'][-8:]:
            c=s.reach(q,s.F[q]['ball'],t)[0]
            for j,v in s.F[q]['opt'].items():
                if v['lab']=='on':
                    z=np.array(v['target']);fl=v['L']/12 if v['kind']=='ground' else np.sqrt(2*v['L']*1.12*np.tan(np.radians(35))/9.81);B_.append((c-s.reach(q,z,t,fl+.4)[0],j))
        best=max(B_) if B_ else (0,None);o['no_better']=(best[0]<2,dict(best=best[0]));o['better']=(best[0]>=3,dict(best=best[0],id=best[1]))
    # 4. a run of touches
    T=s.T
    if T:
        q=[a for a in T if np.linalg.norm(np.array(a['p'])-s.goal[t])<18.5];w=[a for a in q if a['team']==t];y=[a for a in q if a['team']!=t];o['repeat']=(len(w)>=3 and len(w)>=3*len(y),dict(w=len(w),y=len(y),kinds=[a['kind'] for a in y],sec=s.tt(q[-1]['k'])-s.tt(q[0]['k'])))
        c=[]
        for a in w:
            k=min(s.K,key=lambda v:abs(v-a['k']));n=lambda T_:sum(q['team']==T_ and not q['gk'] and abs(q['p'][0]-s.goal[t][0])<16.5 and abs(q['p'][1]-s.goal[t][1])<20.2 for q in s.F[k]['pl']);c.append((n(t),n(x)))
        o['numbers']=(all(b>=a-1 for a,b in c) and sum(b>=a for a,b in c)>=len(c)-1,dict(c=c))
        hb=[(a,b) for a,b in zip(T[:-1],T[1:]) if a['kind']=='high ball' and a['team']==b['team']];
        if hb:a,b=hb[0];o['delivery']=(True,dict(who=a['who'],won=b['who'],d0=float(np.linalg.norm(np.array(a['p'])-s.goal[t])),d1=float(np.linalg.norm(np.array(b['p'])-s.goal[t]))))
    return o
def rerun(n,runs):
    R=[]
    for r in runs:
        s=Passage(n) if r==0 else Passage(n,pm3.ALT[(r*7)%32],(5.,6.)[r%2],(8,12,18)[r%3],.4,r)
        if r:
            g=np.random.default_rng(900+r)
            for a in s.T:a['p']=(np.array(a['p'])+g.normal(0,1.5,2)).tolist()
        R.append(ask(s))
    return R
if __name__=='__main__':
    n,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);f=lambda v:v.item() if hasattr(v,'item') else str(v)
    json.dump([{k:[bool(v[0]),v[1]] for k,v in o.items()} for o in rerun(n,range(a,b))],open(B+f'why_{n}_{a}.json','w'),default=f)
