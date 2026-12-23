"""turns the numbers from think.py into ranked findings in plain words. every sentence is filled from a measurement; if the test behind a sentence fails, it is not written"""
from think import *
def tm(k):return '5:%02d'%int(10+k/30-1e-9)
def find():
    R=analyse();a,b,op,c,ks=turning(R);cs=dict(zip(ks,c));O=[]
    room=lambda k:R[k]['D']-cs[k];r0,r1=room(a-2),room(b-2)
    names={57:'#4',54:'#12',0:'#8',101:'#2'}
    pre=next(k for k in ks if k>=a and R[k]['meets']!=R[a]['meets']);beat=R[a]['meets']
    O.append(dict(kind='turn',w=op,k0=a-2,k1=b-2,r0=r0,r1=r1,beat=names.get(beat,'a white player'),text=f"The goal opened up when the scorer went past {names.get(beat,'a white player')}. Open ground in front went from about {max(1,round(r0))} m to about {round(r1)} m."))
    # defenders goal side after that moment
    tr={}
    for k in ks:
        if k<pre:continue
        F,_,ball=state(k)
        for q in F:
            if q['team']=='W' and not q['gk'] and (q['p']-ball)@(GOAL-ball)>0:tr.setdefault(q['id'],{})[k]=(q['p'],float(np.linalg.norm(q['p']-ball)),float(-(q['v']@(q['p']-ball))/max(np.linalg.norm(q['p']-ball),.1)))
    front=[]
    for i,t in tr.items():
        if i==beat or len(t)<20:continue
        K=sorted(t);v=np.array([t[k][2] for k in K]);dn=min(t[k][1] for k in K);drop=np.linalg.norm(t[K[0]][0]-GOAL)-np.linalg.norm(t[K[-1]][0]-GOAL);front.append(dict(id=i,k0=K[0],k1=K[-1],nearest=dn,drop=drop,back=float((v<-1).mean()),end=t[K[-1]][1]))
    m=[R[k]['meets'] for k in ks if k>=pre];main=max(set(m),key=m.count);mf=next(f for f in front if f['id']==main);t=tr[main];K=sorted(t);bk=[k for k in K if t[k][2]<-1]
    if mf['back']>.5 and mf['drop']>3:O.append(dict(kind='drop',w=mf['drop'],id=main,k0=bk[0],k1=bk[-1],**{x:mf[x] for x in('nearest','drop')},text=f"The white player in front of the ball dropped about {round(mf['drop'])} m towards goal and was never closer than about {mf['nearest']:.1f} m before the shot."))
    # team-mate holding defenders
    F,_,ball=state(SHOT);W_=[q for q in F if q['team']=='W' and not q['gk'] and q['id']!=beat]
    h=max(((sum(np.linalg.norm(w['p']-q['p'])<4 for w in W_),q) for q in F if q['team']=='Y' and q['id']!=ME),key=lambda x:x[0])
    if h[0]>=2:d=sorted((float(np.linalg.norm(w['p']-h[1]['p'])),w['id']) for w in W_)[:h[0]];O.append(dict(kind='hold',w=2.,id=h[1]['id'],d=d,text=f"Yellow #9 had {['no','one','two','three'][h[0]]} white players within about {np.ceil(d[-1][0]):.0f} m when the shot was hit."))
    # carry against passes, before and after
    def best(ks_):return {j:float(np.mean([R[k]['P'][j]['better'] for k in ks_ if j in R[k]['P']])) for j in {j for k in ks_ for j in R[k]['P']} if sum(j in R[k]['P'] for k in ks_)>=.5*len(ks_)}
    B0=best([k for k in ks if a-24<=k<a]);B1=best([k for k in ks if k>=620]);O.append(dict(kind='choice',w=1.,before=B0,after=B1,text=None));x=max([p['better'] for k in ks if k>=620 for p in R[k]['P'].values() if p['lab']=='on']+[0]);O[-1]['late']=x
    O[-1]['text']="Just before the shot, "+("no clearly open pass in shot would have got the ball much closer to goal than carrying it." if x<2 else "a clearly open pass would have got the ball closer to goal than carrying it.")
    O[1:]=sorted(O[1:],key=lambda o:-o['w']);return O,R,cs
if __name__=='__main__':
    O,R,cs=find()
    for o in O:print({k:(round(v,1) if isinstance(v,float) else v) for k,v in o.items()})
