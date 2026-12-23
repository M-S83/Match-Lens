import json
from tactics import *
ps=possession(); rows=[]
seq=sorted(PL)
for k in range(0,430,3):
    if isdup(k): k+=1
    c=[q for q in PL[k] if q['team']=='CHE' and not q['gk']]; bp=ballpos(k); own=[s for s in ps if s['a']<=k<=s['b']]
    pr=press(k,own[0]['id'])[0][0] if own and any(q['id']==own[0]['id'] for q in PL[k]) else None
    X,Y,Z=control(k); box=(abs(X)<20.16)&(Y<16.5)
    y=sorted(q['p'][1] for q in c); near=sum(np.linalg.norm(q['p']-bp)<10 for q in PL[k] if q['team']=='MCI'); nearc=sum(np.linalg.norm(q['p']-bp)<10 for q in c)
    gd=sum(q['p'][1]<bp[1] for q in c)
    rows.append(dict(t=k/30,line=y[0],nout=len(c),ball=float(bp[1]),press=pr,own=own[0]['team'] if own else None,box=float(Z[box].mean()),near=int(near),nearc=int(nearc),goalside=int(gd)))
json.dump(rows,open('series.json','w'))
for r in rows[::7]: print({k:(round(v,2) if isinstance(v,float) else v) for k,v in r.items()})
def lanes(k,i):
    me=next(q for q in PL[k] if q['id']==i);o=[]
    for q in PL[k]:
        if q['team']!=me['team'] or q['id']==i: continue
        d=q['p']-me['p'];L=np.linalg.norm(d);u=d/L;m=9
        for e in PL[k]:
            if e['team']==me['team']: continue
            r=e['p']-me['p'];s=np.clip(r@u,0,L); m=min(m,np.linalg.norm(r-s*u)/max(.8,s/12*3+.6))
        o.append((round(float(m),2),q['id'],round(float(L),1)))
    return sorted(o,reverse=True)
for k,i in((180,4),(285,6),(334,13)): 
    if any(q['id']==i for q in PL[k]): print('lanes',k,i,lanes(k,i)[:6])
