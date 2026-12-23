"""how close is each opponent to the line of the ball, and how do the borderline calls move when the leg rule and the cut-off are changed"""
import sys,json,numpy as np,pm3
w=sys.argv[1]
if w=='c1':
    import os;os.chdir((__import__('os').environ.get('CLIP_LAB_DIR','.')+'/work'));sys.path.insert(0,'.');from tactics import PL;fr=lambda k:PL[k];lo,hi=[-33.7,.5],[33.7,104.5];Q=[(74,'0'),(74,'6'),(87,'4'),(176,'11'),(300,'0'),(328,'30'),(328,'3'),(380,'35'),(380,'8')]
else:
    m=__import__('passes2' if w=='g1' else 'passes_g2');fr=m.frame;lo,hi=m.p.LO,m.p.HI;Q=[(512,'3'),(512,'42'),(512,'48'),(562,'3'),(562,'31'),(562,'69'),(634,'95')] if w=='g1' else [(144,'1'),(144,'5'),(144,'6')]
N=json.load(open((__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/g2/v3_%s.json')%w))
for k,j in Q:
    e=N[str(k)];o=e['opt'][j];b=np.array(e['ball']);t=np.array(o['target']);d=t-b;L=np.linalg.norm(d);u=d/L;F=fr(k);me=next(q for q in F if q['id']==e['holder']);c=[]
    for q in F:
        if q['team']==me['team']:continue
        s=np.clip((q['p']-b)@u,0,L);c.append((np.linalg.norm(q['p']-b-s*u),s,q['id'],np.linalg.norm(q['v'])))
    c.sort();S=[]
    for lg in(3.5,5.,7.):
        pm3.LUNGE=lg;S.append(np.mean([pm3.options(fr(x),e['holder'],N[str(x)]['ball'],lo,hi,n=16,seed=x).get(int(j),dict(s=np.nan))['s'] for x in range(k-4,k+5,2) if str(x) in N and N[str(x)]['holder']==e['holder']]))
    print(f'{w} {k} to {j}: length {L:.0f} m, {o["lab"]}; nearest opponents to the line',[f'{i}: {a:.1f} m off, {s:.0f} m along, {v:.0f} m/s' for a,s,i,v in c[:2]],'share passed with slow/normal/fast leg',np.round(S,2))
