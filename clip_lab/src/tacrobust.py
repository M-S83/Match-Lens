"""do the tactical claims survive 0.5 m position noise and a few frames either side?"""
import json
from tactics import *
R=np.random.default_rng(0);N=400
def lane(b,q,E):
    d=q-b;L=np.linalg.norm(d);u=d/L;return min(np.linalg.norm((e-b)-np.clip((e-b)@u,0,L)*u) for e in E)
def lanes(k,i):
    me=next(q for q in PL[k] if q['id']==i);b=me['p'];M=[q for q in PL[k] if q['team']==me['team'] and q['id']!=i];E=[q['p'] for q in PL[k] if q['team']!=me['team']]
    out={}
    for q in M:
        s=[lane(b+R.normal(0,.35,2),q['p']+R.normal(0,.35,2),[e+R.normal(0,.35,2) for e in E]) for _ in range(N)]
        out[q['id']]=(round(lane(b,q['p'],E),1),np.percentile(s,[5,95]).round(1).tolist(),'len %.0f'%np.linalg.norm(q['p']-b))
    return out
for n,k,i in(('keeper pass',87,1),('#31 pass',176,4),('midfielder loses it',300,6),('City through',332,13)):
    print('\n',n)
    for kk in(k-4,k,k+(0 if n[0]=='m' else 2)): print('  ',kk,lanes(kk,i))
print('\nleft third (x<-11.3) and total in view, outfield')
for k in range(50,304,25): print(k,{t:(sum(q['p'][0]<-11.33 for q in PL[k] if q['team']==t and not q['gk']),sum(1 for q in PL[k] if q['team']==t and not q['gk'])) for t in('CHE','MCI')},'ball x %.0f'%ballpos(k)[0])
print('\ngoal side of ball, outfield: y margins')
for k in(300,328,340,350,356,369): b=ballpos(k);print(k,b.round(1),{t:sorted((round(float(b[1]-q['p'][1]),1),q['id']) for q in PL[k] if q['team']==t and not q['gk'] and b[1]-q['p'][1]>-3) for t in('CHE','MCI')})
print('\nrunner behind ball when played'); 
for k in(326,328,330,332): print(k,ballpos(k).round(1),next(q['p'] for q in PL[k] if q['id']==30).round(1))
print('\nsecond shot'); 
for k in(405,408,411): print(k,[(round(a,1),b) for a,b in press(k,13)[:4]],{t:sum(abs(q['p'][0])<20.16 and q['p'][1]<16.5 for q in PL[k] if q['team']==t and not q['gk']) for t in('CHE','MCI')})
