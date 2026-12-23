"""old labels against new, frame by frame"""
import sys,json,numpy as np,pm3
w=sys.argv[1]
if w=='c1':
    import os;os.chdir((__import__('os').environ.get('CLIP_LAB_DIR','.')+'/work'));sys.path.insert(0,'.')
    from tactics import PL,ballpos;import passlive as pl
    old=json.load(open('passlive.json'));fr=lambda k:PL[k];lo,hi=[-33.7,.5],[33.7,104.5];import geom;PX=geom.px;K=[(int(k),e['holder'],ballpos(int(k))) for k,e in old.items()];h=4;offf=lambda k,i,j,b:pl.off(k,i,j)
else:
    m=__import__('passes2' if w=='g1' else 'passes_g2');old=json.load(open(w+'/passlive.json'));lo,hi=m.p.LO,m.p.HI;PX=m.px;K=[(int(k),e['holder'],e['ball']) for k,e in old.items()];C={k:m.frame(k) for k,_,_ in K};fr=lambda k:C[k];h=5
    for k in C:m.p.PL[k]=C[k]
    offf=lambda k,i,j,b:m.off(k,i,j,b)
SZ=(1280,720)
def vis(k):
    def f(T):q=PX(np.c_[T,np.zeros(len(T))],k);return (q[:,0]>15)&(q[:,0]<SZ[0]-15)&(q[:,1]>0)&(q[:,1]<SZ[1]-5)
    return f
R={k:(i,b,pm3.options(fr(k),i,b,lo,hi,seed=k,vis=vis(k))) for k,i,b in K};out={}
for k,(i,b,o) in R.items():
    out[k]=dict(holder=i,ball=[float(x) for x in b],opt={})
    for j,x in o.items():
        s=np.mean([R[q][2][j]['s'] for q in range(k-h,k+h+1) if q in R and R[q][0]==i and j in R[q][2]]);l='offside' if offf(k,i,j,b) else 'on' if s>=.8 else 'tight' if s>=.25 else 'covered';out[k]['opt'][j]={**x,'s':round(float(s),2),'lab':l}
json.dump(out,open((__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/g2/v3_%s.json')%w,'w'))
Z={'on':'#','tight':'+','covered':'.','offside':'x'};ch=np.zeros((4,4),int);N=list(Z)
for k,e in out.items():
    for j,x in e['opt'].items():
        q=old[str(k)]['opt'].get(str(j))
        if q:ch[N.index(q['lab']),N.index(x['lab'])]+=1
print(w,'rows old, cols new',N);print(ch)
hs=list(dict.fromkeys(e['holder'] for e in out.values()))
for i in hs:
    F=[k for k in out if out[k]['holder']==i];print('holder',i,F[0],F[-1])
    for j in sorted({j for k in F for j in out[k]['opt']}):
        a=''.join(Z[old[str(k)]['opt'][str(j)]['lab']] if str(j) in old[str(k)]['opt'] else ' ' for k in F);n=''.join(Z[out[k]['opt'][j]['lab']] if j in out[k]['opt'] else ' ' for k in F)
        if a!=n:print('%4d old'%j,a);print('     new',n,{x:sum(out[k]['opt'][j]['into']==x for k in F if j in out[k]['opt']) for x in('feet','run','space')})
if w=='c1':
    for k,i,j in((87,1,4),(176,4,11),(328,13,30)):print('completed pass',k,i,'->',j,out[k]['opt'].get(j,{}).get('lab'),out[k]['opt'].get(j,{}).get('s'))
