from passes2 import *
import cv2
L={int(k):v for k,v in json.load(open(__import__('os').environ.get('PASSFILE','g1/passlive.json'))).items()};_T={k:{j:np.mean([L[q]['opt'][j]['target'] for q in range(k-6,k+7) if q in L and j in L[q]['opt'] and L[q]['opt'][j]['lab'] in('on','tight')] or [o['target']],0) for j,o in e['opt'].items()} for k,e in L.items()}
for k in L:
    for j in L[k]['opt']:L[k]['opt'][j]['target']=_T[k][j].tolist()      # steady the arrow tips
GRN=(90,220,90);AM=(60,190,255);GR=(165,165,165);LC={'on':GRN,'tight':AM,'covered':GR,'offside':GR}
def arrow(im,k,a,t,kind,col,w,dash=0):
    a=np.array(a);t=np.array(t);d=np.linalg.norm(t-a);u=np.linspace(0,1,41);h=4*min(6,.16*d)*u*(1-u) if kind=='loft' else 0*u
    q=px(np.c_[a+(t-a)*u[:,None],h],k)
    if np.abs(q).max()>6000:return
    for j in range(40):
        if dash and j%4>1:continue
        cv2.line(im,tuple(int(v) for v in q[j]),tuple(int(v) for v in q[j+1]),col,w,cv2.LINE_AA)
    v=q[40]-q[37];n=np.linalg.norm(v)
    if n>1 and not dash:
        v/=n;r=np.array([-v[1],v[0]]);s=6+2*w;cv2.fillPoly(im,[np.array([q[40]+v*4,q[40]-v*s+r*s*.6,q[40]-v*s-r*s*.6]).astype(int)],col,cv2.LINE_AA)
def opts(im,k,live=False,ids=False):
    e=L.get(k) or L.get(k-1)
    if not e:return im
    b=e['ball']
    for j,o in sorted(e['opt'].items(),key=lambda x:{'covered':0,'offside':0,'tight':1,'on':2}[x[1]['lab']]):
        l=o['lab']
        if live and l in('covered','offside'):continue
        g=l in('on','tight');arrow(im,k,b,o['target'] if g else o['p'],o['kind'] if g else 'g',LC[l],{'on':4,'tight':3}.get(l,1)-(1 if live else 0),not g)
        if ids:u=px([[*o['p'],1.9]],k)[0].astype(int);cv2.putText(im,f"{j}{'^' if o['kind']=='loft' else ''} {o['s']}",(int(u[0])-20,int(u[1])),0,.5,(255,0,255),1,cv2.LINE_AA)
    return im
if __name__=='__main__':
    r=[cv2.resize(opts(cv2.imread(f'g1/frames/{k:05d}.jpg'),k,ids=True),(1120,630)) for k in(506,552,580,610,626,638)]
    cv2.imwrite('g1/pv.jpg',np.vstack([np.hstack(r[i:i+2]) for i in(0,2,4)]))
    for k in(346,350,352):print(k,[(q['id'],q['team'],q['p'].round(1).tolist()) for q in frame(k) if np.linalg.norm(q['p']-[19,24])<6])
