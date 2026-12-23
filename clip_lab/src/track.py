import json,glob,os,cv2,numpy as np
from collections import Counter,defaultdict
from scipy.optimize import linear_sum_assignment
from geom import *
def nms(d):
    d=sorted(d,key=lambda x:-x[2]);o=[]
    for a in d:
        for b in o:
            iw=min(a[5],b[5])-max(a[3],b[3]);ih=min(a[6],b[6])-max(a[4],b[4])
            if iw>0 and ih>0:
                A=(a[5]-a[3])*(a[6]-a[4]);Bb=(b[5]-b[3])*(b[6]-b[4]);i=iw*ih
                if i/(A+Bb-i)>.5 or i/min(A,Bb)>.8: break
        else:o.append(a)
    return o
def kit(im,b):
    x0,y0,x1,y1=b;w,h=x1-x0,y1-y0
    c=im[int(y0+.18*h):int(y0+.5*h),int(x0+.25*w):int(x1-.25*w)+1]
    if c.size<30: return None
    q=cv2.cvtColor(c,cv2.COLOR_BGR2HSV).reshape(-1,3).astype(int);H,S_,V_=q.T
    n=~((H>30)&(H<62)&(S_>90)&(V_<190)); q=q[n]
    if len(q)<8: return None
    H,S_,V_=q.T
    f={'sky':((H>92)&(H<118)&(V_>135)&(S_>40)),'navy':((H>105)&(H<135)&(V_<=135)&(S_>95)),'red':(((H<12)|(H>170))&(S_>120)&(V_>110)),'yellow':((H>22)&(H<48)&(S_>120)&(V_>=190)),'black':((V_<75)&(S_<=95))}
    s={k:v.mean() for k,v in f.items()}; k=max(s,key=s.get); return (k,float(s[k])) if s[k]>.2 else None
def load(k):
    p=B+f'det/{k:05d}.json'
    if not os.path.exists(p): return None
    d=json.load(open(p)); im=cv2.imread(B+f'frames/{k:05d}.jpg'); o=[]
    for a in nms([x for x in d if x[1]==1]):
        b=a[3:]; g=ground([((b[0]+b[2])/2,b[3]-1)],k)[0]
        if abs(g[0])>35.5 or not -4<g[1]<107: continue
        h=np.linalg.norm(px([[*g,1.8]],k)[0]-px([[*g,0]],k)[0])
        if not .45<(b[3]-b[1])/h<1.5: continue
        o.append(dict(b=b,g=g,p=a[2],kit=kit(im,b)))
    return o
def run(fr,fps=30.):
    T=[];nid=0
    for k in fr:
        D=load(k)
        if D is None: continue
        act=[t for t in T if k-t['f'][-1]<=45]
        M=np.full((len(act),len(D)),1e3)
        for i,t in enumerate(act):
            dt=(k-t['f'][-1])/fps; pr=t['x']+t['v']*min(dt,.6); top=t['kit'].most_common(1); top=top[0][0] if top and sum(t['kit'].values())>3 else None
            for j,d in enumerate(D):
                r=np.linalg.norm(d['g']-pr); gate=.9+4*dt+.012*d['g'][1]
                if r<gate:
                    c=r/gate
                    if top and d['kit'] and d['kit'][0]!=top: c+=1.2*d['kit'][1]
                    if c<1.3: M[i,j]=c
        used=set()
        if len(act):
            for i,j in zip(*linear_sum_assignment(M)):
                if M[i,j]>=1e3: continue
                t=act[i];d=D[j];dt=max((k-t['f'][-1])/fps,1/fps);pr=t['x']+t['v']*dt;e=d['g']-pr
                a=.45;b=.12; nx=pr+a*e; t['v']=np.clip(t['v']+b*e/dt,-9.5,9.5);t['x']=nx
                t['f'].append(k);t['g'].append(d['g'].tolist());t['b'].append(d['b']);used.add(j)
                if d['kit']: t['kit'][d['kit'][0]]+=d['kit'][1]
        for j,d in enumerate(D):
            if j not in used and d['p']>.45:
                T.append(dict(id=nid,f=[k],g=[d['g'].tolist()],b=[d['b']],x=d['g'].copy(),v=np.zeros(2),kit=Counter({d['kit'][0]:d['kit'][1]} if d['kit'] else {})));nid+=1
    return T
if __name__=='__main__':
    import sys
    a,b=int(sys.argv[1]),int(sys.argv[2]); T=run(range(a,b))
    out=[dict(id=t['id'],f=t['f'],g=t['g'],b=t['b'],kit=dict(t['kit'])) for t in T if len(t['f'])>=8]; json.dump(out,open(f'tracks_{a}.json','w'))
    print(len(T),'raw',len(out),'kept'); 
    for t in out: s=sum(t['kit'].values()) or 1; print(t['id'],t['f'][0],t['f'][-1],len(t['f']),{k:round(v/s,2) for k,v in sorted(t['kit'].items(),key=lambda x:-x[1])[:2]},np.round(t['g'][0],1).tolist(),np.round(t['g'][-1],1).tolist())
