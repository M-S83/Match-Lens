"""tactical reasoning for goal 1. one yardstick, in metres: how close to goal the ball could be run before an opponent in front meets it.
the same yardstick is used for carrying and for every pass, so they can be compared. it then ranks moments, defenders and options and
writes its own findings. nothing about the goal is told to it except who has the ball and when the shot came."""
from passes2 import *
import pm3
N=json.load(open('g2/v3_g1.json'));GOAL=np.array([-LH,W/2]);ME=45;SHOT=638
OFF4=np.array([(556,-.5,-1.6),(564,-.4,-.8),(572,-.7,0),(580,-.8,.8),(588,-.7,1.3),(600,-1.2,2.1),(612,-1.1,2.),(626,-1.,1.7),(638,-.6,.9)])   # white 4 from the head, feet hidden
def state(k):
    F=frame(k);c=next(q for q in F if q['id']==ME)
    if k>=556:
        F=[q for q in F if q['id'] not in(57,99)];f=lambda a:next(q for q in frame(a) if q['id']==ME)['p']+[np.interp(a,OFF4[:,0],OFF4[:,i]) for i in(1,2)]
        a,b=max(556,k-6),min(638,k+6);F.append(dict(id=57,team='W',p=np.array(f(k)),v=(np.array(f(b))-f(a))/((b-a)/30),gk=False))
    return F,c,np.array(N[str(k)]['ball'])
def reach(b,T,E,speed=5.5,A=pm3.BASE):
    """distance from goal at which a goal-side opponent meets a ball carried from b towards goal, starting T seconds from now; and who"""
    g=GOAL-b;D=np.linalg.norm(g);u=g/D;s=np.arange(.5,max(D-1,.6),.5);X=b+s[:,None]*u;t=T+s/speed;Q=[q for q in E if (q['p']-b)@u>1. and not q['gk']]
    if not Q:return 1.,None
    a=pm3.arr(X,np.array([q['p'] for q in Q]),np.array([q['v'] for q in Q]),A);h=np.where(a.min(1)<=t)[0]
    return (1.,None) if not len(h) else (float(D-s[h[0]]),Q[int(a[h[0]].argmin())]['id'])
def flight(b,t,kind):
    L=np.linalg.norm(t-b);return L/12 if kind=='ground' else np.sqrt(2*L*1.12*np.tan(np.radians(35))/9.81)
def ahead(p,E):D=np.linalg.norm(p-GOAL);return sum(np.linalg.norm(q['p']-GOAL)<D-.5 and not q['gk'] for q in E)
def analyse(A=pm3.BASE,speed=5.5):
    R={}
    for k in range(506,640,2):
        F,c,b=state(k);E=[q for q in F if q['team']=='W'];D=np.linalg.norm(b-GOAL);carry,who=reach(b,0,E,speed,A);n=min(E,key=lambda q:np.linalg.norm(q['p']-b));P={}
        for j,o in N[str(k)]['opt'].items():
            if o['lab'] in('offside','covered'):continue
            t=np.array(o['target']);v,w=reach(t,flight(b,t,o['kind'])+.4,E,speed,A);P[j]=dict(lab=o['lab'],end=v,out=ahead(b,E)-ahead(t,E),gain=D-np.linalg.norm(t-GOAL),room=min(np.linalg.norm(q['p']-t) for q in E),better=carry-v)
        R[k]=dict(D=D,carry=carry,meets=who,near=(n['id'],float(np.linalg.norm(n['p']-b))),front=ahead(b,E),P=P)
    return R
def turning(R,w=20):
    ks=sorted(R);c=np.array([R[k]['carry'] for k in ks]);c=np.array([np.median(c[max(0,i-3):i+4]) for i in range(len(c))]);n=w//2
    # gain in closeness beyond what the carry itself covered: the picture opened, not just the ball moved
    d=np.array([(c[i]-c[i+n])-(R[ks[i]]['D']-R[ks[i+n]]['D']) for i in range(len(ks)-n)]);i=int(d.argmax());return ks[i],ks[i+n],float(d[i]),c,ks
if __name__=='__main__':
    R=analyse();a,b,d,c,ks=turning(R)
    print(' k     t   to goal carry-ends-at met-by  nearest   in front')
    for k,x in zip(ks,c):
        if (k-506)%6==0:r=R[k];print(k,'%.1f'%(310+k/30),'%5.1f %5.1f'%(r['D'],x),r['meets'],r['near'][0],'%.1f'%r['near'][1],r['front'],{j:(p['lab'],'ends %.0f'%p['end'],'out %d'%p['out'],'better %+.0f'%p['better'],'room %.0f'%p['room']) for j,p in r['P'].items()})
    print('TURNING POINT frames',a,b,'5:%.1f to 5:%.1f'%(10+a/30,10+b/30),'opened %.1f m'%d)
    S={}
    for A in pm3.ALT:
        for sp in(5.,6.):x=turning(analyse(A,sp));S.setdefault((x[0]+x[1])//2//10*10,[]).append(x[2])
    print('under 64 other settings the middle of the window falls at',{int(k):len(v) for k,v in sorted(S.items())})
