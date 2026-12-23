import io,contextlib,sys,os,subprocess
with contextlib.redirect_stdout(io.StringIO()):
    s=open('shot2c.py').read();exec(s[:s.index("for cd in(.005")])
    V=fit(.012,B,S).x
import cv2,numpy as np,json
from PIL import Image,ImageDraw,ImageFont
import geo2
from facts2 import O,by,at
FD='/usr/share/fonts/opentype/inter/';F=lambda n,z:ImageFont.truetype(FD+f'Inter-{n}.otf',z);H1,Bd,Sm=F('SemiBold',30),F('Regular',22),F('Medium',17);AC=(255,190,70)
_s=open('../../work/film.py').read();exec(_s[_s.index('def panel'):_s.index('# start frame')].replace(',H)',',H1)').replace('font=H,','font=H1,').replace('720-h-36','720-h-14'))
# ---------- ball picture track
A={330:(844,362),340:(882,340),396:(243,98),402:(328,137),408:(397,189),414:(452,246),420:(531,275),426:(673,267),432:(798,276),438:(893,297),444:(912,332),450:(855,314),456:(751,286),462:(656,282),468:(559,295),474:(477,325),480:(454,306),486:(456,280),492:(455,272),498:(450,277),504:(444,295),540:(425,284),546:(410,300),552:(381,305),564:(382,282),570:(447,280),576:(492,288),588:(549+90,280),594:(753,317),600:(825,326),606:(835,325),612:(822,332),618:(808,342),624:(859,353),630:(954,361),636:(1020,372),640:(989,388),642:(956,378),650:(808,324),654:(747,303),660:(675,289),666:(622,291)}
ak=sorted(A);BP={}
for k in range(330,667):
    if 345<k<394 or 507<k<538:continue      # out of shot / hidden by legs
    g=[np.interp(k,ak,[A[a][i] for a in ak]) for i in(0,1)];b=ball(k,g,26) if not 645<k<649 else None
    if b:BP[k]=np.array(b,float)
def bp(k):
    if k in BP:return BP[k]
    n=[a for a in BP if abs(a-k)<=4];lo=[a for a in n if a<k];hi=[a for a in n if a>k]
    if lo and hi:a,b=max(lo),min(hi);return BP[a]+(BP[b]-BP[a])*(k-a)/(b-a)
def person(i,k):
    t=by[i];a=np.array(t['k'])
    if k<a[0] or k>a[-1]:return None
    return [np.interp(k,a,np.array(t['p'])[:,j]) for j in(0,1)],[np.interp(k,a,np.array(t['b'])[:,j]) for j in range(4)]
# ---------- map (attacking left, near touchline at the bottom)
MW,MH=356,236
def mp(p):return int(14+(p[0]+LH)/(2*LH)*(MW-28)),int(MH-12-(p[1]/W)*(MH-24))
def minimap(im,k):
    m=np.full((MH,MW,3),(38,58,30),np.uint8);L=lambda a,b:cv2.line(m,mp(a),mp(b),(150,170,150),1,cv2.LINE_AA)
    for a,b in(((-LH,0),(LH,0)),((LH,0),(LH,W)),((LH,W),(-LH,W)),((-LH,W),(-LH,0)),((0,0),(0,W))):L(a,b)
    cv2.ellipse(m,mp((0,W/2)),(int(9.15/(2*LH)*(MW-28)),int(9.15/W*(MH-24))),0,0,360,(150,170,150),1,cv2.LINE_AA)
    for s in(-1,1):
        e=s*LH;i=s*(LH-16.5);L((e,W/2-20.16),(i,W/2-20.16));L((i,W/2-20.16),(i,W/2+20.16));L((i,W/2+20.16),(e,W/2+20.16));cv2.line(m,mp((e,W/2-3.66)),mp((e,W/2+3.66)),(255,255,255),3)
    tr=[person(45,q) for q in range(504,min(k,641)+1,4)] if k>=504 else [];tr=[mp(t[0]) for t in tr if t]
    for a,b in zip(tr[:-1],tr[1:]):cv2.line(m,a,b,(70,190,255),2,cv2.LINE_AA)
    for i,p in at(k,None,5).items():
        t=by[i]['team']
        if t=='R' and p[1]>5 and not 1<p[1]<W-6 or p[1]>W-3.5 or t=='?':continue
        c={'Y':(0,225,255),'W':(245,245,245),'R':(20,20,20),'K':(120,50,150)}[t]
        cv2.circle(m,mp(p),5,c,-1,cv2.LINE_AA)
        if i==45:cv2.circle(m,mp(p),9,(70,190,255),2,cv2.LINE_AA)
    im[16:16+MH,1280-16-MW:1280-16]=cv2.addWeighted(im[16:16+MH,1280-16-MW:1280-16],.12,m,.88,0);return im
def base(k):return cv2.imread(f'g1/frames/{k:05d}.jpg')
def marks(im,k,ring=True):
    b=bp(k)
    if ring and b is not None:cv2.circle(im,(int(b[0]),int(b[1])),17,(70,190,255),2,cv2.LINE_AA)
    s=person(45,k)
    if s and k>=490:
        x0,y0,x1,y1=s[1];c=(int((x0+x1)/2),int(y1));cv2.ellipse(im,c,(int((y1-y0)*.34),int((y1-y0)*.10)),0,-30,210,(70,190,255),2,cv2.LINE_AA)
    return im
CAP=[(330,'5:21','A yellow centre-back hit it long, first time','The ball came inside, and the next touch sent it upfield.','Seen clearly',0),
(415,'5:24','A white defender headed it out','The ball stayed in the middle of the pitch.','Seen clearly',0),
(446,'5:24','White #8 headed it back the other way','That sent it towards the white goal.','Seen clearly',0),
(503,'5:26','The scorer got there first','White #12 was about 2 m away and #4 about 3 m away.\nThe goal was about 43 m away.','Seen clearly and measured',2.4),
(551,'5:28','The scorer nudged it past #4','Two white players were within about 2 m.','Seen clearly and measured',2.0),
(572,'5:29','The scorer carried it towards goal','About 15 m in 2.9 seconds, from the nudge to the shot.','Measured',0)]
OUT=[]
SCR=os.environ.get('CLIP_OUT','g1/film');os.makedirs('g1',exist_ok=True)
wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r','30','-i','-','-c:v','libx264','-crf','19','-preset','veryfast','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',SCR+'.mp4'],stdin=subprocess.PIPE)
def put(im,n=1):
    for _ in range(int(n)):wr.stdin.write(im.astype(np.uint8).tobytes());OUT.append(1)
put(card('Goal at 5:32',['One player won a loose ball in midfield,','carried it through and scored from about 25 m.'],'Times are the video clock. Distances are measured from the pitch markings and goal.'),90)
cur=None
for k in range(325,641):
    im=minimap(marks(base(k),k),k) if k in CAM else base(k)
    for c in CAP:
        if c[0]==k:cur=c
    if cur:
        im=panel(im,*cur[1:5]);
        if cur[0]==k and cur[5]:put(im,cur[5]*30)
    put(im)
# ---------- the shot: freeze, then one fifth speed with flight and height
q=path(V,np.arange(0,26/30,1/300),.012);pt=lambda k:q[min(len(q)-1,max(0,int(round((k-T0)*10))))]
D=np.hypot(V[0]+LH,V[1]-W/2);im=marks(base(641),641);im=panel(im,'5:31',f'The shot was hit from about {D:.0f} m','White #4 was within about 1 m, right behind the scorer.\nFive white outfield players were in shot, plus the goalkeeper.','Seen clearly and measured');put(im,80)
assert 24<D<27
_b=path(V,[ (666-641)/30 ],.012)[0];print('bounce to line %.1f m'%(_b[0]+LH));assert 2.4<_b[0]+LH<4
for k in range(642,692):
    im=base(k);
    if k<=666:
        P=px(np.array([pt(a) for a in np.linspace(641.3,k,max(2,(k-641)*3))]),k).astype(int);cv2.polylines(im,[P.reshape(-1,1,2)],False,(70,190,255),3,cv2.LINE_AA)
        p=pt(k);u=px([p,[p[0],p[1],0]],k).astype(int);cv2.line(im,tuple(u[0]),tuple(u[1]),(255,255,255),1,cv2.LINE_AA)
        cv2.circle(im,tuple(u[1]),4,(255,255,255),-1,cv2.LINE_AA);b=bp(k);b=u[0] if b is None else b.astype(int);cv2.circle(im,tuple(b),17,(70,190,255),2,cv2.LINE_AA)
        c=('5:31','The shot averaged about 96 km/h','It rose to about 1.1 m. The white line shows\nits height above the grass.','Measured from the ball and its shadow')
    elif k<671:c=('5:32','It bounced about 3 m before the goal line','Dust came up where it landed.','Seen clearly and measured')
    else:c=('5:32','It went in at the far post','It passed the goalkeeper’s outstretched hand. Whether there\nwas a touch on it could not be seen.','Seen clearly, touch unclear')
    im=panel(im,*c);put(im,5 if k<689 else 25)
# ---------- 3D view of the shot only, drawn from the measured positions
def view(Cv,tg,f=1050):
    d=np.array(tg,float)-Cv;d/=np.linalg.norm(d);r=np.cross(d,[0,0,1]);r/=np.linalg.norm(r);u=np.cross(r,d);R=np.array([r,-u,d])
    def P(X):
        c=(np.atleast_2d(np.array(X,float))-Cv)@R.T;return np.c_[c[:,0]/np.maximum(c[:,2],.1)*f+640,c[:,1]/np.maximum(c[:,2],.1)*f+262,c[:,2]]
    return P
ids=[i for i in at(640,None,4) if by[i]['team'] in'YWK' and i!=45 and at(640)[i][1]<W-3]
yt=lambda k:np.array(person(45,k)[0]);Q3=np.vstack([q,np.linspace(q[-1],[-LH-.8,36.1,.75],50)])   # after the bounce: simple straight join
def white4(k):   # legs hidden behind the scorer, so placed from the head at 1.76 m
    o=[]
    for i in(99,109):
        t=by[i]
        for a,b in zip(t['k'],t['b']):
            if 626<=a<=649 and i==99 or 650<=a<=662 and i==109:o.append((a,*ground([(b[0]+b[2])/2,b[1]],a,1.76)[0]))
    o=np.array(sorted(o));m=abs(o[:,0]-k)<=8;return o[m,1:].mean(0) if m.any() else o[abs(o[:,0]-k).argmin(),1:]
_d4=[np.linalg.norm(white4(k)-yt(k)) for k in range(638,646,2)];print('white #4 to scorer at the strike (m)',np.round(_d4,1));assert max(_d4)<1.3
def frame3(k,cv_):
    P=view(np.array(cv_),(-LH+8,W/2+1.0,1.0));im=np.zeros((720,1280,3),np.uint8);im[:]=(52,40,30)
    hz=int(P([[-LH-300,W/2,0]])[0,1]);im[max(0,hz):]=(44,82,40)
    def poly(X,c):
        z=P(X);cv2.fillPoly(im,[z[:,:2].astype(int)],c,cv2.LINE_AA)
    for n,x in enumerate(np.arange(-LH,-6,5.5)):poly([[x,0,0],[x+5.5,0,0],[x+5.5,W,0],[x,W,0]],(52,100,48) if n%2 else (46,90,43))
    def ln(X,c,w):
        z=P(X)
        for a,b in zip(z[:-1],z[1:]):
            if min(a[2],b[2])>.5:cv2.line(im,(int(a[0]),int(a[1])),(int(b[0]),int(b[1])),c,w,cv2.LINE_AA)
    e=-LH;wh=(215,225,215)
    ln([[e,0,0],[e,W,0]],wh,2);ln([[e,W,0],[0,W,0]],wh,2);ln([[e,W/2-20.16,0],[e+16.5,W/2-20.16,0],[e+16.5,W/2+20.16,0],[e,W/2+20.16,0]],wh,2);ln([[e,W/2-9.16,0],[e+5.5,W/2-9.16,0],[e+5.5,W/2+9.16,0],[e,W/2+9.16,0]],wh,2)
    a=np.arccos(5.5/9.15);t=np.linspace(-a,a,30);ln(np.c_[e+11+9.15*np.cos(t),W/2+9.15*np.sin(t),0*t],wh,2)
    for y in np.linspace(W/2-3.66,W/2+3.66,19):ln([[e-1.6,y,0],[e-1.2,y,2.44],[e,y,2.44]],(110,120,110),1)
    for z in np.linspace(0,2.44,8):ln([[e-1.5,W/2-3.66,z],[e-1.5,W/2+3.66,z]],(110,120,110),1)
    ob=[(P([[*p,0]])[0,2],p,by[i]['team'],i) for i,p in at(k,None,8).items() if i in ids and i not in(99,109)]+[(P([[*white4(k),0]])[0,2],white4(k),'W',99)]+[(P([[*yt(k),0]])[0,2],yt(k),'S',45)]
    j=int(np.clip((k-T0)*10,0,len(Q3)-1));b=Q3[j]
    def bodies(sel):
        for dep,p,t,i in sorted(sel,key=lambda o:-o[0]):
            c={'Y':(30,215,245),'S':(30,215,245),'W':(240,240,240),'K':(110,45,140)}[t];s=1050/dep;f0,h0=P([[*p,0]])[0],P([[*p,1.55]])[0];f0=f0.astype(int);h0=h0.astype(int);w=max(3,int(.42*s))
            cv2.ellipse(im,tuple(int(v) for v in f0[:2]),(int(.45*s),int(.16*s)),0,0,360,(30,58,28),-1,cv2.LINE_AA)
            mid=((f0+h0)/2).astype(int);cv2.line(im,tuple(int(v) for v in f0[:2]),tuple(int(v) for v in mid[:2]),(200,90,40) if t in'YS' else (45,45,45) if t=='W' else c,max(2,int(w*.62)),cv2.LINE_AA);cv2.line(im,tuple(int(v) for v in mid[:2]),tuple(int(v) for v in h0[:2]),c,w,cv2.LINE_AA)
            hd=P([[*p,1.72]])[0];cv2.circle(im,(int(hd[0]),int(hd[1])),max(2,int(.13*s)),(120,150,180),-1,cv2.LINE_AA)
            if t=='S':cv2.ellipse(im,tuple(int(v) for v in f0[:2]),(int(.7*s),int(.25*s)),0,0,360,(70,190,255),2,cv2.LINE_AA)
    bd=P([b])[0,2];bodies([o for o in ob if o[0]>=bd])
    ln([[e,W/2-3.66,0],[e,W/2-3.66,2.44],[e,W/2+3.66,2.44],[e,W/2+3.66,0]],(250,250,250),4)
    ln(np.c_[Q3[:j+1,:2],0*Q3[:j+1,2]][::6] if j>12 else [b*[1,1,0]]*2,(25,50,25),3);ln(Q3[:j+1:4] if j>8 else [b,b],(70,190,255),3)
    z=P([b])[0];cv2.circle(im,(int(z[0]),int(z[1])),max(4,int(.13*1050/z[2])),(120,250,250),-1,cv2.LINE_AA);bodies([o for o in ob if o[0]<bd]);return im
def cam3(u):a=np.array([-10,18.5,6.5]);b=np.array([-20,9.5,5.0]);u=u*u*(3-2*u);return a+(b-a)*u
C3=[('5:31','The same shot in 3D','Drawn from measured positions. Bodies are simple shapes.','Reconstruction'),('5:31','White #4 was within about 1 m','Five white outfield players and the goalkeeper were in shot.','Reconstruction'),('5:32','It travelled across goal to the far post','The path after the bounce is approximate.','Reconstruction')]
N=0
for i in range(100):put(panel(frame3(641,cam3(0)),*C3[0 if i<50 else 1]))
sp=np.arange(641,672.5,.22)
for i,k in enumerate(sp):im3=panel(frame3(float(k),cam3(i/len(sp))),*C3[1 if k<650 else 2]);put(im3)
put(im3,45)
put(card('What was measured',['Shot distance: about 25 m, give or take 1 m','Average shot speed: about 96 km/h (95 to 100 by four methods)','Highest point: about 1.1 m','Not clear: whether the goalkeeper touched it, and the scorer’s number'],'Positions are good to about half a metre in the middle and a metre at the far side.'),190)
wr.stdin.close();wr.wait();print('seconds',len(OUT)/30)
