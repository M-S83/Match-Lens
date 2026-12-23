"""film of goal 2: real clip, measured graphics, available passes, slow replay and a 3D view of the finish"""
import cv2,numpy as np,json,os,subprocess
from PIL import Image,ImageDraw,ImageFont
from geo_g2 import *
from high9 import fly
import pview_g2 as pview
FD='/usr/share/fonts/opentype/inter/';F=lambda n,z:ImageFont.truetype(FD+f'Inter-{n}.otf',z);H1,Bd,Sm=F('SemiBold',30),F('Regular',22),F('Medium',17);AC=(255,190,70)
_s=open('../../work/film.py').read();exec(_s[_s.index('def panel'):_s.index('# start frame')].replace(',H)',',H1)').replace('font=H,','font=H1,').replace('720-h-36','720-h-14'))
f2=open('film2.py').read()
def at(k,_=None,g=5):
    r={}
    for t in O:
        a=np.array(t['k'])
        if a[0]<=k<=a[-1] and abs(a-k).min()<=g:r[t['id']]=np.array([np.interp(k,a,np.array(t['p'])[:,j]) for j in(0,1)])
    return r
O=json.load(open('g2/T.json'));by={t['id']:t for t in O}
m=f2[f2.index('MW,MH=356,236'):f2.index('def base(k)')];a=m.index("    tr=[person");b=m.index("    for i,p in at(k,None,5)");m=m[:a]+"    trail(m,k)\n"+m[b:];m=m.replace("if i==45:","if i==star(k):");exec(m)
V9=json.load(open('g2/high9.json'));P9=fly(V9,np.arange(0,96)/30,.012,V9[6],V9[7:9])     # ball, frames 145..240
def trail(m,k):
    if 145<=k<=262:
        q=[mp(p) for p in P9[:max(2,int(min(k,240)-145)):3]]
        for a,b in zip(q[:-1],q[1:]):cv2.line(m,a,b,(70,190,255),2,cv2.LINE_AA)
def star(k):return 20 if k<200 else 74 if k>=390 else -1
B={421:(379,425),422:(376,425),423:(366,425),424:(355,424),425:(352,425),406:(469,460),407:(468,461),408:(463,461)}
def base(k):return cv2.imread(f'g2/frames/{k:05d}.jpg')
def ring(im,p):cv2.circle(im,(int(p[0]),int(p[1])),17,(70,190,255),2,cv2.LINE_AA)
def flight(im,k):
    if 145<=k<=240:
        n=k-145;q=px(P9[:n+1],k).astype(int)
        if n>1:cv2.polylines(im,[q[-26:].reshape(-1,1,2)],False,(70,190,255),3,cv2.LINE_AA)
        if 0<q[-1][1]<720 and 0<q[-1][0]<1280:ring(im,q[-1])
    elif k in B:ring(im,B[k])
    return im
CAP=[(0,'92:29','A white free kick came in from the right','Yellow headed it clear.','Seen clearly',0),
(80,'92:32','White #9 got to the clearance','It was dropping out of the air on the right.','Seen clearly',0),
(145,'92:34','#9 sent it high into the box, first time','It rose to about 14 m, out of the picture, and was in the air\nfor about 3.2 seconds.','Measured from the way up and the way down',0),
(240,'92:37','White #18 won the first header','It bounced down, then looped across to the far post.','Seen clearly',1.6),
(304,'92:39','White #6 went up for it beyond the far post','It came back into the middle.','Seen clearly',1.6),
(347,'92:40','White #11 tried an overhead kick','It hit yellow #17 from close range. White players put their arms up.\nWhat they were appealing for is not clear.','Seen clearly, appeal unclear',2.4),
(375,'92:41','White #12 headed it back across goal','It reached the goalkeeper’s feet.','Seen clearly',1.2),
(389,'92:42','The referee put both arms out','That looks like the signal to play on.','Looks like advantage',1.2),
(408,'92:42','White #6 slid in','The last touch is hidden behind yellow #5.\n#6 is the most likely, and team-mates ran to #6 afterwards.','Likely',2.2),
(421,'92:43','It went in','The ball was in the net, just inside the far post.','Seen clearly and measured',2.4)]
CAP=[tuple(x.replace('\\\n','\n') if isinstance(x,str) else x for x in c) for c in CAP]
CAP=[tuple(x.replace(chr(92)+'n',chr(10)) if isinstance(x,str) else x for x in c) for c in CAP]
# ---------- 3D
exec(f2[f2.index('def view(Cv'):f2.index('ids=[i for i')])
g=f2[f2.index('def frame3('):f2.index("    ob=[(P([[*p,0]])")].replace("(-LH+8,W/2+1.0,1.0)","(-LH+2.2,W/2-1.6,.7)").replace("f=1050","f=1050")
g+='''    c0={'Y':(30,215,245),'W':(240,240,240),'K':(235,170,90),'S':(240,240,240)}
    b=ball3(k);items=[]
    for p,t in stand(k):
        if P([[*p,0]])[0,2]>2.5:items.append((P([[*p,0]])[0,2],p,t))
    def seg(a,b_,c,w):
        z=P([a,b_]);cv2.line(im,(int(z[0,0]),int(z[0,1])),(int(z[1,0]),int(z[1,1])),c,max(2,int(w*1050/z[:,2].mean())),cv2.LINE_AA)
    def bodies(sel):
        for dep,p,t in sorted(sel,key=lambda o:-o[0]):
            s=1050/dep;f0=P([[*p,0]])[0]
            cv2.ellipse(im,(int(f0[0]),int(f0[1])),(int(.45*s),int(.16*s)),0,0,360,(30,58,28),-1,cv2.LINE_AA)
            if t[0]=='L':                                   # on the ground: a low bar from feet to head
                q=np.array(LIE[t]);col=c0['W'] if t!='LK' else c0['K'];seg([*q[0],.16],[*(q[0]+q[1])/2,.18],(45,45,45) if t!='LK' else col,.2);seg([*(q[0]+q[1])/2,.18],[*q[1],.24],col,.36);h=P([[*(q[1]+.22*(q[1]-q[0])/np.linalg.norm(q[1]-q[0])),.26]])[0];cv2.circle(im,(int(h[0]),int(h[1])),max(2,int(.13*s)),(120,150,180),-1,cv2.LINE_AA);continue
            c=c0[t];lean=np.array([0,0.])
            seg([*p,0],[*p,.8],(200,90,40) if t=='Y' else (45,45,45) if t in'WS' else c,.26);seg([*p,.8],[*p,1.5],c,.42);h=P([[*p,1.72]])[0];cv2.circle(im,(int(h[0]),int(h[1])),max(2,int(.13*s)),(120,150,180),-1,cv2.LINE_AA)
            if t=='S':cv2.ellipse(im,(int(f0[0]),int(f0[1])),(int(.7*s),int(.25*s)),0,0,360,(70,190,255),2,cv2.LINE_AA)
    bd=P([b])[0,2];bodies([o for o in items if o[0]>=bd])
    ln([[e,W/2-3.66,0],[e,W/2-3.66,2.44],[e,W/2+3.66,2.44],[e,W/2+3.66,0]],(250,250,250),4)
    tr=[ball3(q) for q in np.arange(407,max(k,407.1),.5)]+[b];z=P(tr)[:,:2].astype(int);cv2.polylines(im,[z.reshape(-1,1,2)],False,(70,190,255),3,cv2.LINE_AA)
    z=P([b])[0];cv2.circle(im,(int(z[0]),int(z[1])),max(5,int(.13*1050/z[2])),(120,250,250),-1,cv2.LINE_AA);bodies([o for o in items if o[0]<bd]);return im
'''
G=lambda x,y:np.array([-LH+x,W/2+y])
B0=np.array([*G(3.4,-4.4),.25]);B1=np.array([*G(-.9,-3.4),.53])
def ball3(k):u=np.clip((k-410)/(421-410),0,1);return B0+(B1-B0)*u
YR,YG,N6A,N6B,N12,N11,GK=(4.3,-1.3+1.4),(-.2,-.1),(1.3,-4.8),(.3,-3.3),(3.2,-4.3),(3.4,-2.5),(.9,-2.1)
LIE={'L12':[G(3.0,-5.0),G(3.4,-3.7)],'L11':[G(2.8,-3.0),G(3.9,-2.2)],'LK':[G(1.6,-1.7),G(1.0,-2.7)]}
def stand(k):          # feet read at 92:42.8 and 92:43.2; #6 moves between the two
    u=np.clip((k-404)/10,0,1)
    return [(G(5.3,-7.6),'Y'),(G(5.9,-6.1),'Y'),(G(3.8,-1.6),'Y'),(G(*YR),'Y'),(G(*YG),'Y'),(G(*N6A)*(1-u)+G(*N6B)*u,'S'),(G(*N12),'L12'),(G(*N11),'L11'),(G(*GK),'LK' if k>=412 else 'K')]
SKIP=()
exec(g)
if __name__=='__main__':
    OUT=[];SCR=os.environ.get('CLIP_OUT','g2/film')
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r','30','-i','-','-c:v','libx264','-crf','19','-preset','veryfast','-threads','3','-pix_fmt','yuv420p','-movflags','+faststart',SCR+'.mp4'],stdin=subprocess.PIPE)
    def put(im,n=1):
        b=im.astype(np.uint8).tobytes()
        for _ in range(int(n)):wr.stdin.write(b);OUT.append(1)
    on=[j for j,o in pview.L[144]['opt'].items() if o['lab']=='on'];print('on',on);assert sorted(on)==['1','5']
    put(card('Goal at 92:43',['A free kick was half cleared, sent back in high,','and forced in after a scramble.'],'Times are the clock on the video. Distances are measured from the pitch markings and goal.'),100)
    cur=None
    for k in range(0,476):
        im=base(k)
        if k in CAM:im=minimap(flight(im,k),k) if k<=418 else flight(im,k)
        for c in CAP:
            if c[0]==k:cur=c
        if cur:
            im=panel(im,*cur[1:5])
            if cur[0]==k and cur[5]:put(im,cur[5]*30)
        put(im)
        if k==144:
            f=minimap(pview.opts(base(k),k),k);put(panel(f,'92:34','Two passes were on','To the team-mate about 6 m away, and to #14 about 14 m away.\nThe ball was still dropping, so either would have been played first time.\nGreen: on. Amber: tight. Dashed: covered.','Estimated from positions and speeds'),180)
    def zoom(k):
        x,y=px([[-LH,W/2-3.66,1.2]],min(k,440))[0];x0=int(np.clip(x-190,0,1280-512));y0=int(np.clip(y-120,0,720-288));f=cv2.resize(base(k)[y0:y0+288,x0:x0+512],(1280,720),interpolation=cv2.INTER_CUBIC)
        if k in B:cv2.circle(f,(int((B[k][0]-x0)*2.5),int((B[k][1]-y0)*2.5)),30,(70,190,255),2,cv2.LINE_AA)
        return f
    for k in range(396,434):put(panel(zoom(k),'92:42' if k<419 else '92:43','The finish again, slowed down','Ball ringed where it can be seen.','Seen clearly'),6)
    cam=lambda u:np.array([-LH+12,W/2+5.,5.2])+(np.array([-LH+11.3,W/2+3.4,5.0])-[-LH+12,W/2+5.,5.2])*u*u*(3-2*u)
    put(panel(frame3(407,cam(0)),'92:42','The finish in 3D','The ball was about 3 to 4 m from the goal line, among the bodies.\nBodies are simple shapes at estimated positions.','Reconstruction'),130)
    S3=np.arange(407,424,.14)
    for i,k in enumerate(S3):f=panel(frame3(float(k),cam(i/len(S3))),'92:43','#6 came in from beyond the far post','The ball was hidden for about 13 frames, so its path\nhere is a straight line between the two sightings.','Reconstruction');put(f)
    put(f,60)
    put(card('What is known, and what is not',['Certain: white scored, and yellow kicked off again at 93:20','Measured: #9’s ball rose to about 14 m and stayed up about 3.2 seconds','Likely: #6 had the last touch','Not clear: what white appealed for before the goal','Passes: worked out from who could reach the ball first'],'Only players in shot are counted.'),210)
    wr.stdin.close();wr.wait();print('seconds',len(OUT)/30)
