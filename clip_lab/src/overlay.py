import json,cv2,numpy as np,sys,os,subprocess
from geom import *
from stitch import smooth,dom
from PIL import Image,ImageDraw,ImageFont
COL={'sky':(245,200,110),'navy':(200,70,30),'red':(60,70,235),'yellow':(60,235,235),'black':(40,40,40)}  # BGR
def font(s,b=True):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if b else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'):
        if os.path.exists(p): return ImageFont.truetype(p,s)
    return ImageFont.load_default(s)
MW,MH=250,300; Y0,Y1=-2,62  # radar: half pitch plus, metres
def m2r(g): return np.array([(g[0]+36)/72*MW,(Y1-g[1])/(Y1-Y0)*MH])
def radar_bg():
    im=np.full((MH,MW,3),(38,62,30),np.uint8); from lines import pitch_lines
    for n,s in pitch_lines(step=.5):
        p=np.array([m2r(q) for q in s]); cv2.polylines(im,[(p*8).astype(int)],False,(170,190,165),1,cv2.LINE_AA,3)
    return im
RB=radar_bg()
BG_={int(k):np.array(v) for k,v in json.load(open('ballground.json')).items()} if os.path.exists('ballground.json') else {}
class Scene:
    def __init__(s,tf,bf):
        s.P={}
        for t in json.load(open(tf)):
            F,P,S=smooth(t); d=dom(t)
            if d is None or abs(np.median(P[:,0]))>34.4: continue
            for f,p,v in zip(F,P,S): s.P.setdefault(int(f),[]).append((t['id'],d,p,v))
        B_=json.load(open(bf)); s.ball={}
        for a,b in zip(B_,B_[1:]):
            for k in range(a['k'],b['k']+1):
                w=(k-a['k'])/max(b['k']-a['k'],1)
                ra=rays(a['u'],a['k'])[0];rb=rays(b['u'],b['k'])[0]; s.ball[k]=(C+((1-w)*ra+w*rb)*60, b['k']-a['k']<=3)
    def draw(s,k,im,labels=True,trail=14):
        ov=im.copy()
        for i,d,p,v in s.P.get(k,[]):
            a=np.linspace(0,2*np.pi,28); c=px(np.c_[p[0]+.55*np.cos(a),p[1]+.55*np.sin(a),0*a],k); cv2.polylines(ov,[(c*8).astype(int)],True,COL[d],2,cv2.LINE_AA,3)
        tr=[(j,s.ball[j]) for j in range(k-trail,k+1) if j in s.ball]
        for (a,(wa,_)),(b,(wb,_)) in zip(tr,tr[1:]):
            q=px([wa,wb],k); cv2.line(ov,*(tuple(int(z) for z in x) for x in q),(40,190,255),max(1,int(4*(b-k+trail)/trail)),cv2.LINE_AA)
        if k in s.ball:
            q=px(s.ball[k][0],k)[0]; cv2.circle(ov,(int(q[0]),int(q[1])),11,(40,190,255) if s.ball[k][1] else (150,150,150),2,cv2.LINE_AA)
        r=RB.copy()
        for i,d,p,v in s.P.get(k,[]):
            q=m2r(p); 
            if 0<=q[1]<MH: cv2.circle(r,(int(q[0]*8),int(q[1]*8)),40,COL[d],-1,cv2.LINE_AA,3); cv2.circle(r,(int(q[0]*8),int(q[1]*8)),40,(235,235,235),1,cv2.LINE_AA,3)
        if k in s.ball:
            w=s.ball[k][0]; g=C+(w-C)*((.11-C[2])/(w[2]-C[2])); g=BG_.get(k,g); q=m2r(g); cv2.circle(r,(int(q[0]),int(q[1])),4,(40,190,255),-1,cv2.LINE_AA)
        x,y=1280-MW-20,20; ov[y:y+MH,x:x+MW]=(.18*ov[y:y+MH,x:x+MW]+.82*r).astype(np.uint8); return ov
def writer(path,fps=30,size='1280x720'):
    return subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',size,'-r',str(fps),'-i','-','-c:v','libx264','-crf','19','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',path],stdin=subprocess.PIPE)
if __name__=='__main__':
    S=Scene(sys.argv[1],sys.argv[2]);a,b=int(sys.argv[3]),int(sys.argv[4]);w=writer(sys.argv[5])
    for k in range(a,b): w.stdin.write(S.draw(k,cv2.imread(B+f'frames/{k:05d}.jpg')).tobytes())
    w.stdin.close();w.wait()
