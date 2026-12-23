"""real footage with the system's own findings. one passage per run: c1|g1|g2"""
import sys,os,json,subprocess,cv2,numpy as np
w=sys.argv[1];BB=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/')
from say import say,load
lead,O,_=say(w);Q={o['q']:o for o in O};R0=load(w)[0];S=json.load(open(BB+f'clip2/brain/{w}.json'));FR={int(k):v for k,v in S['frames'].items()};KS=sorted(FR);from PIL import Image,ImageDraw,ImageFont
FD='/usr/share/fonts/opentype/inter/';F=lambda n,z:ImageFont.truetype(FD+f'Inter-{n}.otf',z);H1,Bd,Sm=F('SemiBold',30),F('Regular',22),F('Medium',17);AC=(255,190,70)
_s=open(BB+'work/film.py').read();exec(_s[_s.index('def panel'):_s.index('# start frame')].replace(',H)',',H1)').replace('font=H,','font=H1,').replace('720-h-36','720-h-14'))
if w=='c1':os.chdir(BB+'work');sys.path.insert(0,'.');import geom;px=geom.px;fp=geom.B+'frames/%05d.jpg';goal=S['goal']['MCI']
else:
    m=__import__('passes2' if w=='g1' else 'passes_g2');px=m.px;fp=BB+'clip2/'+w+'/frames/%05d.jpg';goal=S['goal']['Y' if w=='g1' else 'W']
goal=np.array(goal,float);GR=(110,220,90);YL=(70,190,255);RD=(90,90,255);BL=(255,200,110);WH=(245,245,245)
near=lambda k:min(KS,key=lambda a:abs(a-k));fr=lambda k:FR[near(k)];pl=lambda k,i:np.array(next(q['p'] for q in fr(k)['pl'] if q['id']==i));ball=lambda k:np.array(fr(k)['ball'])
def U(P_,k,z=0):P_=np.atleast_2d(P_);return px(np.c_[P_,np.full(len(P_),z)],k)
def poly(im,P_,k,c,th=3,fill=0,closed=False):
    u=U(P_,k);u=u[np.abs(u).max(1)<8000].astype(int)
    if fill:o=im.copy();cv2.fillPoly(o,[u],c,cv2.LINE_AA);im[:]=cv2.addWeighted(o,fill,im,1-fill,0)
    cv2.polylines(im,[u.reshape(-1,1,2)],closed,c,th,cv2.LINE_AA)
def ring(im,k,p,c,r=.9):a=np.linspace(0,2*np.pi,40);poly(im,p+r*np.c_[np.cos(a),np.sin(a)],k,c,3,0,True)
def arrow(im,k,a,b,c,th=4):
    a,b=np.array(a),np.array(b);poly(im,a+(b-a)*np.linspace(.03,1,20)[:,None],k,c,th);u=U([a+(b-a)*.94,b],k);v=u[1]-u[0];n=np.linalg.norm(v)
    if n>1:v/=n;r=np.array([-v[1],v[0]]);e=u[1];cv2.fillPoly(im,[np.array([e+v*8,e-v*12+r*10,e-v*12-r*10]).astype(int)],c,cv2.LINE_AA)
def tag(im,k,p,t,c):
    h=U([p],k,2.2)[0];P=Image.fromarray(im[...,::-1].copy());d=ImageDraw.Draw(P);f=F('SemiBold',19);L=d.textlength(t,font=f);x=float(np.clip(h[0]-L/2,8,1270-L));y=float(max(h[1]-22,4));d.rounded_rectangle([x-6,y-3,x+L+6,y+23],5,fill=(16,28,22));d.text((x,y),t,font=f,fill=tuple(int(v) for v in c[::-1]));im[:]=np.array(P)[...,::-1]
def lane(im,k,L):b=ball(k);u=(goal-b)/np.linalg.norm(goal-b);n=np.array([-u[1],u[0]]);poly(im,np.array([b+.6*u+1.5*n,b+L*u+1.5*n,b+L*u-1.5*n,b+.6*u-1.5*n]),k,YL,2,.38,True)
T_={'c1':'MCI','g1':'Y','g2':'W'}[w];X_=next(a for a in S['goal'] if a!=T_);med=lambda q,a:float(np.median([o[q][1][a] for o in load(w) if q in o]))
from explain import NAMES
nm=lambda i:NAMES[w]['id'].get(i,'')
def crowd(im,k):
    b=ball(k);a=np.linspace(0,2*np.pi,80);poly(im,b+15*np.c_[np.cos(a),np.sin(a)],k,WH,2,.08,True)
    for q in fr(k)['pl']:
        if q['team']==T_ and np.linalg.norm(np.array(q['p'])-b)<15:ring(im,k,np.array(q['p']),BL)
def ways(im,k):
    k0=k;k=301
    for i in R0['ways_out'][1]['ids']:o=fr(k)['opt'][str(i)];arrow(im,k,ball(k),o['target'],GR);tag(im,k,pl(k,int(i)),nm(int(i)).replace('the ',''),GR)
def caught(im,k):
    b=ball(k);D=np.linalg.norm(b-goal);t0=np.arctan2(*(b-goal)[::-1]);a=np.linspace(t0-1.0,t0+.75,80);poly(im,goal+D*np.c_[np.cos(a),np.sin(a)],k,YL,3)
    for q in fr(k)['pl']:
        if q['team']==X_ and not q['gk']:ring(im,k,np.array(q['p']),RD)
def free(im,k):
    b=ball(k);d,p=min((float(np.linalg.norm(np.array(q['p'])-b)),q['p']) for q in fr(k)['pl'] if q['team']==X_ and not q['gk']);ring(im,k,np.array(p),RD);ring(im,k,pl(k,fr(k)['holder']),BL);poly(im,np.array([b,p]),k,WH,2);tag(im,k,(b+np.array(p))/2,f'{d:.0f} m',WH)
def before(im,k):lane(im,k,max(1,round(med('past','r0'))));ring(im,k,pl(k,57),RD);tag(im,k,pl(k,57),'#4',RD)
def after(im,k):lane(im,k,round(med('past','r1')));ring(im,k,pl(k,57),RD);tag(im,k,pl(k,57),'#4',RD)
def dropped(im,k):
    i=R0['dropped'][1]['id'];p=np.array([pl(a,i) for a in range(578,k+1,4)]);poly(im,p,k,BL,4);arrow(im,k,p[-3],p[-1],BL);ring(im,k,p[-1],BL);tag(im,k,p[-1],f"{med('dropped','m'):.0f} m back",BL)
def options(im,k):
    lane(im,k,3)
    for i,o in fr(k)['opt'].items():
        if o['lab']=='on':arrow(im,k,ball(k),o['target'],GR);tag(im,k,pl(k,int(i)),nm(int(i)),GR)
def better(im,k):o=fr(k)['opt']['5'];arrow(im,k,ball(k),o['target'],GR);tag(im,k,pl(k,5),'#14',GR)
def none(im,k):pass
def touches(im,k):
    for a in S['touch']:
        if a['k']<200 or a['k']>k:continue
        ring(im,k,np.array(a['p']),YL if a['team']=='W' else RD,.7)
    done=[a for a in S['touch'] if a['k']>=200 and a['k']<=k and a['kind']!='block'];
PLAN={'c1':(205,400,[(301,'crowd',crowd,6),(302,'ways_out',ways,5.5),(326,'caught',caught,6),(350,'free',free,5.5)]),
 'g1':(480,672,[(548,'past',before,5),(568,'past2',after,5),(620,'dropped',dropped,6),(634,'no_better',options,6)]),
 'g2':(100,440,[(140,'better',better,6.5),(145,'delivery',none,5),(375,'numbers',none,6),(425,'repeat',none,6.5)])}[w]
if w=='g1':
    a,b=Q['past']['body'].split(' to about ');Q['past2']=dict(Q['past'],head='After it: about '+b.rstrip('.')+' of open ground',body='#4 was beside the scorer, not in front.');Q['past']=dict(Q['past'],head='Before the touch: about '+a.split('about ')[1]+' of open ground',body='#4 was in the way. The yellow lane is how far the ball could be run\nbefore a white player met it.')
clk=lambda k:(lambda t:f'{int(t//60)}:{int(t%60):02d}')(fr(k)['t']) if w!='c1' else (lambda t:f'0:{int(t):02d}')((k-(k+1)//6)/25)
def wide(im):return im
wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r','30','-i','-','-c:v','libx264','-crf','19','-preset','veryfast','-threads','1','-pix_fmt','yuv420p',BB+f'clip2/brain/f6_{w}.mp4'],stdin=subprocess.PIPE)
def put(im,n=1):
    for _ in range(int(n)):wr.stdin.write(im.astype(np.uint8).tobytes())
P0,P1,ST=PLAN;st=[]
b=lead[1].split('. ');put(card(lead[0],[b[0]+('.' if len(b)>1 else '')]+b[1:],'Found by the system from the tracking. Real footage only.'),120)
cnt=0
for k in range(P0,P1):
    im=cv2.imread(fp%k)
    for a,q,fn,sec in ST:
        if a==k:
            f=im.copy();fn(f,k);o=Q[q];f=(np.roll(panel(np.roll(f,500,0),clk(k),o['head'],o['body'],o['ev'],x=500),-500,0) if q=='ways_out' else panel(f,clk(k),o['head'],o['body'],o['ev']));put(f,sec*30);st.append(cv2.resize(f,(960,540)))
    if w=='g2' and k>=240:
        T=[a for a in S['touch'] if a['k']>=200 and a['k']<=k];W_=sum(a['team']=='W' for a in T);Y_=len(T)-W_
        im=panel(im,clk(k),f'Touches in the box: white {W_}, yellow {Y_}',f"{'White' if T[-1]['team']=='W' else 'Yellow'} {T[-1]['who']}, {T[-1]['kind']}" if T else '','Seen clearly' if not T or T[-1]['kind']!='finish' else 'Likely: the last touch is hidden')
    put(im)
wr.stdin.close();wr.wait();cv2.imwrite(BB+f'rev/f5/f6_{w}.jpg',np.vstack([np.hstack(st[i:i+2]) for i in(0,2)]))
