"""film with tactical pauses. every number in a caption is checked against the tracks before rendering. usage: film_tactical.py out.mp4 | film_tactical.py --stills"""
import film
from film import *
from tactics import PL,ballpos,press
from geom import px
OPEN=2.5; G,R_,Y=(120,225,110),(70,70,235),(90,215,255); CY=(110,215,255)
out=lambda k,t:[q for q in PL[k] if q['team']==t and not q['gk']]
P=lambda k,i:next(q['p'] for q in PL[k] if q['id']==i)
def gap(b,q,E):
    d=q-b;L=np.linalg.norm(d);u=d/L;return min(np.linalg.norm((e-b)-np.clip((e-b)@u,0,L)*u) for e in E)
def lanes(k,i):
    me=next(q for q in PL[k] if q['id']==i);E=[q['p'] for q in PL[k] if q['team']!=me['team']]
    return {q['id']:gap(me['p'],q['p'],E) for q in PL[k] if q['team']==me['team'] and q['id']!=i}
def gl(im,a,b,k,col,w=3,dash=False):
    pts=px([[*(a+(b-a)*t),0] for t in np.linspace(0,1,41)],k)
    for j in range(40):
        if dash and j%4>1: continue
        p,q=pts[j],pts[j+1]
        if np.abs(np.r_[p,q]).max()<4000: cv2.line(im,tuple(int(v) for v in p),tuple(int(v) for v in q),col,w,cv2.LINE_AA)
def d_lanes(im,k,i):
    b=P(k,i)
    for j,g in sorted(lanes(k,i).items(),key=lambda x:x[1]): gl(im,b,P(k,j),k,G if g>=OPEN else R_,4 if g>=OPEN else 2,g<OPEN)
def d_third(im,k,_):
    q=px([[x,y,0] for x,y in [(-34,y) for y in range(1,53,3)]+[(-11.33,y) for y in range(52,0,-3)]],k); o=im.copy(); cv2.fillPoly(o,[q.astype(int)],Y); im[:]=(.72*im+.28*o).astype(np.uint8)
def d_goalside(im,k,i):
    y=ballpos(k)[1]; gl(im,np.array([-34,y]),np.array([34,y]),k,Y,3); mark(im,k,i,Y)
def mark(im,k,i,c):
    p=P(k,i);a=np.linspace(0,2*np.pi,40);cv2.polylines(im,[px(np.c_[p[0]+1.1*np.cos(a),p[1]+1.1*np.sin(a),0*a],k).astype(int)],True,c,4,cv2.LINE_AA)
def d_near(im,k,i): j=press(k,i)[0][1]; gl(im,P(k,i),P(k,j),k,Y,3); mark(im,k,j,Y)
KEY='Green: clear. Red: opponent within 2.5 m of the line.'
# frame, draw, id, clock, headline, body, evidence, seconds
TAC=[(87,d_lanes,1,'0:03','The short pass inside was covered','A City player was within about 1 m of that line.\n#31, out to the left, had nobody within 12 m.\n'+KEY,'Measured positions',5.5,500),
(176,d_lanes,4,'0:06','Two clear passes were left','One went wide, the other back to the goalkeeper.\nA City player had closed from 10 m to 3 m.\n'+KEY,'Measured positions',5.5),
(225,d_third,0,'0:07','City shifted across with the ball','Seven of the nine City outfield players in view were in this\nthird of the pitch. It was four of ten when the keeper passed.','Counted from tracking',5),
(300,d_lanes,6,'0:10','Every pass in view was covered','A City player was within about 1 m of every line\nto a team-mate, and of the player on the ball.\n'+KEY,'Measured positions',5.5),
(328,d_lanes,13,'0:11','City had a clear pass straight away','The receiver was about 5 m further from goal\nthan the ball, so could not be offside.\n'+KEY,'Measured positions',5.5),
(350,d_goalside,0,'0:12','One defender was clearly goal side','The yellow line is level with the ball. The other Chelsea\noutfield players in view were level with it or further upfield.','Measured positions',5),
(411,d_near,13,'0:14','Players back, but not near the shooter','Chelsea had three outfield players in the box to City\'s two.\nThe nearest was about 3 m from the player shooting.','Measured positions',5)]
def check():
    third=lambda k:(sum(q['p'][0]<-11.33 for q in out(k,'MCI')),len(out(k,'MCI')))
    box=lambda k,t:sum(abs(q['p'][0])<20.16 and q['p'][1]<16.5 for q in out(k,t))
    A,B_,D,E=lanes(87,1),lanes(176,4),lanes(300,6),lanes(328,13); y=ballpos(350)[1]
    T=dict(inside=A[0]<1.2,free31=press(87,4)[0][0]>12,two={j for j,g in B_.items() if g>=OPEN}=={1,11},closed=abs(press(124,4)[0][0]-10)<1 and abs(press(176,4)[0][0]-3)<.5,
     third=third(225)==(7,9) and third(87)==(4,10),covered=max(D.values())<1.2 and press(300,6)[0][0]<1.2,clear=E[30]>=3,deeper=abs(P(328,30)[1]-ballpos(328)[1]-4.7)<.6,
     goalside=[q['id'] for q in out(350,'CHE') if y-q['p'][1]>1]==[0],box=(box(411,'CHE'),box(411,'MCI'))==(3,2),near=abs(press(411,13)[0][0]-3)<.4)
    print(T,'| chelsea outfield in view at 350:',len(out(350,'CHE'))); assert all(T.values()),[k for k,v in T.items() if not v]
def still(S,t):
    k=t[0]; im=S.draw(k,cv2.imread(B+f'frames/{k:05d}.jpg')); r=im[20:320,1010:1260].copy(); t[1](im,k,t[2]); im[20:320,1010:1260]=r
    return panel(im,*t[3:7],x=t[8] if len(t)>8 else 40)
if __name__=='__main__':
    check(); S=Scene('T0.json','ball_0.json'); keep=film.AC
    def tac(t): film.AC=CY; im=still(S,t); film.AC=keep; return im
    if sys.argv[1]=='--stills':
        for t in TAC: cv2.imwrite(f'tac_{t[0]}.jpg',tac(t))
        im=[cv2.resize(cv2.imread(f'tac_{t[0]}.jpg'),(960,540)) for t in TAC]; im.append(im[0]*0)
        cv2.imwrite('tac_sheet.jpg',np.vstack([np.hstack(im[i:i+2]) for i in range(0,8,2)])); sys.exit()
    w=writer(sys.argv[1],25); W=lambda im,n=1:[w.stdin.write(im.tobytes()) for _ in range(n)]; pend=list(TAC)
    W(card('One turnover, two shots, no goal',['Man City v Chelsea, match clock 38:41 to 38:55','Real footage with measured graphics and tactical pauses,','then a 3D view of the key moment']),90)
    for k in range(0,434):
        if isdup(k): continue
        if pend and pend[0][0]<=k: t=pend.pop(0); W(tac(t),int(t[7]*25))
        c=[c for c in CAP if c[0]<=k][-1]; W(panel(S.draw(k,cv2.imread(B+f'frames/{k:05d}.jpg')),*c[1:5],x=600 if c[0]==411 else 40),1+(int(c[5]*25) if c[5] and c[0] in(302,390) and k-c[0] in(0,1) and not(k-c[0]==1 and not isdup(c[0])) else 0))
    assert not pend
    J=sorted(glob.glob('r3d/film/*.jpg')); n1=json.load(open('r3d/film_split.json'))
    for i,f in enumerate(J):
        a=('3D view, one third speed','From behind the goal','The goalkeeper closed the space before the block.') if i<n1 else ('3D view, one third speed','From behind the shooter','The rebound came out to a second City player, who shot wide.')
        W(panel(cv2.imread(f),*a,'Positions measured; body depth estimated'))
    W(card('The tactical story',['Chelsea\'s build-up went left, around the covered middle.','City shifted across with it, and the passing lines closed.','The ball was played back inside, straight to a City player.','One Chelsea outfield player was clearly goal side when City broke.','The goalkeeper came out and blocked. The rebound went wide.'],'This is what was seen in one passage. It does not show what either team intended.'),200)
    W(card('What is solid and what is not',['Solid: order of events, player positions, ball speeds in clear view','Estimated: body shape in 3D, how much of the goal was covered','Unclear: last touch at 0:08. The block was probably made with the leg','Left out: speed of the first shot, and players out of view'],'Speeds use the true 25 frames per second. Positions are within about half a metre.'),150)
    w.stdin.close();w.wait()
