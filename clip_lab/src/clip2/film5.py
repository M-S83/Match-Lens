"""goal 1 told from the system's own findings: turning point first, then why. captions come from findings.py"""
import sys,findings as fd
from think import state,GOAL
O,R,cs=fd.find();T={o['kind']:o for o in O};turn,drop,hold,ch=T['turn'],T['drop'],T['hold'],T['choice']
s=open('film2.py').read()
def cut(a,b,new=''):
    global s
    i=s.index(a);j=s.index(b,i);s=s[:i]+new+s[j:]
s=s.replace("    a=np.arccos(5.5/9.15)","    hook(P,poly)\n    a=np.arccos(5.5/9.15)",1)
cut("put(card('Goal at 5:32'","# ---------- the shot: freeze","MAIN()\n")
cut("put(im3,45)","wr.stdin.close()","END()\n")
i=s.index("N=0\nfor i in range(100):put(panel(frame3(641");j=s.index("END()");s=s[:i]+"VIEW3()\n"+s[j:]
s=s.replace("V=fit(.012,B,S).x","V=fit(.012,B,S).x\nhook=lambda P,poly:None",1)
YL=(70,190,255);RED=(90,90,255);HB=(255,200,110)
def strip(k):                                     # open ground: a 3 m wide lane from the ball to where a player in front meets it
    b=np.array(fd.N[str(k)]['ball']);u=GOAL-b;D=np.linalg.norm(u);u=u/D;n=np.array([-u[1],u[0]]);L=max(1.,R[k]['D']-cs[k]);return b+.6*u,u,n,L
def lane(im,k,col=YL):
    b,u,n,L=strip(k);A=[];g=np.linspace(0,L,12)
    for q in(b+g[:,None]*u+1.5*n,(b+g[:,None]*u-1.5*n)[::-1]):A.append(px(np.c_[q,0*q[:,0]],k))
    A=np.vstack(A).astype(int);o=im.copy();cv2.fillPoly(o,[A],col,cv2.LINE_AA);im[:]=cv2.addWeighted(o,.38,im,.62,0);cv2.polylines(im,[A],True,col,2,cv2.LINE_AA)
    t=px([[*(b+L*u-3.2*n*(1 if L>3 else 1)),0]],k)[0].astype(int);return im
def ring(im,k,i,col,name=None):
    F,_,_=state(k);q=next(x for x in F if x['id']==i);c=px([[*q['p'],0]],k)[0];r=px([[q['p'][0]+.8,q['p'][1],0],[q['p'][0],q['p'][1]+.8,0]],k);w=max(12,int(np.abs(r-c).max()));cv2.ellipse(im,tuple(c.astype(int).tolist()),(w,max(5,int(w*.35))),0,0,360,col,3,cv2.LINE_AA)
    if name:
        h=px([[*q['p'],2.15]],k)[0].astype(int);im=text(im,h,name,col)
    return im
def text(im,at,t,col):
    P=Image.fromarray(im[...,::-1].copy());d=ImageDraw.Draw(P);f=F('SemiBold',20);w=d.textlength(t,font=f);x=float(np.clip(at[0]-w/2,8,1270-w));y=float(max(at[1]-24,4));d.rounded_rectangle([x-7,y-3,x+w+7,y+25],5,fill=(16,28,22));d.text((x,y),t,font=f,fill=tuple(int(v) for v in col[::-1]));return np.array(P)[...,::-1].copy()
def track(im,k,i,k0,col):
    p=[]
    for a in range(k0,k+1,4):   # path already run
        q=next((x for x in state(a)[0] if x['id']==i),None)
        if q is not None:p.append(q['p'])
    p=np.array(p);u=px(np.c_[p,0*p[:,0]],k).astype(int);cv2.polylines(im,[u.reshape(-1,1,2)],False,col,4,cv2.LINE_AA);im[:]=text(im,(u[0][0],u[0][1]+34),'Started here',col);cv2.circle(im,tuple(int(x) for x in u[0]),6,col,-1,cv2.LINE_AA);v=(u[-1]-u[0]).astype(float);n=np.linalg.norm(v)
    if n>5:v/=n;r=np.array([-v[1],v[0]]);e=u[-1];cv2.fillPoly(im,[np.array([e+v*12,e-v*6+r*9,e-v*6-r*9]).astype(int)],col,cv2.LINE_AA)
    return im
M_='Measured, about half a metre either way';E_='Estimated from measured positions and running speeds'
assert ch['late']<2 and .5<=turn['r0']<1.6 and 6<turn['r1']<11 and abs((drop['k1']-drop['k0'])/30-1.4)<.15 and {i for _,i in hold['d']}=={96,101}
def MAIN():
    k0,k1=turn['k0'],turn['k1'];r0,r1=max(1,round(turn['r0'])),round(turn['r1'])
    put(card('The goal turned on one touch',['Yellow scored at 5:32. The system compared every moment from the ball','being won to the shot, and picked the one that changed most.'],'Times are the clock on the video.'),110)
    kd=drop['k1'];cur=('5:26','The scorer got to the loose ball first','The goal was about 43 m away.','Seen clearly and measured')
    for k in range(480,641):
        im=marks(base(k),k)
        if k==k0:
            f=lane(marks(base(k),k),k);f=ring(f,k,57,RED,turn['beat']);put(panel(f,'5:28',f'Before the touch: about {r0} m of open ground',f"White {turn['beat']} was in the way. The yellow lane shows how far\nthe ball could be run before a white player in front met it.",E_),170);cur=('5:28',f"The scorer went past {turn['beat']}",'','Seen clearly')
        if k==k1:
            f=lane(marks(base(k),k),k);f=ring(f,k,57,RED,turn['beat']);put(panel(f,'5:28',f'After it: about {r1} m, somewhere from 6 to 11',f"{turn['beat']} was now beside the scorer, not in front.\nNo other moment changed the open ground as much.",E_),170);cur=('5:29','The scorer ran into the space','','Seen clearly')
        if k==kd:
            f=track(marks(base(k),k),k,drop['id'],drop['k0'],HB);f=ring(f,k,drop['id'],HB,'Dropped about %d m'%round(drop['drop']));put(panel(f,'5:30','The player in front dropped back',f"From about 9 m away to about 7 m, dropping towards goal for\nabout 1.4 seconds. The player then held, about {drop['nearest']:.1f} m away at the shot.",M_),180);cur=('5:30','The player in front stopped dropping','White #4 was chasing from behind.','Seen clearly')
        if k==636:
            f=marks(base(k),k)
            for d,i in hold['d']:f=ring(f,k,i,HB)
            f=ring(f,k,hold['id'],YL,'#9');put(panel(f,'5:31','#9 had two white players close by',"White #2 and #5 were within about 4 m of #9.\n"+'No clearly open pass in shot got much closer to goal than carrying it.',M_),190);cur=('5:31','The shot','','Seen clearly')
        if k in(k0+1,):pass
        im=marks(base(k),k);n=2 if k0<=k<=k1+4 else 1
        put(panel(im,cur[0],cur[1],cur[2],cur[3]),n)
def VIEW3():
    global ids,yt,white4,Q3,T0,hook
    import geo2
    ks=np.arange(turn['k0'],turn['k1']+.01,2);bl=np.array([fd.N[str(int(k))]['ball'] for k in ks]);T0=turn['k0'];g=np.arange(T0,turn['k1']+.01,.1);Q3=np.c_[np.interp(g,ks,bl[:,0]),np.interp(g,ks,bl[:,1]),0*g+.11]
    ids=[i for i in at(560,None,8) if by[i]['team'] in'YWK' and i not in(45,57,99) and at(560,None,8)[i][0]<-9 and at(560,None,8)[i][1]<W-3]
    p4={int(k):next(q for q in state(int(k))[0] if q['id']==57)['p'] for k in ks};A=np.array([p4[int(k)] for k in ks]);white4=lambda k:np.array([np.interp(k,ks,np.convolve(np.pad(A[:,i],2,'edge'),np.ones(5)/5,'valid')) for i in(0,1)])
    cap=lambda k:[lambda L:L][0](float(np.interp(k,ks,[max(1.,R[int(a)]['D']-cs[int(a)]) for a in ks])))
    def mk(k):
        def h(P,poly):
            b=np.array([np.interp(k,ks,bl[:,i]) for i in(0,1)]);u=GOAL-b;u=u/np.linalg.norm(u);n=np.array([-u[1],u[0]]);L=cap(k);q=[b+.3*u+1.5*n,b+L*u+1.5*n,b+L*u-1.5*n,b+.3*u-1.5*n];poly([[*x,.01] for x in q],(60,170,215))
        return h
    cam=(3.5,26.5,7.5);txt=lambda k:('5:28',f"{turn['beat']} in front, then beside",'Yellow lane: open ground ahead of the ball.\nOnly players in shot are drawn, as simple shapes.','Reconstruction from measured positions')
    def fr(k):
        global hook
        hook=mk(k);im=frame3(float(k),cam);return panel(im,*txt(k))
    put(fr(ks[0]),60)
    for k in np.arange(ks[0],ks[-1]+.01,.16):im=fr(k);put(im)
    put(im,75)
def END():
    put(card('What the system found',[f"1. Turning point: the touch past {turn['beat']} at 5:28. Open ground went from",f"    about {max(1,round(turn['r0']))} m to about {round(turn['r1'])} m.",f"2. The white player in front dropped about {round(drop['drop'])} m then held, about {drop['nearest']:.1f} m off at the shot.","3. #9 had two white players close by when the shot was hit.","4. Just before the shot, no clearly open pass got much closer to goal."],'Not known: why the players in front dropped, or what anyone was told to do. Players out of shot are not counted.'),260)
exec(compile(s,'film5','exec'))
