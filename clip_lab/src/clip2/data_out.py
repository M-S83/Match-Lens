"""tracking and event tables for one passage: c1|g1|g2. one pitch frame for all: x 0..length, y 0..width, metres, ball height z where known"""
import sys,os,json,csv,io,contextlib,numpy as np
w=sys.argv[1];BB=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/');sys.path.insert(0,BB+'clip2/src')
from brain import Passage
SHIRT=dict(c1={0:6,4:31,1:1},g1={57:4,54:12,0:8,101:2,96:5,95:9,3:11,99:4},g2={20:9,5:14})[w]
S=Passage(w);JF=S.F;ROW=[];BALL=[]
if w=='c1':
    here=os.getcwd();os.chdir(BB+'work');sys.path.insert(0,'.');from tactics import PL,ballpos,B0;import geom
    L_,W_=105.,68.;conv=lambda p:(p[1],34-p[0]);TN=dict(CHE='Chelsea',MCI='Man City');tm=lambda k:(k-(k+1)//6)/25.;KS=[k for k in sorted(PL) if k<434 and not geom.isdup(k)];G3={int(k):v for k,v in json.load(open('ballground.json')).items()};bk=sorted(p['k'] for p in B0)
    P=lambda k:[(q['id'],q['team'],q['gk'],q['p'],q['v'],'seen' if q['b'] is not None else 'filled') for q in PL[k]]
    def bal(k):
        if k in G3:return [*G3[k]],'3d fit'
        if min(abs(k-a) for a in bk)<=2:return [*ballpos(k),None],'as if on the ground'
    ATT=dict(MCI=0,CHE=1)
else:
    m=__import__('passes2' if w=='g1' else 'passes_g2');LH,W=m.LH,m.W;L_,W_=2*LH,W;conv=lambda p:(p[0]+LH,p[1]);TN=dict(Y='Yellow',W='White')
    raw={t['id']:t for t in m.O};KS=list(range(330,676)) if w=='g1' else list(range(0,420));t0=310. if w=='g1' else 5549.37;tm=lambda k:t0+k/30
    ATT=dict(Y=0,W=1) if w=='g1' else dict(W=0,Y=1)
    if w=='g1':
        from think import state
        def fr(k):
            if not 506<=k<=638:return m.frame(k)
            if k%2==0:return state(k)[0]
            a,b=[{q['id']:q for q in state(x)[0]} for x in(k-1,k+1)];return [dict(q,p=(np.array(q['p'])+b[i]['p'])/2,v=(np.array(q['v'])+b[i]['v'])/2) for i,q in a.items() if i in b]
        N=json.load(open(BB+'clip2/g2/v3_g1.json'))
        with contextlib.redirect_stdout(io.StringIO()):
            s=open('shot2c.py').read();exec(s[:s.index("for cd in(.005")]);V=fit(.012,B,S_ if False else globals()['S'] if not isinstance(globals()['S'],Passage) else S).x
        SH=path(V,np.arange(0,26/30,1/300),.012)
        def bal(k):
            if 641<k<=666:return [*SH[min(len(SH)-1,int(round((k-T0)*10)))]],'3d fit'
            a=[int(x) for x in N if abs(int(x)-k)<=1]
            if a:return [*N[str(a[0])]['ball'],None],'as if on the ground'
        S=Passage(w)
    else:
        fr=m.frame
        from high9 import fly
        V9=json.load(open('g2/high9.json'));P9=fly(V9,np.arange(0,96)/30,.012,V9[6],V9[7:9])
        def bal(k):
            if 145<=k<=240:return [*P9[k-145]],'3d fit, out of shot 157-224' if 157<=k<=224 else '3d fit'
            if k in JF and JF[k]['ball'] is not None:return [*JF[k]['ball'],None],'as if on the ground'
    def P(k):
        o=[]
        for q in fr(k):
            t=raw.get(q['id']);src='placed from the head' if w=='g1' and q['id']==57 and k>=556 else 'seen' if t and k in set(t['k']) else 'filled';o.append((q['id'],q['team'],q['gk'],q['p'],q['v'],src))
        if w=='g2' and k in JF:
            for q in JF[k]['pl']:
                if q['id']==900:o.append((900,'Y',False,q['p'],q['v'],'placed from the head'))
        return o
rd=lambda v,n=2:None if v is None else round(float(v),n)
ck=lambda k:f'{int(tm(k)//60)}:{tm(k)%60:05.2f}'
def one4(k):
    # goal 1: white #4 is three separate tracks; make it one, and drop the part where the old track jumps to someone else
    R=P(k)
    if w!='g1' or k<639:return R
    keep=99 if k<=649 else 109 if k<=662 else None
    return [((57 if q[0]==keep else q[0]),*q[1:]) for q in R if not(q[0] in(57,99) and q[0]!=keep)]
FULL={}
for k in KS:
    for i,t,g,p,v,s in one4(k):
        x,y=conv(p);d=conv(np.array(p)+v);vx,vy=d[0]-x,d[1]-y;FULL.setdefault(k,[]).append((i,t,g,x,y))
        ROW.append([w,k,rd(tm(k),3),ck(k),'player',i,TN[t],SHIRT.get(i),int(bool(g)),rd(x),rd(y),None,rd(vx),rd(vy),rd(np.hypot(vx,vy)),'left' if ATT[t]==0 else 'right',s])
    b=bal(k)
    if w=='c1' and k in JF and JF[k]['holder'] is not None and JF[k]['ball'] is not None and b and b[1]!='3d fit' and np.hypot(*(JF[k]['ball']-np.array(b[0][:2])))>.5:b=([*JF[k]['ball'],None],'in the air: place of the player on it')
    if b:x,y=conv(b[0][:2]);ROW.append([w,k,rd(tm(k),3),ck(k),'ball',None,None,None,None,rd(x),rd(y),rd(b[0][2]) if b[0][2] is not None else None,None,None,None,None,b[1]])
# ---------- events: order, type and player checked by eye on the video; places and context worked out from the tracking
E=dict(c1=[(88,'pass','CHE',1,4,124,'completed','clear'),(124,'receive','CHE',4,None,None,'','clear'),(177,'pass','CHE',4,11,200,'completed','clear'),(200,'receive','CHE',11,None,None,'','clear'),(231,'challenge','MCI',7,None,None,'ball ran loose','last touch not seen'),(250,'recovery','CHE',6,None,None,'','clear'),(302,'loss','CHE',6,13,326,'went to an opponent','clear'),(326,'recovery','MCI',13,None,None,'','clear'),(333,'pass','MCI',13,30,350,'completed','clear'),(350,'carry','MCI',30,30,386,'','clear'),(390,'shot','MCI',30,None,None,'saved','block seen, contact hidden'),(411,'shot','MCI',13,None,None,'wide','clear')],
 g1=[(330,'long ball','Y',25,None,None,'headed clear','clear'),(415,'header','W',None,None,None,'','clear, player not tracked by number'),(446,'header','W',0,None,None,'towards own goal','clear'),(506,'recovery','Y',45,None,None,'','clear'),(506,'carry','Y',45,45,638,'','clear'),(556,'beats opponent','Y',45,57,None,'past white #4','clear'),(641,'shot','Y',45,None,666,'goal','clear; goalkeeper touch unclear')],
 g2=[(145,'high ball','W',20,None,240,'first touch won by a team-mate','clear'),(240,'header','W',None,None,None,'#18','clear'),(304,'header','W',None,None,None,'#6','clear'),(347,'shot','W',None,None,None,'#11, overhead, blocked','clear'),(349,'block','Y',None,None,None,'#17','clear'),(375,'header','W',None,None,None,'#12, back across goal','clear'),(414,'shot','W',None,None,None,'#6, goal','likely: last touch hidden')])[w]
TT={a['k']:a for a in S.T};EV=[];ID={}
near=lambda k:min(FULL,key=lambda a:abs(a-k))
def at(k,i):
    for a in sorted(FULL,key=lambda a:abs(a-k))[:5]:
        for q in FULL[a]:
            if q[0]==i:return q[3],q[4]
def ballxy(k):
    c=[r for r in ROW if r[4]=='ball' and abs(r[1]-k)<=2];return (min(c,key=lambda r:abs(r[1]-k))[9:11]) if c else None
G=lambda t:np.array([0. if ATT[t]==0 else L_,W_/2])
for n,(k,ty,t,i,j,k2,out,cf) in enumerate(E):
    pos=how=None
    if k in TT:pos=conv(TT[k]['p']);how='player place read by eye, about 1.5 m'
    if pos is None:pos=ballxy(k);how='ball'
    if (pos is None or (i is not None and at(k,i) and np.hypot(*(np.array(pos)-at(k,i)))>3)) and i is not None and at(k,i):pos=at(k,i);how='player'
    end=None
    if k2:
        end=conv(TT[k2]['p']) if k2 in TT else ballxy(k2) or (at(k2,j) if j else None)
    F_=FULL[near(k)];o=[q for q in F_ if q[1]!=t];c={}
    if pos is not None:
        b=np.array(pos);d=[float(np.hypot(q[3]-b[0],q[4]-b[1])) for q in o if not (q[0]==900)];D=float(np.linalg.norm(b-G(t)));c=dict(goal=D,near=min(d) if d else None,five=sum(x<5 for x in d),gs=sum((not q[2]) and np.hypot(q[3]-G(t)[0],q[4]-G(t)[1])<D for q in o),seen=len([q for q in o if not q[2]]))
    kk=min(JF,key=lambda a:abs(a-k));op=JF[kk]['opt'] if abs(kk-k)<=2 and JF[kk]['holder'] is not None and JF[kk]['holder']==i else None;og=None
    if op is not None and JF[kk]['ball'] is not None:c0,_=S.reach(kk,JF[kk]['ball'],t);og=float(np.linalg.norm(JF[kk]['ball']-S.goal[t]))-c0
    r=lambda v,n=1:None if v is None else round(float(v),n);sh=SHIRT.get(i) if i is not None else (TT[k]['who'].strip('#') if k in TT else None)
    EV.append([f'{w}-{n+1:02d}',w,k,rd(tm(k),2),ck(k),rd(tm(k2),2) if k2 else None,ty,TN[t],i,sh,j,*( (r(pos[0]),r(pos[1])) if pos is not None else (None,None)),*((r(end[0]),r(end[1])) if end is not None else (None,None)),out or None,r(c.get('goal')),r(c.get('near')),c.get('five'),c.get('gs'),c.get('seen'),r(og),None if op is None else sum(v['lab']=='on' for v in op.values()),how if pos is not None else 'not placed',cf])
OP=[[w,k,rd(tm(k),3),JF[k]['holder'],int(j),v['lab'],v['s'],v['kind'],v['into'],*[rd(z) for z in conv(v['target'])],rd(v['L'],1)] for k in JF for j,v in JF[k]['opt'].items()]
H=dict(tracking='passage,frame,time_s,video_clock,object,track_id,team,shirt,goalkeeper,x_m,y_m,z_m,vx_ms,vy_ms,speed_ms,attacking,source'.split(','),events='event_id,passage,frame,time_s,video_clock,end_time_s,type,team,track_id,shirt,other_track_id,x_m,y_m,end_x_m,end_y_m,outcome,to_goal_m,nearest_opponent_m,opponents_within_5m,opponents_goal_side,opponents_in_shot,open_ground_m,passes_on,place_from,certainty'.split(','),pass_options='passage,frame,time_s,passer_track_id,receiver_track_id,label,score,pass_type,into,target_x_m,target_y_m,length_m'.split(','))
os.chdir(BB+'clip2/src')
for n,R in(('tracking',ROW),('events',EV),('pass_options',OP)):
    with open(f'../data/{n}_{w}.csv','w',newline='') as f:c=csv.writer(f);c.writerow(H[n]);c.writerows(R)
print(w,'pitch %.1f x %.1f'%(L_,W_),'tracking rows',len(ROW),'events',len(EV),'options',len(OP))
