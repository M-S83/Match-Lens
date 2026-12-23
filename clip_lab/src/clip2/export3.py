"""put a passage in one common form: metres, both goals, players with velocity, ball, who has it, pass options, touches. the engine only sees this"""
import sys,json,numpy as np
w=sys.argv[1];BASE_=(__import__('os').environ.get('CLIP_LAB_DIR','.')+'/clip2/');NV={int(k):v for k,v in json.load(open(BASE_+f'g2/v3_{w}.json')).items()}
P=lambda F:[dict(id=int(q['id']),team=q['team'],gk=bool(q['gk']),p=[round(float(x),2) for x in q['p']],v=[round(float(x),2) for x in q['v']]) for q in F]
if w=='c1':
    import os;os.chdir(BASE_+'../work');sys.path.insert(0,'.');from tactics import PL,ballpos;import geom
    G={'MCI':[0,0],'CHE':[0,105]};fr=lambda k:PL[k];t=lambda k:float(geom.tsec(k)) if hasattr(geom,'tsec') else k/30;K=[k for k in sorted(PL) if 50<=k<=392 and not geom.isdup(k)];bl=lambda k:[float(x) for x in ballpos(k)];T=[]
elif w=='g1':
    from think import state,frame,LH,W;G={'Y':[-LH,W/2],'W':[LH,W/2]};K=list(range(506,640,2));fr=lambda k:state(k)[0];t=lambda k:310+k/30;bl=lambda k:NV[k]['ball'];T=[]
else:
    from passes_g2 import *;G={'W':[-LH,W/2],'Y':[LH,W/2]};K=list(range(134,418,2));fr=frame;t=lambda k:5549.37+k/30;bl=lambda k:NV[k]['ball'] if k in NV else None
    # touches read by eye; ball place is the player who touched it, to about 1.5 m
    T=[(145,'W','#9',[-24.7,45.6],'high ball'),(240,'W','#18',[-40.,31.],'header'),(304,'W','#6',[-48.5,25.5],'header'),(347,'W','#11',[-48.1,29.3],'overhead kick'),(349,'Y','#17',[-47.6,28.6],'block'),(375,'W','#12',[-41.,20.5],'header'),(414,'W','#6',[-49.8,28.7],'finish')]
def held(k):
    # a ball in the air looks further away than it is: when it lands over 2.5 m from the player on it, use the player's place
    b=bl(k)
    if b is None or k not in NV or w!='c1':return b
    q=next((q for q in fr(k) if q['id']==NV[k]['holder']),None)
    if q is not None and np.hypot(*(np.array(b)-q['p']))>2.5:MOVED.append(k);return [float(x) for x in q['p']]
    return b
MOVED=[]
S=dict(name=w,goal=G,frames={k:dict(t=t(k),pl=P(fr(k)),ball=held(k),holder=NV[k]['holder'] if k in NV else None,opt=NV[k]['opt'] if k in NV else {}) for k in K},touch=[dict(k=a,team=b,who=c,p=d,kind=e) for a,b,c,d,e in T])
json.dump(S,open(BASE_+f'brain/{w}.json','w'));F=S['frames'];h=[];
for k in K:
    x=F[k]['holder']
    if x is not None and (not h or h[-1][0]!=x):h.append([x,next((q['team'] for q in F[k]['pl'] if q['id']==x),None),k,k,round(F[k]['t'],1)])
    elif x is not None:h[-1][3]=k
print('ball placed by player',MOVED);print(w,len(K),'holders',h);print({k:F[k]['ball'] for k in K[::40]})
