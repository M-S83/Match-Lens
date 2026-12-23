"""film with live pass options and tactical pauses. captions are checked against passlive.json and the tracks. usage: out.mp4 | --stills"""
import film,film_tactical as ft,sys
from film_tactical import *
from geom import C
L={int(k):v for k,v in json.load(open('../clip2/g2/v3_c1.json')).items()}
_T={k:{j:np.mean([L[q]['opt'][j]['target'] for q in range(k-6,k+7) if q in L and L[q]['holder']==e['holder'] and j in L[q]['opt'] and L[q]['opt'][j]['lab'] in('on','tight')] or [o['target']],0).tolist() for j,o in e['opt'].items()} for k,e in L.items()}
for k in L:
    for j in L[k]['opt']:L[k]['opt'][j]['target']=_T[k][j]
GR=(150,150,150); AM=(60,190,255); LC={'on':G,'tight':AM,'covered':GR,'offside':GR}
def lab(k): return {int(j):o['lab'] for j,o in L[k]['opt'].items()}
def path(im,k,a,t,kind,col,w,dash=0):
    a=np.array(a);t=np.array(t);d=np.linalg.norm(t-a);u=np.linspace(0,1,41); h=4*min(6,.16*d)*u*(1-u) if kind=='loft' else 0*u
    q=px(np.c_[a+(t-a)*u[:,None],h],k)
    if np.abs(q).max()>6000: return
    for j in range(40):
        if dash and j%4>1: continue
        cv2.line(im,tuple(int(v) for v in q[j]),tuple(int(v) for v in q[j+1]),col,w,cv2.LINE_AA)
    v=q[40]-q[37]; n=np.linalg.norm(v)
    if n>1 and not dash:
        v/=n; r=np.array([-v[1],v[0]]); s=6+2*w; cv2.fillPoly(im,[np.array([q[40]+v*4,q[40]-v*s+r*s*.6,q[40]-v*s-r*s*.6]).astype(int)],col,cv2.LINE_AA)
def d_opts(im,k,_=None,live=False):
    if k not in L: return
    b=ballpos(k); order={'covered':0,'offside':0,'tight':1,'on':2}
    for j,o in sorted(L[k]['opt'].items(),key=lambda x:order[x[1]['lab']]):
        l=o['lab']
        if live and l in('covered','offside'): continue
        path(im,k,b,o['target'] if l in('on','tight') else P(k,int(j)),o['kind'] if l in('on','tight') else 'g',LC[l],{'on':4,'tight':3}.get(l,1)-(1 if live else 0),l in('covered','offside'))
KEY='Green: on. Amber: tight. Grey: covered.'
M='Estimated from positions and speeds'
TAC=[(80,d_opts,0,'0:03','Four passes were on','Two were to the left, to #31 and the wide player.\nTwo were inside, into gaps a few metres from the receivers.\n'+KEY,M,7,500),
(176,d_opts,0,'0:06','#31 had more than the wide pass','The goalkeeper and the wide player were both on.\nA City player had closed from 10 m to 3 m.\n'+KEY,M,6),
ft.TAC[2],
(300,d_opts,0,'0:10','Two passes were still on','#6 and the goalkeeper were on. The midfielder inside\nwas tight. An opponent was about 1 m from the ball.\n'+KEY,M,7),
(327,d_opts,0,'0:11','City had passes on straight away','The receiver was about 5 m further from goal\nthan the ball, so could not be offside.\n'+KEY,M,6),
ft.TAC[5],
(380,d_opts,0,'0:12','The shot was not the only option','Three passes further back were on. Those nearer the ball\nwere tight, including the one in the box.\n'+KEY,M,6),
ft.TAC[6]]
def check2():
    on=lambda k:{j for j,l in lab(k).items() if l=='on'}
    print({k:lab(k) for k in(87,176,300,327,380)}); print('on share, last second before loss',{j:np.mean([lab(k).get(j)=='on' for k in L if 272<=k<=301]) for j in(0,1,9)})
    print('380 ball',ballpos(380),'13',P(380,13),'17',P(380,17))
    assert on(80)=={0,4,6,11} and lab(87)[6]=='tight'; assert on(176)=={1,11}; assert on(300)=={0,1} and lab(300)[9]=='tight'
    assert 30 in on(327); assert on(380)=={7,8,35} and {13,17}<={j for j,l in lab(380).items() if l=='tight'}; assert abs(P(327,30)[1]-ballpos(327)[1]-5)<.6
def base(S,k): return S.draw(k,cv2.imread(B+f'frames/{k:05d}.jpg'))
def tac(S,t):
    k=t[0]; im=base(S,k); r=im[20:320,1010:1260].copy(); t[1](im,k,t[2]); im[20:320,1010:1260]=r
    film.AC=CY; im=panel(im,*t[3:7],x=t[8] if len(t)>8 else 40); film.AC=(255,190,70); return im
def run(S,k): im=base(S,k); r=im[20:320,1010:1260].copy(); d_opts(im,k,live=True); im[20:320,1010:1260]=r; return im
CAP2=[c if c[0]!=302 else (302,'0:10','Chelsea lost the ball','With an opponent under 1 m away, a Chelsea foot played it.\nIt flew about 10 m at roughly 40 km/h, straight to City.','Seen clearly and measured',1.6) for c in CAP]
if __name__=='__main__':
    ft.check(); check2(); S=Scene('T0.json','ball_0.json')
    if sys.argv[1]=='--stills':
        im=[cv2.resize(tac(S,t),(960,540)) for t in TAC]+[cv2.resize(run(S,k),(960,540)) for k in(140,215)]
        cv2.imwrite('tac2.jpg',np.vstack([np.hstack(im[i:i+2]) for i in range(0,10,2)])); sys.exit()
    w=writer(sys.argv[1],25); W=lambda im,n=1:[w.stdin.write(im.tobytes()) for _ in range(n)]; pend=list(TAC)
    W(card('One turnover, two shots, no goal',['Man City v Chelsea, match clock 38:41 to 38:55','Arrows show passes that were on (green) or tight (amber).','An arrow points to where the pass would meet the runner.']),110)
    for k in range(0,434):
        if isdup(k): continue
        if pend and pend[0][0]<=k: t=pend.pop(0); W(tac(S,t),int(t[7]*25))
        c=[c for c in CAP2 if c[0]<=k][-1]; W(panel(run(S,k),*c[1:5],x=600 if c[0]==411 else 40),41 if k in(302,390) else 1)
    assert not pend
    J=sorted(glob.glob('r3d/film/*.jpg')); n1=json.load(open('r3d/film_split.json'))
    for i,f in enumerate(J):
        a=('From behind the goal','The goalkeeper closed the space before the block.') if i<n1 else ('From behind the shooter','The rebound came out to a second City player, who shot wide.')
        W(panel(cv2.imread(f),'3D view, one third speed',*a,'Positions measured; body depth estimated'))
    W(card('The tactical story',['Chelsea\'s build-up went to the left, and City shifted across with it.','The passes further forward closed. Shorter ones stayed on.','The ball went to a City player instead.','One Chelsea outfield player was clearly goal side when City broke.','The goalkeeper came out and blocked. The rebound went wide.'],'This is what was seen in one passage. It does not show what either team intended.'),200)
    W(card('What is solid and what is not',['Solid: order of events, player positions, ball speeds in clear view','Estimated: which passes were on, goal covered, body shape in 3D','Not known: what the player on the ball could see, or which way','he was set to play. Players out of view are not counted'.replace('he was set','the body was set')],'A pass is on if it beats every opponent to the ball in a timing test, allowing for error.'),175)
    w.stdin.close();w.wait()
