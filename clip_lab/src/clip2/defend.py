"""goal 1: who was near, who closed, who dropped, who was goal side, through the carry"""
from passes2 import *
N=json.load(open('g2/v3_g1.json'));GOAL=np.array([-LH,W/2])
F={k:{q['id']:q for q in frame(k)} for k in range(500,642,2)}
def ball(k):return np.array(N[str(k)]['ball']) if str(k) in N else F[k][45]['p']
if __name__=='__main__':
    print('goal',GOAL,'LH',round(LH,1),'W',round(W,1))
    for k in list(range(506,640,8))+[638]:
        b=ball(k);c=F[k][45];g=GOAL-b;D=np.linalg.norm(g);u=g/D;r=[]
        for i,q in F[k].items():
            if q['team']!='W':continue
            d=q['p']-b;s=d@u;l=abs(d@np.array([-u[1],u[0]]));L=np.linalg.norm(d);cl=-((q['v']-c['v'])@d)/max(L,.1);gs=np.linalg.norm(q['p']-GOAL)<D
            r.append((L,f"{i}{'K' if q['gk'] else ''}{'*' if gs else ''} {L:.1f}m side{l:.1f} v{np.linalg.norm(q['v']):.1f} toward-ball{-(q['v']@d)/max(L,.1):+.1f}"))
        r.sort();y=[f"{i} {np.linalg.norm(q['p']-b):.0f}m{'ahead' if (q['p']-b)@u>1 else ''}" for i,q in F[k].items() if q['team']=='Y' and i!=45]
        print(f"\n{k} t={310+k/30:.1f} ball {b.round(1)} to goal {D:.1f} carrier v {np.linalg.norm(c['v']):.1f}\n  W:",' | '.join(x for _,x in r[:7]),'\n  Y:',', '.join(y))
