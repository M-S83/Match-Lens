"""checks: (a) passes really completed must be 'on' at the moment played; (b) the ball that went to an opponent: was its target a team-mate that was 'on'?
(c) how sensitive are the labels to the assumed defender speed, reaction and reach"""
import passes as p,itertools,numpy as np
M=[(87,1,4),(176,4,11),(328,13,30)]; K=[(87,1),(176,4),(270,6),(291,6),(300,6),(328,13)]
base={(k,i):{j:o['prob'] for j,o in p.options(k,i,n=40).items()} for k,i in K}
rng={x:{} for x in base}
for r,v,a,l in itertools.product((.15,.35),(6.5,8.5),(5,7),(.6,1.)):
    p.REACT,p.VMAX,p.ACC,p.REACH=r,v,a,l; p.t_arrive.__defaults__=(r,l)
    for k,i in K:
        for j,o in p.options(k,i,n=1).items(): rng[(k,i)].setdefault(j,[]).append(o['m']>0)
for (k,i),d in base.items():
    print(k,'played',[r for a,b,r in M if a==k],' '.join(f"{j}:{100*q:.0f}%({100*np.mean(rng[(k,i)][j]):.0f}%)" for j,q in sorted(d.items(),key=lambda x:-x[1])))
