import json,sys
from physics import *
P=json.load(open('ball_0.json')); D={p['k']:p for p in P}
SEG=dict(keeper_pass=(94,124),wide_pass=(178,204),loose=(236,246),after_tackle=(303,311),mid=(313,327),through_a=(328,354),through_b=(363,386),rebound=(394,402),rebound_long=(394,410),second_a=(403,427),second_b=(410,427),second_c=(412,427))
for n in sys.argv[1:]:
    a,b=SEG[n];K=[k for k in range(a,b+1) if k in D and D[k]['s']>.3 and not isdup(k)]
    if len(K)<5: print(n,'too few points',len(K)); continue
    r=fit(K,[D[k]['u'] for k in K]); q=r['fly']['q']
    print(f"{n:13s} n={len(K)} pick={r['pick']}",{h:tuple(round(float(r[h][x]),1) for x in('v','lo','hi','rms','bic')) for h in('roll','fly')},'decel %.1f'%r['roll']['q'][4],'fly start',np.round(q,1).tolist(),'peak h %.1f'%fly(q,tsec(np.array(K))-tsec(K[0]))[:,2].max())
