# ground position under the ball during fitted flights (elsewhere the ball is taken as on the grass)
import json
from physics import *
o={}
for q,a,b in(([-21.3,20.7,.2,11.6,-.4,2.7],304,327),(json.load(open('rebound.json'))['q'],394,411),([-4.49,8.14,.28,-.83,-17.89,1.72],412,427)):
    if a==304:
        D={p['k']:p for p in json.load(open('ball_0.json'))};K=[k for k in range(a,b+1) if k in D and D[k]['s']>.3 and not isdup(k)];q=fit(K,[D[k]['u'] for k in K])['fly']['q']
    for k in range(a,b+1): o[k]=fly(q,[tsec(k)-tsec(a)+1e-9])[0].round(3).tolist()
json.dump(o,open('ballground.json','w'))
