"""carry the goal-2 camera on past frame 400, to the ball going in"""
from cam_g2 import *
J=json.load(open(G+'cam.json'));V={int(k):np.array(v) for k,v in J['cam'].items()};e=[]
for k in range(402,442,2):
    z=solve(k,[k-2,k-14,360],V,V[k-2]);V[k]=z[0];e.append(z[2])
z=solve(400,[440,430],{**V},V[440]);print('median error %.2f worst %.2f px; back to 400 from 440: '%(np.median(e),max(e)),np.round(z[0]-V[400],5))
J['cam']={int(k):v.tolist() for k,v in sorted(V.items())};json.dump(J,open(G+'cam.json','w'))
