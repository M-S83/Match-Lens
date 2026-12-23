from cam_g2 import *
J=json.load(open('g2_joint.json'));V={int(k):np.array(v) for k,v in J['cam'].items() if k!='half'};K0=sorted(V);e=[]
for k in range(92,402,2):
    if k in V:continue
    r=sorted(K0,key=lambda a:abs(a-k))[:2];z=solve(k,r,V,V[r[0]]);V[k]=z[0];e.append(z[2])
print('median match error %.2f, worst %.2f px'%(np.median(e),max(e)))
json.dump(dict(C=J['C'],k=J['k'],Lh=J['Lh'],W=J['W'],cam={int(k):v.tolist() for k,v in sorted(V.items())}),open(G+'cam.json','w'))
