# camera path for the 3D passage: slow motion, two honest viewpoints (goal side and shooter side), no side view
import json,numpy as np
def ease(x): x=np.clip(x,0,1);return x*x*(3-2*x)
J=[];n=0
# shot 1: from behind the goal, 0:11.8 -> block, 3x slow, then hold
T1=1.12;N=int(T1*3*25)
for i in range(N+20):
    t=min(i/75,T1);e=ease(i/N);J.append([t,[-1+(-1.2)*e,-9+4.5*e,3.4-1.2*e],[-4+1.4*e,15.5-1.5*e,.7],40-6*e])
json.dump(len(J),open('r3d/film_split.json','w'))
# shot 2: from behind the shooter, same block then rebound and second shot
a,b=.75,2.40;N=int((b-a)*3*25)
for i in range(N+20):
    t=min(a+i/75,b);e=ease(i/N);J.append([t,[1.5+1.2*e,25-3*e,3.0+.8*e],[-2.6-1.4*e,10-6*e,.7],40])
json.dump(J,open('r3d/film.json','w'));print(len(J))
