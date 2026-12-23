import json,cv2,numpy as np,os,sys,glob
from PIL import Image,ImageDraw,ImageFont
from overlay import Scene,writer
from geom import *
FD='/usr/share/fonts/opentype/inter/'
F=lambda n,s:ImageFont.truetype(FD+f'Inter-{n}.otf',s)
H,Bd,Sm=F('SemiBold',30),F('Regular',22),F('Medium',17); AC=(255,190,70)
def panel(im,time,head,body,grade=None,y=None,x=40):
    p=Image.fromarray(im[:,:,::-1]);d=ImageDraw.Draw(p,'RGBA'); lines=body.split('\n') if body else []
    w=max([d.textlength(head,H)]+[d.textlength(l,Bd) for l in lines]+[d.textlength(f'{time}   {grade or ""}',Sm)])+56; h=30+26+40+30*len(lines)+8; y=y or 720-h-36
    d.rectangle([x,y,x+w,y+h],fill=(10,18,14,215)); d.rectangle([x,y,x+5,y+h],fill=AC+(255,))
    d.text((x+26,y+16),time,font=Sm,fill=AC); 
    if grade: d.text((x+26+d.textlength(time+'   ',Sm),y+16),grade,font=Sm,fill=(190,205,196))
    d.text((x+26,y+42),head,font=H,fill='white')
    for i,l in enumerate(lines): d.text((x+26,y+86+30*i),l,font=Bd,fill=(222,232,226))
    return np.array(p)[:,:,::-1].copy()
def card(title,lines,foot=None):
    p=Image.new('RGB',(1280,720),(16,28,22));d=ImageDraw.Draw(p);d.rectangle([96,190,104,190+70],fill=AC);d.text((128,188),title,font=F('SemiBold',54),fill='white')
    for i,l in enumerate(lines): d.text((128,290+42*i),l,font=F('Regular',27),fill=(214,226,219))
    if foot: d.text((128,630),foot,font=Sm,fill=(150,170,158))
    return np.array(p)[:,:,::-1].copy()
# start frame, clock, headline, body, evidence, freeze (s)
CAP=[(0,'0:00','Chelsea played it back','The ball rolled to the goalkeeper.','Seen clearly',0),
(88,'0:03','The goalkeeper passed wide','The pass started at about 56 km/h.','Measured',0),
(124,'0:04','#31 received it in space','The nearest opponent was more than 10 m away.','Measured',0),
(177,'0:06','#31 passed to the touchline','The pass started at about 45 km/h.','Measured',0),
(229,'0:08','City challenged and the ball ran loose','The last touch could not be seen.','Unclear',0),
(248,'0:08','A Chelsea midfielder collected it','City players closed from about 3 m to under 1 m.','Measured',0),
(302,'0:10','Chelsea lost the ball','With an opponent under 1 m away, a Chelsea foot played it.\nIt flew about 10 m at roughly 40 km/h, straight to City.','Seen clearly and measured',1.6),
(328,'0:11','City played it through','The pass started at about 33 km/h.','Measured',0),
(350,'0:12','A team-mate ran on to it','The nearest defender was about 4 m away.','Measured',0),
(369,'0:12','The goalkeeper came out','From about 9 m to 2.5 m from the ball. The body blocked about\n14% of the goal at first, and about half by the shot.','Estimated from body position',0),
(390,'0:13','The goalkeeper blocked the shot','The ball was hidden at contact, so no speed is given.','Block seen; probably the leg',1.6),
(411,'0:14','The rebound was shot wide','About 60 km/h, passing about 1 m outside the post.','Measured from the ball\'s flight',1.2)]
if __name__=='__main__':
    S=Scene('T0.json','ball_0.json'); w=writer(sys.argv[1],25); W=lambda im,n=1:[w.stdin.write(im.tobytes()) for _ in range(n)]
    W(card('One turnover, two shots, no goal',['Man City v Chelsea, match clock 38:41 to 38:55','Real footage with measured graphics, then a 3D view of the key moment']),75)
    for k in range(0,434):
        if isdup(k): continue
        c=[c for c in CAP if c[0]<=k][-1]; im=panel(S.draw(k,cv2.imread(B+f'frames/{k:05d}.jpg')),*c[1:5],x=600 if c[0]==411 else 40); W(im)
        nx=k+1 if not isdup(k+1) else k+2
        if c[5] and c[0]<=k<c[0]+(nx-k): W(im,int(c[5]*25))
    J=sorted(glob.glob('r3d/film/*.jpg')); n1=json.load(open('r3d/film_split.json'))
    if J:
        for i,f in enumerate(J):
            a=('3D view, one third speed','From behind the goal','The goalkeeper closed the space before the block.') if i<n1 else ('3D view, one third speed','From behind the shooter','The rebound came out to a second City player, who shot wide.')
            W(panel(cv2.imread(f),*a,'Positions measured; body depth estimated'))
    W(card('What is solid and what is not',['Solid: order of events, player positions, ball speeds in clear view','Estimated: body shape in 3D, how much of the goal was covered','Unclear: last touch at 0:08. The block was probably made with the leg','Left out: speed of the first shot'],'Speeds use the true 25 frames per second. Positions are within about half a metre.'),150)
    w.stdin.close();w.wait()
