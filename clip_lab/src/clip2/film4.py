"""film of goal 1 with the available passes added: film2 plus live arrows and three pauses, pass model 3"""
s=open('film2.py').read()
def rep(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
rep("def marks(im,k,ring=True):\n","import pview\nBL=(255,200,110)\ndef marks(im,k,ring=True,full=False):\n    if 506<=k<=639:pview.opts(im,k,live=not full)\n")
rep("cur=None\nfor k in range(325,641):","""PASS={512:('5:27','One pass was on','Yellow #11 was on. The passes in amber were tight, with two opponents close.\\nGreen: on. Amber: tight. Dashed: covered.'),
562:('5:28','Three passes were on','Yellow #11 was level, about 8 m away. The other two were behind the ball.\\nGreen: on. Amber: tight. Dashed: covered.'),
634:('5:31','Yellow #9 was between on and tight','#9 was about 5 m ahead of the ball and onside.\\nThe player further across was offside.')}
def lab(k):return {j:o['lab'] for j,o in pview.L[k]['opt'].items()}
for k,n in((512,1),(562,3),(634,0)):
    on=[j for j,l in lab(k).items() if l=='on'];print(k,on);assert len(on)==n
assert lab(634)['95']=='tight' and lab(634)['105']=='offside'
cur=None
for k in range(325,641):""")
rep("    put(im)\n# ---------- the shot","""    put(im)
    if k in PASS:
        f=minimap(marks(base(k),k,full=True),k);t=PASS[k];put(panel(f,t[0],t[1],t[2],'Estimated from positions and speeds'),165)
# ---------- the shot""")
rep("'Not clear: whether the goalkeeper touched it, and the scorer’s number'],","'Not clear: whether the goalkeeper touched it, and the scorer’s number','Passes: worked out from who could reach the ball first'],")
exec(compile(s,'film3','exec'))
