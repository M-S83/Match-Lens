import re,io,contextlib
s=open('film2.py').read();s=s[:s.index("def person")]
exec(s);json.dump({k:v.tolist() for k in range(330,667) if (v:=bp(k)) is not None},open('g1/ballpx.json','w'));print(len(BP),'ball frames')
