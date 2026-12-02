import json, sys
a=json.load(open(sys.argv[1]+'/probe_values.json'));b=json.load(open(sys.argv[2]+'/probe_values.json'))
mx=0;n=0;kk=None;nz=0
for ra,rb in zip(a,b):
    for k in ra:
        if k.startswith('probe_'):
            n+=1; nz+= ra[k]!=0
            d=abs(ra[k]-rb[k])/max(abs(ra[k]),abs(rb[k]),1e-30) if ra[k]!=rb[k] else 0
            if d>mx: mx=d;kk=(k,ra[k],rb[k])
print("keys compared",n,"nonzero",nz,"max rel diff",mx,kk)
