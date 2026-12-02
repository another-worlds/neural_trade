import json,os,itertools
d={}
for f in "A B C1 C2 D1 D2".split():
    if os.path.exists(f+".json"):
        for k,v in json.load(open(f+".json")).items(): d[f+":"+k]=v
def cmp(x,y):
    a,b=d[x],d[y]; diffs=[(i,k,r[k],b[i][k]) for i,r in enumerate(a) for k in r if r[k]!=b[i].get(k)]
    print(x,"vs",y,"identical" if not diffs else f"{len(diffs)} diffs, e.g. {[t for t in diffs if t[1]=='val_loss'][:2] or diffs[:2]}")
print(list(d))
for x,y in itertools.combinations(d,2): cmp(x,y)
