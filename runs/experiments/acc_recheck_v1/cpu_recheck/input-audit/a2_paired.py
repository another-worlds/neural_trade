import json, numpy as np
s=json.load(open('D:/Разобрать/nt/neural_trade/runs/experiments/capacity_v1/summary.json'))
r=json.load(open('out_a1.json'))
out={}
for h in range(3):
  for feat in ['range_pos','r15_usd','r15_over_sigma']:
    for arm in ['control','gru_small','linear_indicators','logreg']:
      d=[]
      for f in [-96,-95,-94,-93,-92]:
        row=[x for x in s if x['arm']==('control' if arm=='logreg' else arm) and x['fold']==f][0]
        net=row[f'h{h}/logreg_auc'] if arm=='logreg' else row[f'h{h}/direction/auc']
        d.append(r['folds'][str(f)]['rank_auc_test'][f'h{h}_{feat}'][0]-net)
      d=np.array(d); m=d.mean(); se=d.std(ddof=1)/np.sqrt(5)
      out[f'h{h} {feat} minus {arm}']=(round(m,4),round(m/se,2),[round(x,4) for x in d])
for k,v in out.items(): print(k,v)
json.dump(out,open('out_a2_paired.json','w'),indent=1)
