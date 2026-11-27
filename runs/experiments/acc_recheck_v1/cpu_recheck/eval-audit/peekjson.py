import json,sys
r=json.load(open(sys.argv[1],encoding='utf-8'))
print(r.keys())
h=r['model']['horizons']['h1']
print(h['direction']['auc'], h['variance'])
print(r['baselines'].keys())
print(r['baselines']['logreg_lags']['horizons']['h1']['direction']['auc'], r['baselines']['const_var']['horizons']['h1']['variance']['crps'])
print({k:v for k,v in r['meta'].items() if k not in ('blocks',)})
