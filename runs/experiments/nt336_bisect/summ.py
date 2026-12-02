import json,sys
rows=[json.loads(l) for l in open('D:/Разобрать/nt/neural_trade/runs/experiments/nt336_bisect/results.jsonl')]
for r in rows:
    print(r['label'],r['sha'],round(r.get('median',0),5),'spread %.3f'%r.get('spread',0),'cpu %.0f'%(r.get('cpu_mean') or 0),'pyt',r.get('pytest_frac'),r['run_id'][:20] if 'run_id' in r else '')
