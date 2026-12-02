import time,sys
n=int(sys.argv[1]); tag=sys.argv[2] if len(sys.argv)>2 else None
f='D:/Разобрать/nt/neural_trade/runs/experiments/nt336_bisect/driver.log'
for _ in range(n):
    if tag and ('ALLDONE '+tag) in open(f).read(): break
    time.sleep(10)
