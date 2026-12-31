"""Compare the prespecified StarV tail mode with the six relay implementations."""
from pathlib import Path
import csv

def review(root):
    with (root/'performance.csv').open() as f:
        rows={(r['arm'],r['mode'],int(r['batch']),int(r['length'])):r for r in csv.DictReader(f)}
    for b,n in [(1,128),(1,512),(1,2048),(1,8000),(4,512),(4,2048),(4,4096)]:
        for arm in ['GQA5','CLA','MQA','C82','T82','StarV']:
            x,y=rows['StarV','tail',b,n],rows[arm,'relay',b,n]
            assert x['trials']==y['trials']=='27'
            print(f'{b} × {n}',arm,*(f"{100*(float(x[k])/float(y[k])-1):+.2f}%" for k in
                              ('prefill_ms','decode_ms','peak_mib','reserved_mib')))
if __name__=='__main__':
    review(Path('results/p079'))
