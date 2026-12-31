"""Recompute the pre-extension comparison from the published aggregate tables."""
from pathlib import Path
import csv

def review(root):
    with (root/'performance.csv').open() as f:
        rows={(r['arm'],r['mode'],int(r['batch']),int(r['length'])):r for r in csv.DictReader(f)}
    for b,n in [(1,128),(1,512),(1,2048),(1,8000),(4,512),(4,2048),(4,4096)]:
        x,y=rows['StarV','keys',b,n],rows['GQA2','relay',b,n]
        assert x['trials']==y['trials']=='27'
        print(f'{b} × {n}',*(f"{100*(float(x[k])/float(y[k])-1):+.2f}%" for k in
                              ('prefill_ms','decode_ms','peak_mib','reserved_mib')))
if __name__=='__main__':
    review(Path('results/star100'))
