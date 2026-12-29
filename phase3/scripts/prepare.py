"""Prepare the frozen splits from the public source files without network access."""
from pathlib import Path
import argparse, shutil
from scripts import prepare_native_bpe as first, prepare_seed8_holdout as second, prepare_plus as third

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parquet',type=Path)
    p.add_argument('encoder',type=Path)
    p.add_argument('merges',type=Path)
    args=p.parse_args()
    for d in (first.P,second.Q,third.Z):
        d.mkdir(parents=True,exist_ok=True)
    for src,dst in [(args.encoder,'encoder.json'),(args.merges,'vocab.bpe')]:
        assert first.sha(src.read_bytes())==first.FILES[dst]
        if src.resolve()!=(first.P/dst).resolve():shutil.copyfile(src,first.P/dst)
    with args.parquet.open('rb') as f:
        for path,(a,b),digest in [
          (first.P/'start.bin',(0,100663295),first.FILES['start.bin']),
          (first.P/'footer.bin',(2148624810,2152819113),first.FILES['footer.bin']),
          (second.Q/'group34.part',second.RANGE,second.EXPECTED),
          (third.Z/'rows35_121.bin',third.RANGE,third.SOURCE)]:
            f.seek(a)
            data=f.read(b-a+1)
            if first.sha(data)!=digest:raise ValueError('Unexpected source range '+path.name)
            path.write_bytes(data)
    first.main()
    second.main()
    third.main()
    assert first.sha((third.Z/'manifest.json').read_bytes())=='f89e36adf40ec732a3296bb89b441baa15f218fd002f9be859f507cb2b3ccdbf'

if __name__=='__main__':main()
