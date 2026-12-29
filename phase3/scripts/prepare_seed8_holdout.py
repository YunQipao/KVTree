"""Fresh row group for replication. No training or inference, no model selection."""
import json, unicodedata, tempfile
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import ByteLevelBPETokenizer
from scripts.prepare_native_bpe import P,sha,FILES,URL,REV,fingerprints

Q=Path('datasets/replication_34')
RANGE=(102442279,105191201)
EXPECTED='1feb1ffffa8d4b207dcd6227f31c3783f6eead43d4989f90f743f71d0201f873'
BASE='1fc6394b09ef3ac3cf8d6c200b117fc9d9a3961f05efb6b48a7822125678ccc9'

def main():
    assert sha((P/'manifest.json').read_bytes())==BASE
    base=json.loads((P/'manifest.json').read_text())
    for k in ['encoder.json','vocab.bpe','footer.bin']:
        assert sha((P/k).read_bytes())==FILES[k]
    part=(Q/'group34.part').read_bytes()
    assert len(part)==RANGE[1]-RANGE[0]+1 and sha(part)==EXPECTED
    assert 34 not in base['groups']
    with tempfile.TemporaryFile(dir=Q) as f:
        f.write(b'PAR1')
        f.seek(RANGE[0]);f.write(part)
        f.seek(2148624810);f.write((P/'footer.bin').read_bytes())
        f.flush()
        pf=pq.ParquetFile(f)
        group=pf.metadata.row_group(34)
        for i in range(group.num_columns):
            c=group.column(i)
            start=c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
            assert start>=RANGE[0] and start+c.total_compressed_size<=RANGE[1]+1
        raw=pf.read_row_group(34,columns=['text','id','url']).to_pylist()
    assert len(raw)==1000
    seen=set()
    for name,s in base['splits'].items():
        src=P/name/'docs.jsonl'
        assert sha(src.read_bytes())==s['index_sha256']
        for row in src.read_text().splitlines():
            d=json.loads(row)
            keys={d['doc_hash'],d['url_hash'],d['id_hash']}
            assert not (seen & keys)
            seen.update(keys)
    kept=[]
    counts=dict(duplicate=0,short=0,shared64=0)
    for j,r in enumerate(raw):
        text=r['text']
        key=sha(' '.join(unicodedata.normalize('NFKC',text).casefold().split()).encode())
        ident=sha(r['id'].encode())
        url=sha(r['url'].strip().split('#')[0].rstrip('/').encode())
        if {key,ident,url}&seen:
            counts['duplicate']+=1
            continue
        seen.update((key,ident,url))
        kept.append((text,dict(doc_hash=key,id_hash=ident,url_hash=url,group=34,row=j)))
    tok=ByteLevelBPETokenizer(str(P/'encoder.json'),str(P/'vocab.bpe'),add_prefix_space=False)
    assert tok.get_vocab_size()==50257 and tok.token_to_id('<|endoftext|>')==50256
    docs=[]
    for (_,meta),enc in zip(kept,tok.encode_batch([a for a,b in kept],add_special_tokens=False)):
        ids=np.array(enc.ids+[50256],dtype='<u2')
        if len(ids)<65:
            counts['short']+=1
        else:docs.append((meta,ids))
    lengths=[len(ids)-63 for _,ids in docs]
    starts=np.cumsum([0]+lengths[:-1])
    cand=np.concatenate([fingerprints(ids) for _,ids in docs])
    rejected=np.zeros(len(docs),bool)
    hits={}
    for name,s in base['splits'].items():
        # Include windows crossing boundaries as a conservative extra exclusion.
        shards=[]
        for sh in s['shards']:
            fp=P/name/sh['file']
            assert sha(fp.read_bytes())==sh['sha256']
            shards.append(np.load(fp,mmap_mode='r'))
        ref=fingerprints(np.concatenate(shards))
        ref.sort()
        ix=np.searchsorted(ref,cand).clip(max=len(ref)-1)
        overlap=np.logical_or.reduceat(ref[ix]==cand,starts)
        hits[name]=int(overlap.sum())
        rejected |= overlap
        print(name,'overlaps',hits[name],flush=True)
        del shards,ref
    counts['shared64']=int(rejected.sum())
    docs=[pair for pair,bad in zip(docs,rejected) if not bad]
    assert len(docs)+sum(counts.values())==1000
    x=np.concatenate([ids for _,ids in docs])
    np.save(Q/'tokens.npy',x)
    cursor=0
    with (Q/'docs.jsonl').open('w') as f:
        for meta,ids in docs:
            print(json.dumps(dict(**meta,offset=cursor,length=len(ids))),file=f)
            cursor+=len(ids)
    assert cursor==len(x)
    m=dict(revision=REV,url=URL,bytes=RANGE,source_sha256=EXPECTED,base_manifest=BASE,
           group=34,original_count=len(raw),filtered=counts,overlap_counts=hits,documents=len(docs),
           tokens=len(x),targets=len(x)-len(docs),index_sha256=sha((Q/'docs.jsonl').read_bytes()),
           tokens_sha256=sha((Q/'tokens.npy').read_bytes()))
    out=(json.dumps(m,indent=2)+'\n').encode()
    (Q/'manifest.json').write_bytes(out)
    print(m,'Manifest SHA-256',sha(out))
if __name__=='__main__':main()
