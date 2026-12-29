"""Expand the pinned train stream with new groups, protecting all prior evaluation splits."""
import tempfile,unicodedata,json
from collections import Counter
from scripts.prepare_seed8_holdout import Q,BASE
from scripts.prepare_native_bpe import P,sha,FILES,URL,REV,fingerprints
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import ByteLevelBPETokenizer
Z=Path('datasets/plus')
SOURCE='af27b3e81a6dd3680b6fe6f9a935b2a429db536c1552617a8e510e8175746040'
RANGE=[105191310,363687037]
def protect(records,ref):
    hashes=np.concatenate([fingerprints(ids) for meta,ids in records])
    bad=np.zeros(len(hashes),bool)
    for i in range(0,len(hashes),500000):
        block=hashes[i:i+500000]
        ix=np.searchsorted(ref,block).clip(max=len(ref)-1)
        bad[i:i+len(block)]=ref[ix]==block
    starts=np.cumsum([0]+[len(ids)-63 for meta,ids in records[:-1]])
    return np.logical_or.reduceat(bad,starts)
def save(split,records):
    x=np.concatenate([a for d,a in records])
    np.save(Z/(split+'.npy'),x)
    pos=0
    f=Z/(split+'.jsonl')
    with f.open('w') as out:
        for d,a in records:
            print(json.dumps(dict(d,offset=pos,length=len(a))),file=out)
            pos+=len(a)
    return dict(tokens=pos,documents=len(records),sha256=sha((Z/(split+'.npy')).read_bytes()),index=sha(f.read_bytes()))
def main():
    assert sha((P/'manifest.json').read_bytes())==BASE
    qsha=sha((Q/'manifest.json').read_bytes())
    assert qsha=='ca109ede273a2fbca370e46ea1d71df5193b1d1658e64410c8ebd1fc5d69c9e0'
    for k in ['encoder.json','vocab.bpe','footer.bin']:assert sha((P/k).read_bytes())==FILES[k]
    seen=set()
    tokens={}
    seenrows=[]
    splits=json.loads((P/'manifest.json').read_text())['splits']
    splits['replica']=json.loads((Q/'manifest.json').read_text())
    for name,info in splits.items():
        d=Q if name=='replica' else P/name
        assert sha((d/'docs.jsonl').read_bytes())==info['index_sha256']
        rows=[json.loads(l) for l in (d/'docs.jsonl').read_text().splitlines()]
        for row in rows:seen.update(row[k] for k in ('doc_hash','url_hash','id_hash'))
        if name=='train':seenrows=rows
        sh=info['shards'] if name!='replica' else [dict(file='tokens.npy',sha256=info['tokens_sha256'])]
        for a in sh:assert sha((d/a['file']).read_bytes())==a['sha256']
        tokens[name]=np.concatenate([np.load(d/a['file']) for a in sh])
    protected=np.concatenate([fingerprints(x) for k,x in tokens.items() if k!='train'])
    protected.sort()
    base=tokens.pop('train')
    train=[(d,base[d['offset']:d['offset']+d['length']]) for d in seenrows]
    hold=[]
    n=len(base)
    counts=Counter()
    tok=ByteLevelBPETokenizer(str(P/'encoder.json'),str(P/'vocab.bpe'),add_prefix_space=False)
    assert tok.get_vocab_size()==50257
    part=(Z/'rows35_121.bin').read_bytes()
    assert sha(part)==SOURCE and len(part)==RANGE[1]-RANGE[0]+1
    with tempfile.TemporaryFile(dir=Z) as f:
        f.write(b'PAR1');f.seek(RANGE[0]);f.write(part)
        f.seek(2148624810);f.write((P/'footer.bin').read_bytes());f.flush()
        pf=pq.ParquetFile(f)
        for i in range(35,122):
            if i<120 and n>=100000001:continue
            g=pf.metadata.row_group(i)
            for j in range(g.num_columns):
                c=g.column(j)
                off=c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
                assert RANGE[0]<=off and off+c.total_compressed_size<=RANGE[1]+1
            raw=pf.read_row_group(i,columns=['text','url','id']).to_pylist()
            kept=[]
            for j,row in enumerate(raw):
                s=row['text']
                key=sha(' '.join(unicodedata.normalize('NFKC',s).casefold().split()).encode())
                url=sha(row['url'].strip().split('#')[0].rstrip('/').encode())
                ident=sha(row['id'].encode())
                if seen & {key,url,ident}:
                    counts['duplicate']+=1
                    continue
                seen.update((key,url,ident))
                kept.append((s,dict(doc_hash=key,url_hash=url,id_hash=ident,group=i,row=j)))
            docs=[]
            for (_,d),enc in zip(kept,tok.encode_batch([a for a,b in kept],add_special_tokens=False)):
                ids=np.array(enc.ids+[50256],dtype='<u2')
                if len(ids)<65:counts['short']+=1
                else:docs.append((d,ids))
            bad=protect(docs,protected)
            counts['old_split_overlap']+=int(bad.sum())
            for item,drop in zip(docs,bad):
                if drop:continue
                if i<120:
                    train.append(item);n+=len(item[1])
                else:hold.append(item)
            if i%5==0:print(i,n,counts,flush=True)
    assert n>=100000001
    x=np.concatenate([a for d,a in train])
    assert sha(x[:20000001].tobytes())=='e2a95b281f7021de90d054250e557c718eeae1c52e6e58f57f677a553541df31'
    ref=fingerprints(x)
    ref.sort()
    for k in ('val','test','replica'):
        z=fingerprints(tokens[k])
        assert not (ref[np.searchsorted(ref,z).clip(max=len(ref)-1)]==z).any(),k
    bad=protect(hold,ref)
    counts['heldout_train_overlap']=int(bad.sum())
    hold=[doc for doc,b in zip(hold,bad) if not b]
    assert len(hold)>1500
    out=dict(source=URL,revision=REV,byte_range=RANGE,source_sha256=SOURCE,base=BASE,replica=qsha,
      old_tokens=len(base),last_group=train[-1][0]['group'],train=save('train',train),heldout=save('heldout',hold),
      new_test_groups=[120,121],filtered=counts,stream=sha(x[:100000001].tobytes()))
    b=(json.dumps(out,indent=2)+'\n').encode()
    (Z/'manifest.json').write_bytes(b)
    print(json.dumps(out,indent=2),sha(b),flush=True)
if __name__=='__main__':main()
