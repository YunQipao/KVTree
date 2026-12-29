"""Build independent document splits from verified byte ranges of one pinned Parquet."""
from pathlib import Path
import hashlib, json, unicodedata
from collections import Counter,defaultdict
import numpy as np
import pyarrow.parquet as pq
from tokenizers import ByteLevelBPETokenizer
import tokenizers
from importlib.metadata import version

P=Path("datasets/fineweb")
REV="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
URL=f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/{REV}/sample/10BT/000_00000.parquet"
FILES={"start.bin":"c9ca3d6353ffee3ddf71ffafc92b361cf297b081cb2e56159071750108dc8208",
       "footer.bin":"90388974d0dedc877d7aa6bfebeb6883f5093008e01421d9546300ed0bfa1d35",
       "encoder.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
       "vocab.bpe":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"}

def sha(b):
    return hashlib.sha256(b).hexdigest()

def fingerprints(ids):
    # All 64-token substrings. Hash collisions can only over-filter, never hide exact matches.
    z=ids.astype(np.uint64)+1
    for stride in (1,2,4,8,16,32):
        z=(z[:-stride]*np.uint64(11400714819323198485)) ^ z[stride:]
    return z

def partition(key):
    bucket=int(key[:12],16)%100
    if bucket<3:return 'test'
    if bucket<6:return 'val'
    if bucket<10:return 'probe_train'
    if bucket<12:return 'probe_val'
    return 'train'

def main():
    for name,digest in FILES.items():
        assert sha((P/name).read_bytes())==digest,name
    with (P/'partial.parquet').open('wb') as f:
        f.write((P/'start.bin').read_bytes())
        f.seek(2148624810)
        f.write((P/'footer.bin').read_bytes())
    p=pq.ParquetFile(P/'partial.parquet')
    groups=[]
    for i in range(p.num_row_groups):
        g=p.metadata.row_group(i)
        cols=[g.column(j) for j in range(g.num_columns)]
        if max((c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset)+c.total_compressed_size for c in cols)>100663296:
            break
        groups.append(i)
    print('complete row groups',len(groups),flush=True)
    tok=ByteLevelBPETokenizer(str(P/'encoder.json'),str(P/'vocab.bpe'),add_prefix_space=False)
    assert tok.get_vocab_size()==50257 and tok.token_to_id('<|endoftext|>')==50256
    assert tok.encode("Hello, world!").ids==[15496,11,995,0]
    seen=set()
    docs=defaultdict(list)
    counts=Counter()
    for i in groups:
        raw=p.read_row_group(i,columns=['id','url','text']).to_pylist()
        kept=[]
        for j,r in enumerate(raw):
            text=r['text']
            key=sha(' '.join(unicodedata.normalize('NFKC',text).casefold().split()).encode())
            doc_id=sha(r['id'].encode())
            url=sha(r['url'].strip().split('#')[0].rstrip('/').encode())
            if {key,doc_id,url}&seen:
                counts['duplicate']+=1
                continue
            seen.update((key,doc_id,url))
            kept.append((text,dict(doc_hash=key,url_hash=url,id_hash=doc_id,group=i,row=j)))
        for (_,meta),enc in zip(kept,tok.encode_batch([r[0] for r in kept],add_special_tokens=False)):
            ids=np.array(enc.ids+[50256],dtype='<u2')
            if len(ids)<65:
                counts['short']+=1
                continue
            docs[partition(meta['doc_hash'])].append((meta,ids))
        if i%5==0: print('tokenized',i,flush=True)
    manifest=dict(url=URL,revision=REV,tokenizer='GPT-2 BPE + EOS per document',
        tokenizer_url='https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/',
        byte_ranges=[[0,100663295],[2148624810,2152819113]],sha256=FILES,
        groups=groups,rows=len(groups)*1000,tokenizers=tokenizers.__version__,pyarrow=version('pyarrow'),
        rule='NFKC casefold whitespace SHA256, distinct URL and id. First 12 hex digits mod 100. No shared 64-token span between splits; filter later split.',
        splits={})
    # Screen each later split against every earlier split, with training given priority.
    earlier=[]
    for split in ('train','probe_train','probe_val','val','test'):
        records=docs[split]
        if earlier:
            lengths=[len(ids)-63 for _,ids in records]
            hashes=np.concatenate([fingerprints(ids) for _,ids in records])
            hit=np.zeros(len(hashes),bool)
            for ref in earlier:
                ix=np.searchsorted(ref,hashes)
                hit |= ref[ix.clip(max=len(ref)-1)]==hashes
            bad=np.logical_or.reduceat(hit,np.cumsum([0]+lengths[:-1]))
            counts['shared_span_removed_'+split]=int(bad.sum())
            records=[r for r,b in zip(records,bad) if not b]
        all_hashes=np.concatenate([fingerprints(ids) for _,ids in records])
        all_hashes.sort()
        earlier.append(all_hashes)
        d=P/split
        d.mkdir(exist_ok=True)
        shards=[]
        total=0
        with (d/'docs.jsonl').open('w') as f:
            for idx in range(0,len(records),1000):
                batch=records[idx:idx+1000]
                dest=d/f'{idx//1000:03d}.npy'
                x=np.concatenate([ids for _,ids in batch])
                np.save(dest,x)
                shards.append(dict(file=dest.name,sha256=sha(dest.read_bytes()),tokens=len(x)))
                for meta,ids in batch:
                    print(json.dumps(dict(**meta,offset=total,length=len(ids))),file=f)
                    total+=len(ids)
        manifest['splits'][split]=dict(documents=len(records),tokens=total,shards=shards,
                    index_sha256=sha((d/'docs.jsonl').read_bytes()))
        print(split,len(records),total,flush=True)
    manifest['filtered']=dict(counts)
    assert sum(v['documents'] for v in manifest['splits'].values())+sum(counts.values())==manifest['rows']
    print(counts)
    (P/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':
    main()
