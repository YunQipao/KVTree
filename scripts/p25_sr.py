import os, sys, json, traceback, torch

sys.path.insert(0, os.path.abspath("third_party/checkouts/xKV/efficiency"))
from bench_decode_attn import benchmark_one

def main():
    with open("results/phase2_5/sr.jsonl", "x") as out:
        for t in [16384, 32768]:
            for b in [2, 8]:
                for mode in ["fa", "xkv", "xkey_sr", "xkv_sr"]:
                    for repeat in range(3):
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        try:
                            r = benchmark_one(
                                mode=mode,
                                seqlen=t,
                                batch_size=b,
                                rank_k=384,
                                rank_v=576,
                                group_size=4,
                                sparse_budget=2048,
                                warmup=5,
                                iters=20,
                            )
                            torch.cuda.synchronize()
                        except Exception as e:
                            traceback.print_exc()
                            r = dict(mode=mode, seqlen=t, batch_size=b, error=str(e))
                        r.update(
                            repeat=repeat,
                            peak=torch.cuda.max_memory_allocated(),
                            reserved=torch.cuda.max_memory_reserved(),
                        )
                        print(json.dumps(r), file=out, flush=True)
                        print(r, flush=True)
                        if "error" in r:
                            break


if __name__ == "__main__":
    main()
