import hashlib
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

ARTICLE = re.compile(r"^\s*=\s+[^=\s][^=]*\s+=\s*$")


def documents(path):
    rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
    start = None
    for index, line in enumerate([*rows, " = sentinel = "]):
        if ARTICLE.fullmatch(line):
            if start is not None:
                text = "\n".join(rows[start:index]).strip()
                if text:
                    yield {"id": f"{Path(path).stem}:{start}",
                           "sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text}
            start = index


def splits(directory, seed):
    result = {}
    seen = set()
    for name, file in [("fit", "train"), ("validation", "validation"), ("test", "test")]:
        result[name] = []
        for doc in documents(Path(directory) / f"{file}.parquet"):
            if doc["sha256"] not in seen:
                result[name].append(doc)
                seen.add(doc["sha256"])
        random.Random(seed).shuffle(result[name])
    if not all(result.values()):
        raise ValueError("One or more empty corpus splits")
    return result


def fixed_samples(docs, encode, length, count):
    result = []
    for doc in docs:
        tokens = encode(doc["text"])
        if len(tokens) >= length:
            result.append(({k: doc[k] for k in ("id", "sha256")}, tokens[:length]))
        if len(result) == count:
            return result
    raise ValueError(f"Only {len(result)} of {count} documents support {length} tokens")


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
