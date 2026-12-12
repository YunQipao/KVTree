from collections import defaultdict
from dataclasses import fields, is_dataclass

import torch


def storage_bytes(categories):
    """Count allocated tensor storage once across all supplied categories."""
    seen = set()
    totals = defaultdict(int)

    def visit(name, value):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            identity = (value.device, storage.data_ptr())
            if identity not in seen:
                seen.add(identity)
                totals[name] += storage.nbytes()
        elif isinstance(value, dict):
            for item in value.values():
                visit(name, item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(name, item)
        elif is_dataclass(value):
            for field in fields(value):
                visit(name, getattr(value, field.name))

    for name, value in categories.items():
        totals[name] = 0
        visit(name, value)
    return dict(totals)


def append(history, update):
    return update.contiguous() if history is None else torch.cat((history, update), dim=-2)
