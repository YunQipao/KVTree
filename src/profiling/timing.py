import resource
import sys
from time import perf_counter

import psutil
import torch


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    elif torch.device(device).type == "mps":
        torch.mps.synchronize()


def timed(device, call):
    synchronize(device)
    start = perf_counter()
    result = call()
    synchronize(device)
    return result, perf_counter() - start


def memory(device):
    device = torch.device(device)
    cpu_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats = {"cpu_rss_bytes": psutil.Process().memory_info().rss,
             "cpu_peak_rss_bytes": cpu_peak if sys.platform == "darwin" else cpu_peak * 1024}
    if device.type == "cuda":
        stats.update(gpu_peak_allocated=torch.cuda.max_memory_allocated(device),
                     gpu_peak_reserved=torch.cuda.max_memory_reserved(device))
    return stats
