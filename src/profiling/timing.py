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
    stats = {"cpu_rss_bytes": psutil.Process().memory_info().rss}
    if device.type == "cuda":
        stats.update(gpu_peak_allocated=torch.cuda.max_memory_allocated(device),
                     gpu_peak_reserved=torch.cuda.max_memory_reserved(device))
    return stats
