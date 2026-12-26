import json
import torch


def profile(e, files, root, info, trial):
    import collections

    A = torch.profiler.ProfilerActivity
    totals = collections.Counter()
    for start in range(0, len(files), 80):
        batches = [e.fetch(files[j : j + 8]) for j in range(start, min(start + 80, len(files)), 8)]
        torch.mlu.synchronize()
        with torch.no_grad(), torch.profiler.profile(activities=[A.CPU, A.PrivateUse1]) as p:
            for x in batches:
                e.detector(x)
                torch.mlu.synchronize()
        events = p.profiler.kineto_results.events()
        kernels = [
            z
            for z in events
            if "PrivateUse1" in str(z.device_type())
            and z.duration_ns() > 0
            and z.name()
            not in ("Device Idle", "Computation Kernel", "Memory Kernel", "Communication Kernel")
        ]
        assert kernels
        end = 0
        for z in sorted(kernels, key=lambda a: a.start_ns()):
            ns = max(0, z.end_ns() - max(end, z.start_ns()))
            totals[z.name()] += ns
            end = max(z.end_ns(), end)
    info["profiled_batches"] = len(files) // 8
    (root / "kernels.json").write_text(json.dumps(dict(meta=info, kernel_ns=totals), indent=2))
    print("profile", len(totals), sum(totals.values()) / (len(files) // 8 * 1e6))
