import json
import torch


def profile(e, files, root, info, trial):
    from collections import Counter
    import copy

    A = torch.profiler.ProfilerActivity

    def trace(batches, flag):
        torch.backends.cnnl.allow_tf32 = flag
        torch.backends.mlu.matmul.allow_tf32 = flag and info["matmul_tf32"]
        with torch.profiler.profile(activities=[A.CPU, A.PrivateUse1]) as p:
            for x in batches:
                e.detector(copy.copy(x))
                torch.mlu.synchronize()
        events = p.profiler.kineto_results.events()
        ops = {z.correlation_id(): z.name() for z in events if z.name().startswith("aten::")}
        ks = [
            z
            for z in events
            if "PrivateUse1" in str(z.device_type())
            and z.duration_ns() > 0
            and z.name()
            not in ("Device Idle", "Computation Kernel", "Communication Kernel", "Memory Kernel")
        ]
        ns = Counter()
        calls = Counter()
        end = 0
        for z in sorted(ks, key=lambda z: (z.start_ns(), -z.duration_ns())):
            t = z.end_ns() - max(end, z.start_ns())
            end = max(end, z.end_ns())
            if t > 0:
                key = (ops.get(z.linked_correlation_id(), ""), z.name())
                ns[key] += t
                calls[key] += 1
        assert ns
        return ns, calls

    ns = Counter()
    calls = Counter()
    per = []

    def dump(file, n, c):
        (root / file).write_text(
            json.dumps(
                dict(
                    meta=info,
                    groups_ns=per,
                    kernels=[
                        dict(operator=k[0], kernel=k[1], ns=v, calls=c[k])
                        for k, v in n.most_common()
                    ],
                ),
                indent=1,
            )
        )

    with torch.no_grad():
        for i in range(0, len(files), 40):
            batches = [e.fetch(files[j : j + 8]) for j in range(i, min(len(files), i + 40), 8)]
            if i == 0 and trial != "C":
                trace(batches[:1], False)
                dump("strict-sample.json", *trace(batches[:1], False))
                trace(batches[:1], info["conv_tf32"])
            a, c = trace(batches, info["conv_tf32"])
            ns.update(a)
            calls.update(c)
            per.append(sum(a.values()))
            if i % 400 == 0 or i + 40 >= len(files):
                print("profile", i + 40, sum(ns.values()) / 1e9)
                dump("ops-profile.json", ns, calls)
