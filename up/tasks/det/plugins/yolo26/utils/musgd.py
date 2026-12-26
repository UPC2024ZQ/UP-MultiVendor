"""Muon-SGD optimizer for the pinned YOLO26 training recipes."""

import os
from collections import defaultdict

import torch


def orthogonalize(matrix):
    matrix = matrix.bfloat16()
    matrix /= matrix.norm() + 1e-7
    transpose = matrix.shape[0] > matrix.shape[1]
    if transpose:
        matrix = matrix.T
    for _ in range(5):
        gram = matrix @ matrix.T
        polynomial = -4.7750 * gram + 2.0315 * gram @ gram
        matrix = 3.4445 * matrix + polynomial @ matrix
    return matrix.T if transpose else matrix


def muon_direction(gradient, buffer, momentum, nesterov):
    buffer.lerp_(gradient, 1 - momentum)
    update = gradient.lerp(buffer, momentum) if nesterov else buffer
    if update.ndim == 4:
        update = update.view(len(update), -1)
    return update


def muon_update(gradient, buffer, momentum, nesterov):
    update = orthogonalize(muon_direction(gradient, buffer, momentum, nesterov))
    update *= max(1, gradient.size(-2) / gradient.size(-1)) ** 0.5
    return update


def orthogonalize_batch(matrices):
    """Run the original five BF16 iterations with a separate norm for each matrix."""
    matrices = torch.stack(matrices).bfloat16()
    matrices /= torch.linalg.vector_norm(matrices, dim=(-2, -1), keepdim=True) + 1e-7
    transpose = matrices.size(-2) > matrices.size(-1)
    if transpose:
        matrices = matrices.transpose(-2, -1)
    for _ in range(5):
        gram = matrices.bmm(matrices.transpose(-2, -1))
        polynomial = -4.7750 * gram + (2.0315 * gram).bmm(gram)
        matrices = 3.4445 * matrices + polynomial.bmm(matrices)
    return matrices.transpose(-2, -1) if transpose else matrices


class MuSGD(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        momentum=0.0,
        weight_decay=0.0,
        nesterov=False,
        use_muon=False,
        muon=0.5,
        sgd=0.5,
        cls_w=1.0,
        param_names=None,
        detection=False,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            use_muon=use_muon,
        )
        if detection:
            defaults["param_names"] = param_names
        super().__init__(params, defaults)
        self.muon, self.sgd, self.cls_w = muon, sgd, cls_w
        self.detection = detection
        self.grouped_orthogonalization = detection and os.getenv("UP_YOLO26_GROUPED_MUON") == "1"

        self.batch_sgd = detection and os.getenv("UP_YOLO26_BATCH_UPDATE") == "1"

    @staticmethod
    def _batch_sgd(entries, group, lr):
        params, grads, buffers = map(list, zip(*entries))
        momentum = group["momentum"]
        if group["weight_decay"]:
            grads = torch._foreach_add(grads, params, alpha=group["weight_decay"])
        torch._foreach_mul_(buffers, momentum)
        torch._foreach_add_(buffers, grads)
        updates = torch._foreach_add(grads, buffers, alpha=momentum) if group["nesterov"] else buffers
        torch._foreach_add_(params, updates, alpha=-lr)

    def grouped_updates(self, group):
        buckets = defaultdict(list)
        updates = {}
        for parameter in group["params"]:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            gradient = parameter.grad
            state = self.state[parameter]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(parameter)
                state["momentum_buffer_SGD"] = torch.zeros_like(parameter)
            direction = muon_direction(gradient, state["momentum_buffer"],
                                       group["momentum"], group["nesterov"])
            scale = max(1, gradient.size(-2) / gradient.size(-1)) ** 0.5
            buckets[direction.device, direction.dtype, direction.shape].append((parameter, direction, scale))
        for entries in buckets.values():
            matrix = entries[0][1]
            # Bound the larger of the batched matrices and their Gram matrices.
            rows, cols = matrix.shape
            chunk_size = max(1, min(32, 4_194_304 // max(rows * cols, min(rows, cols) ** 2)))
            for start in range(0, len(entries), chunk_size):
                chunk = entries[start:start + chunk_size]
                if len(chunk) == 1:
                    parameter, direction, scale = chunk[0]
                    updates[parameter] = orthogonalize(direction).mul_(scale)
                    continue
                batched = orthogonalize_batch([direction for _, direction, _ in chunk])
                for index, (parameter, _, scale) in enumerate(chunk):
                    updates[parameter] = batched[index].mul_(scale)
        return updates

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            batches = defaultdict(list)
            grouped = self.grouped_updates(group) if self.grouped_orthogonalization and group["use_muon"] else None
            for index, parameter in enumerate(group["params"]):
                if parameter.grad is None:
                    if not self.detection:
                        continue
                    parameter.grad = torch.zeros_like(parameter)
                lr = group["lr"]
                names = group.get("param_names")
                if names is not None and "cv3" in names[index] and "23" in names[index]:
                    lr *= self.cls_w
                gradient = parameter.grad
                state = self.state[parameter]
                momentum = group["momentum"]
                nesterov = group["nesterov"]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(parameter)
                    if group["use_muon"]:
                        state["momentum_buffer_SGD"] = torch.zeros_like(parameter)
                if group["use_muon"]:
                    if grouped is None:
                        update = muon_update(gradient, state["momentum_buffer"], momentum, nesterov)
                    else:
                        update = grouped.pop(parameter)
                    parameter.add_(
                        update.reshape(parameter.shape), alpha=-(lr * self.muon)
                    )
                    buffer = state["momentum_buffer_SGD"]
                    sgd_lr = lr * self.sgd
                else:
                    buffer = state["momentum_buffer"]
                    sgd_lr = lr
                # Keep the Muon update before weight decay and preserve head-specific rates.
                if self.batch_sgd and parameter.device.type == "mlu" and parameter.dtype == torch.float32:
                    batches[parameter.device, sgd_lr].append((parameter, gradient, buffer))
                    continue
                if group["weight_decay"] != 0:
                    gradient = gradient.add(parameter, alpha=group["weight_decay"])
                buffer.mul_(momentum).add_(gradient)
                update = gradient.add(buffer, alpha=momentum) if nesterov else buffer
                parameter.add_(update, alpha=-sgd_lr)
            if batches and not getattr(self, "_batch_logged", False):
                print("YOLO26 MuSGD: batched MLU update", flush=True)
                self._batch_logged = True
            for (_, rate), entries in batches.items():
                self._batch_sgd(entries, group, rate)
        return loss
