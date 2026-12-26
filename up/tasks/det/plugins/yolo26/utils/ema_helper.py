"""Official YOLO26 EMA exposed through UP's existing EMA registry."""

import math
import os
from copy import deepcopy

import torch

from up.utils.general.registry_factory import EMA_REGISTRY

from ..models.model import official_model


class ModelEMA:
    def __init__(self, model):
        self.ema = deepcopy(model).eval()
        self.ema.requires_grad_(False)
        self.updates = 0
        self.batch_ema = (os.getenv("UP_YOLO26_BATCH_UPDATE") == "1"
                          and getattr(model, "task", None) == "detect")

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = 0.9999 * (1 - math.exp(-self.updates / 2000))
        source = model.state_dict()
        target = self.ema.state_dict()
        if self.batch_ema and next(model.parameters()).device.type == "mlu":
            if not getattr(self, "_batch_logged", False):
                print("YOLO26 EMA: batched MLU update", flush=True)
                self._batch_logged = True
            names = [name for name, value in target.items() if value.is_floating_point()]
            values = [target[name] for name in names]
            torch._foreach_mul_(values, decay)
            scaled = torch._foreach_mul([source[name] for name in names], 1 - decay)
            torch._foreach_add_(values, scaled)
            return
        for name, value in target.items():
            if value.dtype.is_floating_point:
                value *= decay
                value += (1 - decay) * source[name].detach()

    def update_attr(self, model, include):
        for name in include:
            if hasattr(model, name):
                setattr(self.ema, name, getattr(model, name))


@EMA_REGISTRY.register("official_yolo26")
class YOLO26EMA:
    def __init__(self, model):
        # Keep the same UP model/weight keys around the official EMA network.
        self.model = deepcopy(
            model.module if hasattr(model, "module") else model
        ).eval()
        self.official = ModelEMA(official_model(model).network)
        official_model(self.model).network = self.official.ema

    def step(self, model, curr_step=None):
        self.official.update(official_model(model).network)

    def state_dict(self):
        return {
            "ema_state_dict": self.model.state_dict(),
            "updates": self.official.updates,
        }

    def load_state_dict(self, state):
        self.model.load_state_dict(state["ema_state_dict"])
        self.official.updates = state["updates"]
