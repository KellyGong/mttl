import math
from dataclasses import dataclass
from typing import List, Union

import bitsandbytes as bnb
import numpy as np
import torch
from torch import nn

from mttl.logging import debug_once, warn_once
from mttl.models.modifiers.base import Modifier, ModifierConfig, reft_forward


@dataclass
class ReFTConfig(ModifierConfig):
    rank: int = 4
    BOS_ID: int = 50256
    reft_prefix: int = 7
    reft_suffix: int = 7

@Modifier.register("reft", config_cls=ReFTConfig)
class ReFT(Modifier):
    def __init__(
        self,
        config: ReFTConfig,
        layer: nn.Module,
        **kwargs,
    ):
        super().__init__()

        if type(layer) not in [nn.Linear, bnb.nn.Linear8bitLt]:
            raise ValueError("LoRA can only be applied to torch.nn.Linear layers.")

        # assign self variables
        self.config = config
        self.rank = config.rank
        self.in_features = layer.in_features
        self.out_features = layer.out_features
        self.training_steps = 0.0
        self.forward_fn = None
        self.layer = layer

        if hasattr(layer, "weight"):
            self.weight = layer.weight

        if hasattr(layer, "bias"):
            self.bias = layer.bias

        self.create_for_layer(layer)
        self.reset_parameters()

        self._enabled = True

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):
        """Override state dict for this adapter to avoid saving layer weights."""
        state_dict = super().state_dict(
            *args, destination=destination, prefix=prefix, keep_vars=keep_vars
        )
        return {n: v for n, v in state_dict.items() if "lora" in n}

    def load_lora_weights(self, state_dict):
        self.lora_a.data.copy_(state_dict["lora_a"])
        self.lora_b.data.copy_(state_dict["lora_b"])

    def create_for_layer(self, layer):
        self.lora_a = nn.Parameter(
            torch.empty(layer.out_features, self.rank, device=layer.weight.device),
        )
        self.lora_b = nn.Parameter(
            torch.empty(self.rank, layer.out_features, device=layer.weight.device),
        )

    def forward(self, input, **kwargs):
        output = self.layer(input)

        # try:
        if input.shape[1] > 1:
            _, _, mask = kwargs['masks']
            output = reft_forward(output, mask, self.lora_a, self.lora_b)
        
        # except:
        #     pass

        # input_lora = output.to(self.lora_a.dtype)
        # adapter_out = (
        #     torch.matmul(torch.matmul(input_lora, self.lora_a), self.lora_b)
        # )
        return output

    @classmethod
    def parallel_linear_forward(cls, input, loras):
        if any([lora.merged_with_layer for lora in loras]):
            raise ValueError("Cannot parallelize merged loras.")
        if len(set([lora.layer for lora in loras])) > 1:
            raise ValueError("Cannot parallelize loras applied to different layers.")

        if len(loras) not in [1, input.shape[0]]:
            raise ValueError("Needed either 1 lora or as many batch examples.")

        # (batch, in_features, rank)
        lora_a = torch.stack([lora.lora_a for lora in loras], dim=0)
        # (batch, rank, out_features)
        lora_b = torch.stack([lora.lora_b for lora in loras], dim=0)

        # (batch,)
        scaling = torch.cat(
            [torch.FloatTensor([lora.scaling]) for lora in loras], dim=0
        ).to(device=lora_a.device, dtype=lora_a.dtype)

        # (n_examples, seq_len, out_features)
        layer_out = loras[0].layer(input)
        input_lora = input.to(loras[0].lora_a.dtype)
        input_lora = loras[0].dropout_layer(input_lora)

        if lora_a.size(0) == 1:
            lora_a, lora_b = lora_a.squeeze(0), lora_b.squeeze(0)
            adapter_out = torch.einsum("bsi,ir->bsr", (input_lora, lora_a))
            adapter_out = (
                torch.einsum("bsr,ro->bso", (adapter_out, lora_b))
                * scaling[:, None, None]
            )
        else:
            adapter_out = (
                torch.bmm(torch.bmm(input_lora, lora_a), lora_b)
                * scaling[:, None, None]
            )

        return layer_out + adapter_out.to(dtype=input.dtype)

    def reset_parameters(self):
        gain = nn.init.calculate_gain(nonlinearity="leaky_relu", param=math.sqrt(5))
        std = gain / math.sqrt(self.in_features)
        with torch.no_grad():
            self.lora_a.uniform_(-std, std)

        # ensure that initially, adding the adapter does not change the output
        torch.nn.init.zeros_(self.lora_b)