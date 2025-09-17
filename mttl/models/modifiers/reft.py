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

        if input.shape[1] > 1:
            _, _, mask = kwargs['masks']
            output = reft_forward(output, mask, self.lora_a, self.lora_b)
        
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


class ReFTView(ReFT):
    """
    Avoid initializing parameters, the parameters are just a view
    on a bunch of other LoRAs parameters stacked together.
    """

    def __init__(self, config, layer, lora_a, lora_b, **kwargs):
        super().__init__(config, layer)
        self.lora_a = lora_a
        self.lora_b = lora_b

    def create_for_layer(self, layer):
        pass

    def reset_parameters(self):
        pass


@dataclass
class SkilledReFTConfig(ReFTConfig):
    n_skills: int = 1
    n_splits: int = 1


@Modifier.register("skilled_reft", config_cls=SkilledReFTConfig)
class SkilledReFT(ReFT):
    def __init__(
        self,
        config: SkilledReFTConfig,
        layer: nn.Module,
        **kwargs,
    ):
        self.n_splits = config.n_splits
        self.n_skills = config.n_skills
        super().__init__(config, layer)

    def __len__(self):
        return self.n_skills

    def get_skill_weights(self, skill_index):
        if skill_index >= self.n_skills:
            raise ValueError(f"Skill index {skill_index} out of bounds.")

        return {
            "lora_a": self.lora_a[skill_index].unsqueeze(0).clone().detach().cpu(),
            "lora_b": self.lora_b[skill_index].unsqueeze(0).clone().detach().cpu(),
        }

    def set_skill(self, lora, skill_index):
        """Copy the weights of the given lora to the given skill index."""
        if skill_index >= self.lora_a.data.shape[0]:
            raise ValueError(f"Skill index {skill_index} out of bounds.")

        self.lora_a.data[skill_index] = lora.lora_a.data.reshape(
            1, self.n_splits, self.in_features // self.n_splits, self.rank
        ).to(device=self.lora_a.device, dtype=self.lora_a.dtype)

        self.lora_b.data[skill_index] = lora.lora_b.data.reshape(
            1, self.rank, self.n_splits, self.out_features // self.n_splits
        ).to(device=self.lora_a.device, dtype=self.lora_a.dtype)

    def add_skill(self, lora) -> None:
        """Adds a skill to the skilled lora by copying the weights of the given lora."""
        self.lora_a.data = torch.cat(
            [
                self.lora_a.data,
                torch.zeros(1, *self.lora_a.data.shape[1:]).to(
                    device=self.lora_a.device, dtype=self.lora_a.dtype
                ),
            ]
        )
        self.lora_b.data = torch.cat(
            [
                self.lora_b.data,
                torch.zeros(1, *self.lora_b.data.shape[1:]).to(
                    device=self.lora_b.device, dtype=self.lora_b.dtype
                ),
            ]
        )

        self.set_skill(lora, self.n_skills)
        self.n_skills += 1

    def create_for_layer(self, layer):
        self.lora_a = nn.Parameter(
            torch.empty(
                self.n_skills,
                self.n_splits,
                layer.in_features // self.n_splits,
                self.rank,
            ).to(device=self.weight.device)
        )
        self.lora_b = nn.Parameter(
            torch.empty(
                self.n_skills,
                self.rank,
                self.n_splits,
                layer.out_features // self.n_splits,
            ).to(device=self.weight.device)
        )

    def forward(self, input, weights):
        layer_out = self.layer(input)

        if not self.enabled:
            return layer_out

        input_lora = input.to(self.lora_a.dtype)

        bs = input.size(0)
        if weights.ndim == 1:
            wrm_steps = 0
            if self.training_steps < wrm_steps:
                A = self.lora_a[torch.zeros_like(weights).long()]
                B = self.lora_b[torch.zeros_like(weights).long()]
            else:
                if self.training_steps == wrm_steps:
                    self.lora_a.data.copy_(
                        self.lora_a.data[:1].repeat(self.n_skills, 1, 1, 1)
                    )
                    self.lora_b.data.copy_(
                        self.lora_b.data[:1].repeat(self.n_skills, 1, 1, 1)
                    )
                A = self.lora_a[weights.long(), :, :, :]
                B = self.lora_b[weights.long(), :, :, :]

        # Standard polytropon routing : (batch_size, dim_in, dim_out)
        elif weights.ndim == 3:
            weights = weights.to(self.lora_a.dtype)
            A = torch.einsum("bqs,sqdr->bqdr", (weights, self.lora_a))
            B = torch.einsum("bqs,srqd->brqd", (weights, self.lora_b))

        A = A.reshape(bs, self.in_features, self.rank)
        B = B.reshape(bs, self.rank, self.out_features)

        # FIXME: layer_out with mask
        adapter_out = layer_out.bmm(A).bmm(B)

        return layer_out + adapter_out.to(input.dtype)

    def to_loras(self):
        """
        Create a list of loras from a skilled lora
        """
        if self.n_splits > 1:
            raise ValueError("Cannot convert a skilled lora with n_splits > 1.")

        loras = []
        for i in range(self.n_skills):
            # squeeze n_splits if any
            lora = ReFTView(
                self.config,
                self.layer,
                self.lora_a[i].squeeze(),
                self.lora_b[i].squeeze(),
            )
            loras.append(lora)
        return loras

    @classmethod
    def parallel_linear_weighted_forward(
        cls,
        input: torch.Tensor,
        skilled_loras: List["SkilledReFTView"],
        weights: torch.Tensor,
        dim_names: List[str],
        merge_after: bool = False,
    ):
        """
        Executes multiple skilled loras in parallel, weights are stored in `weights`.

        We handle different scenarios here, situations in which each example in the batch
        need to be processed by a different combination of skills,
              --> skills     --> weights
        ex1 : [[a, d, f]     [[0.1, 0.2, 0.7]
        ex2 :  [c, g, h]]     [0.3, 0.4, 0.3]]

        This also handles the case in which the same skilled lora is applied to multiple examples,
        in this case, we broadcast the same combination to all the examples in the batch,
              --> skills      --> weights
        *   : [[a, d, f]]     [[0.1, 0.2, 0.7]]

        It also handles another case, in which we have a single shared skilled lora applied with different weights
        depending on the example,
              --> skills      --> weights
        *   : [[a, d, f]]     [[0.1, 0.2, 0.7],
                               [0.3, 0.4, 0.3]]

        We handle all these scenarios at once, by creating a weights tensor of size ["batch", "skills", "splits", "experts"]

        dim_names specifies the names of the dimensions currently in the weights tensor, e.g. ["batch", "experts"],
        we unsqueeze the remaining dimensions.
        """
        if len(set([lora.layer for lora in skilled_loras])) > 1:
            raise ValueError("Cannot parallelize loras applied to different layers.")

        if len(dim_names) != weights.ndim:
            raise ValueError("Not all dimensions are present in the weights tensor.")

        device = skilled_loras[0].lora_a.device
        n_skills = skilled_loras[0].lora_a.shape[0]
        assert np.all(skl.n_skills == n_skills for skl in skilled_loras)

        if n_skills == 1:
            # For Phatgoose, we have a single skill, but we still need a selector
            debug_once(
                f"You are using Skilled LoRA with only one skill. Make sure this is needed"
            )

        num_skilled_loras = len(skilled_loras)

        if num_skilled_loras == 1:
            skilled_loras_a = skilled_loras[0].lora_a.unsqueeze(0)
            skilled_loras_b = skilled_loras[0].lora_b.unsqueeze(0)
        else:
            skilled_loras_a = torch.stack(
                [lora.lora_a for lora in skilled_loras], dim=0
            )
            skilled_loras_b = torch.stack(
                [lora.lora_b for lora in skilled_loras], dim=0
            )

        expected_dims = ["batch", "sequence", "splits", "experts"]
        for i, dim in enumerate(expected_dims):
            if dim not in dim_names:
                weights = weights.unsqueeze(i)
        weights = weights.to(dtype=skilled_loras[0].lora_a.dtype)

        # (n_examples, seq_len, out_features)
        layer_out = skilled_loras[0].layer(input)

        input_lora = layer_out.to(skilled_loras[0].lora_a.dtype)

        # (batch, dimension)
        if input_lora.ndim == 2:
            input_lora = input_lora.unsqueeze(1)

        # b = batch
        # l = sequence
        # q = splits
        # e = experts
        if merge_after:
            partial_out = torch.einsum("bld,beqdr->bleqr", input_lora, skilled_loras_a)
            adapter_out = torch.einsum(
                "bleqr,berqd,blqe->blqd", partial_out, skilled_loras_b, weights
            )
            adapter_out = adapter_out.flatten(2, 3)
        else:
            A = torch.einsum("blqe,beqdr->blqdr", (weights, skilled_loras_a))
            B = torch.einsum("blqe,berqd->blrqd", (weights, skilled_loras_b))
            batch_size, sequence_length, rank, n_splits, d_split = B.shape

            # flatten the "splits" (q) dimension
            A, B = A.flatten(2, 3), B.flatten(3, 4)

            partial_out = torch.einsum("bld,bldr->blr", (input_lora, A))
            adapter_out = torch.einsum("blr,blrd->bld", (partial_out, B))

        # squeeze again sequence dimension ("l") if needed
        if layer_out.ndim == 2:
            adapter_out = adapter_out.squeeze(1)

        # adapter out is float32

        # FIXME: Mask
        return layer_out + adapter_out.to(dtype=input.dtype)


class SkilledReFTView(SkilledReFT):
    """
    Avoid initializing parameters, the parameters are just a view
    on a bunch of other LoRAs parameters stacked together.
    """

    def __init__(self, config, layer, lora_a, lora_b):
        super().__init__(config, layer)
        self.lora_a = lora_a
        self.lora_b = lora_b

    def create_for_layer(self, layer):
        pass

    def reset_parameters(self):
        pass

    @classmethod
    def from_loras(cls, loras):
        """
        Create a skilled lora from a list of loras
        """
        if len(set([lora.layer for lora in loras])) > 1:
            raise ValueError("Cannot create a SkilledLora from different loras.")

        config = SkilledReFTConfig(
            rank=loras[0].config.rank,
            n_skills=len(loras),
            n_splits=1,
        )

        skilled_lora = cls(
            config,
            loras[0].layer,
            lora_a=torch.stack([lora.lora_a for lora in loras], dim=0).unsqueeze(1),
            lora_b=torch.stack([lora.lora_b for lora in loras], dim=0).unsqueeze(2),
        )
        return skilled_lora