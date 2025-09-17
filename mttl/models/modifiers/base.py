import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Iterable, Union, Optional, Tuple, List
from transformers.modeling_outputs import CausalLMOutputWithPast

import types
from functools import partial

from torch import nn
import torch

from mttl.logging import logger
from mttl.registrable import Registrable
from mttl.serializable import AutoSerializable, Serializable
from mttl.utils import deprecated


class Modifier(nn.Module, Registrable):
    # default modifier
    default = "lora"

    def __init__(self):
        super().__init__()

    @property
    def layer_name(self):
        if not hasattr(self, "__layer_name__"):
            raise ValueError(
                "Layer name not set, dependency injection not done properly?"
            )

        return self.__layer_name__

    @classmethod
    def modify_transformer(cls, transformer, config):
        return modify_with_adapter(transformer, config, cls)


class MergeableModifierMixin(ABC):
    @abstractmethod
    def merge_with_layer(self):
        pass


@dataclass
class ModifierConfig(Serializable):
    modify_modules: str = ".*"
    modify_layers: str = (
        None  # this is depriciated but still kept for backward compatibility
    )
    tie_params: str = None

    @property
    def modifier_name(self):
        return Modifier.get_name_by_config_class(type(self))

    @classmethod
    def from_training_config(
        cls, training_config: Union["Args", "ModifierConfig"]
    ) -> Union["ModifierConfig", None]:
        """Build modifier config from the training config.

        Returns None if no modifier is set.
        """
        from mttl.arguments import create_config_class_from_args

        if isinstance(training_config, ModifierConfig):
            # nothing to do here
            return training_config

        if cls.__name__ == "ModifierConfig":
            if training_config.model_modifier is None:
                return None

            if training_config.model_modifier not in Modifier.registered_names():
                raise ValueError(
                    f"Model modifier '{training_config.model_modifier}' not found, has it been registered?"
                )

            config_klass = Modifier.get_config_class_by_name(
                training_config.model_modifier
            )
        else:
            config_klass = cls
        return create_config_class_from_args(config_klass, training_config)


class AutoModifierConfig(AutoSerializable):
    @classmethod
    @deprecated(
        message="The config appears to be a legacy config and will be discontinued in the next release."
    )
    def fromdict_legacy(cls, data) -> "ModifierConfig":
        modifier_name = data.pop("__model_modifier__")
        config_cls: ModifierConfig = Modifier.get_config_class_by_name(modifier_name)
        return config_cls.fromdict(data)

    @classmethod
    def fromdict(cls, data: Dict) -> "ModifierConfig":
        try:
            return AutoSerializable.fromdict(data)
        except ValueError:
            return cls.fromdict_legacy(data)


def get_target_2_source_param_mapping(
    named_params: Iterable, tie_params, expand_if_targets_are_missing=False
) -> Dict[str, str]:
    """
    Create a dict for parameter tying: target param -> source param
    Assumes:
        - that "tie_params" is a regex that matches the parameters that need to be tied.
        - matched parameters will be tied within a common parent module.

    Constraints:
        - tie_params should match the parameter and not the module, e.g. it should be "q_proj.lora_a|k_proj.lora_a" and not "q_proj|k_proj".

    Example for Llama like model:
        - if tie_params = "q_proj.*\\.lora_a|k_proj.*\\.lora_a|v_proj.*\\.lora_a", lora_a will be tied across q_proj, k_proj, and v_proj within the same parent (attn_module).
        - if tie_params = ".*lora_a.*", nothing will be tied because lora_a is not within the same parent module.

    Args:
        param_names: Iterable of tuples (param_name, any)
        tie_params: regex that matches the parameters that need to be tied within the same parent.
        expand_if_targets_are_missing: bool, if True, will add missing targets to target_2_source_param at first match without checking if targets are also in named_params. Should be used when name_params only contains the sources.

    """
    valid_tie_names = [p for p, _ in named_params]
    target_2_source_param = {}  # target param -> source param
    if tie_params:
        source_2_parameter = {}
        for p_name in valid_tie_names:
            match = re.search(tie_params, p_name)
            if match:
                matched_option = match.group()
                parent = p_name.split(matched_option)[0]
                # assert (
                #     f"{parent}{matched_option}" in valid_tie_names
                # ), "tie_params should match the parameter and not the module, e.g. it should be 'q_proj.lora_a|k_proj.lora_a' and not 'q_proj|k_proj', revise your tie_params argument."
                if parent in source_2_parameter:
                    if not expand_if_targets_are_missing:
                        target_2_source_param[p_name] = source_2_parameter[parent]
                    assert p_name in target_2_source_param
                else:
                    source_2_parameter[parent] = p_name

                    if expand_if_targets_are_missing:
                        # we end up here because we are adding missing targets to target_2_source_param (probably called from expert.py)
                        # we need to remove all regex specific syntax from the tie_params
                        params_to_add = (
                            tie_params.replace("\\", "").replace(".*", "").split("|")
                        )
                        for p in params_to_add:
                            if p not in p_name:
                                target_2_source_param[f"{parent}{p}"] = p_name

    return target_2_source_param


def get_parameter_object(transformer, p_name_query):
    """
    Given a model and a parameter name, returns the parameter object.
    """
    for m_name, module in dict(transformer.named_modules()).items():
        for p_name, param in dict(module.named_parameters(recurse=False)).items():
            if f"{m_name}.{p_name}" == p_name_query:
                return getattr(module, p_name)


def tie_params(transformer, config, target_2_source_param):
    """
    Given a dict for parameter tying: target param -> source param, ties the parameters.
    """
    if len(target_2_source_param) > 0:
        for m_name, module in dict(transformer.named_modules()).items():
            for p_name, param in dict(module.named_parameters(recurse=False)).items():
                if f"{m_name}.{p_name}" in target_2_source_param:
                    logger.info(
                        f"Tying {m_name}.{p_name} to {target_2_source_param[f'{m_name}.{p_name}']}..."
                    )
                    # m_name is the common parent module,
                    # but to keep it more general we retrieve the module by parameter name again
                    p_source = get_parameter_object(
                        transformer, target_2_source_param[f"{m_name}.{p_name}"]
                    )

                    setattr(module, p_name, p_source)
                    assert getattr(module, p_name) is p_source
        assert len(transformer.state_dict().keys()) > len(
            list(transformer.named_parameters())
        ), "Some parameters are not tied."


def modify_with_adapter(transformer, config, adapter_klass):
    for m_name, module in dict(transformer.named_modules()).items():
        if re.fullmatch(config.modify_modules, m_name):
            for c_name, layer in dict(module.named_children()).items():
                if re.fullmatch(config.modify_layers, c_name):
                    logger.info(f"Patching {m_name}.{c_name}...")

                    setattr(
                        module,
                        c_name,
                        adapter_klass(config, layer),
                    )

    target_2_source_param = get_target_2_source_param_mapping(
        transformer.named_parameters(), config.tie_params
    )

    tie_params(transformer, config, target_2_source_param)


    if config.modifier_name == "reft":
        _patch_spft_forward(transformer, config)
        _patch_spft_generate(transformer, config)

    return transformer


def _patch_spft_forward(model: nn.Module, config) -> None:
    _unpatched_forward = model.forward
    from .reft import ReFT, SkilledReFT
    from ..containers.lora_containers import LoRAExpertContainer

    def _patched_forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
        **loss_kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        masks = None
        # if type(input_ids) is dict and attention_mask is None:
        #     assert "input_ids" in input_ids and "attention_mask" in input_ids, "input_ids and attention_mask must be provided in a dictionary."
        #     attention_mask = input_ids["attention_mask"]
        #     input_ids = input_ids["input_ids"]

        if labels is not None:
            masks = torch.zeros_like(input_ids, dtype=torch.bool)
                
            is_ctx = (labels == -100)  # shape (B, S)
            
            # cumprod can be replaced with cumsum if needed
            # left_lengths = is_ctx.cumsum(dim=1)
            left_lengths = is_ctx.cumprod(dim=1).sum(dim=1)
            min_left = left_lengths.min().item()
            bos_indices = torch.zeros(input_ids.shape[0], dtype=torch.long, device=input_ids.device)
            # bos_indices = (input_ids == config.BOS_ID).nonzero(as_tuple=True)[1]
            
            punc_ids = None
            # if config.reft_punc:
            #     punc_ids = get_punc_index(tokenizer, input_ids, left_lengths)
            #* Right Bounds
            right_lengths = is_ctx.flip(dims=[1]).cumprod(dim=1).sum(dim=1).min().item()
            min_right = labels.shape[-1] - right_lengths if right_lengths > 0 else labels.shape[-1]
            # min_right = labels.shape[-1]
        
            # Tokens Orders: [...., min_left, output tokens, min_right, ...]
            masks[..., min_left :min_right] = True
            
            reft_index = compose_reft_index(bos_indices, left_lengths - 1, config.reft_prefix, config.reft_suffix, punc_ids)
            
            reft_index[reft_index < 0] = 0
            
            masks = (masks, min_left, reft_index) #* For easy slicing.

        else:
            bos_indices = torch.zeros(input_ids.shape[0], dtype=torch.long, device=input_ids.device)

            is_ctx = (labels != config.BOS_ID)
            end_indices = is_ctx.cumprod(dim=1).sum(dim=1)
            # end_indices = torch.tensor([input_ids.shape[1] - 1 for _ in range(input_ids.shape[0])]).to(bos_indices.device)

            punc_ids = None
            # if config.reft_punc:
            #     punc_ids = get_punc_index(tokenizer, input_ids, end_indices)
            
            reft_index = compose_reft_index(bos_indices, end_indices - 1, config.reft_prefix, config.reft_suffix, punc_ids)
            reft_index[reft_index < 0] = 0
            masks = (None, None, reft_index)

        for module in self.model.modules():
            if isinstance(module, ReFT) or isinstance(module, LoRAExpertContainer):
                module.forward = partial(module.forward, masks=masks)

        return _unpatched_forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            num_logits_to_keep=num_logits_to_keep,
            **loss_kwargs,
        )

    model.forward = types.MethodType(_patched_forward, model)


def _patch_spft_generate(model: nn.Module, config) -> None:
    _unpatched_generate = model.generate
    from .reft import ReFT, SkilledReFT
    from ..containers.lora_containers import LoRAExpertContainer

    def _patched_generate(
        self,
        input_ids: None,
        **kwargs
    ):  
        # masks = None

        bos_indices = torch.zeros(input_ids.shape[0], dtype=torch.long, device=input_ids.device)
        
        is_ctx = (input_ids != kwargs['pad_token_id'])
        end_indices = is_ctx.cumprod(dim=1).sum(dim=1)
            
        reft_index = compose_reft_index(bos_indices, end_indices - 1)
        reft_index[reft_index < 0] = 0
        reft_index[reft_index > input_ids.shape[1] - 1] = input_ids.shape[1] - 1
        masks = (None, None, reft_index)

        for module in self.model.modules():
            if isinstance(module, ReFT) or isinstance(module, LoRAExpertContainer):
                module.forward = partial(module.forward, masks=masks)

        return _unpatched_generate(
            input_ids=input_ids, **kwargs
        )

    model.generate = types.MethodType(_patched_generate, model)


def compose_reft_index(bos: torch.Tensor, eos:torch.Tensor, prefix_num: int = 7, suffix_num: int = 7, punc_ids: Optional[list[list]] = None) -> torch.Tensor:
    """Compose the reft index from the beginning and end indices."""
    
    device = bos.device

    if punc_ids is None:
        reft_index = torch.cat([indice_gen(bos, prefix_num, True),
                                indice_gen(eos, suffix_num, False)], dim=-1)
    
    # Minimum suffix and prefix number is 2, the maximum depend on the punc ids

    else:
        reft_index = []
        all_num = prefix_num + suffix_num
        bos, eos = bos.tolist(), eos.tolist()
        for i in range(len(bos)):
            bos_i, eos_i, punc_id = bos[i], eos[i], punc_ids[i]
            reft_index_i = []
            if len(punc_id) > all_num - 4:
                random_punc = random.sample(punc_id, all_num - 4)
            else:
                random_punc = punc_id

            bos_index, eos_index = [], []
            while True:
                if bos_i not in random_punc:
                    bos_index.append(bos_i)
                bos_i += 1
                if len(bos_index) == (all_num - len(random_punc) + 1) // 2:
                    break
            
            while True:
                if eos_i not in random_punc:
                    eos_index.append(eos_i)
                eos_i -= 1
                if len(eos_index) == all_num - len(random_punc) - len(bos_index):
                    break

            reft_index_i = bos_index + random_punc + eos_index
            reft_index.append(reft_index_i)

    return torch.tensor(reft_index).to(device)


def indice_gen(begin_s: torch.Tensor, prefix: int, direction: bool = True) -> torch.Tensor:
    # begin_s include the first bos token position in each sequence
    offset = torch.arange(prefix, device=begin_s.device)

    if not direction:
        offset = offset - prefix
    
    return begin_s.unsqueeze(1) + offset

def reft_forward(x: torch.Tensor, index: torch.Tensor, lora_a: nn.Parameter, lora_b: nn.Parameter) -> torch.Tensor:
    """
    Reft forward pass.
    """

    index_s_indice = index.unsqueeze(-1).expand(-1, -1, x.shape[-1])

    index_input = torch.gather(x, 1, index_s_indice)

    reft_out = torch.matmul(torch.matmul(index_input, lora_a), lora_b)

    x = torch.scatter_add(x, 1, index_s_indice, reft_out)

    return x
