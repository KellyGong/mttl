import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time
import os
import gc
from mttl.arguments import EvaluationConfig, ExpertConfig
from mttl.datamodule.base import get_datamodule
from mttl.evaluators.base import EvaluatorRunner, setup_evaluators
from mttl.evaluators.rouge_evaluator import RougeEvaluator
from mttl.logging import TableLogger, logger, setup_logging
from mttl.models.containers.selectors.base import Selector, SelectorConfig
from mttl.models.expert_model import (
    ExpertModel,
    ExpertModelConfig,
    MultiExpertModel,
    MultiExpertModelConfig,
)
from mttl.models.library.expert_library import ExpertLibrary
from projects.modular_llm.eval_library import fetch_prototypes


# 环境变量设置：禁用CUDA 10.x/11.x 的缓存，以获得更精确的显存测量
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:False'

def get_gpu_memory_usage(device):
    """
    获取当前显存占用（以GB为单位）。
    """
    if torch.cuda.is_available() and device.type == 'cuda':
        return torch.cuda.memory_allocated(device) / (1024 ** 3)
    return 0

def test_inference_performance(model_name: str, batch_size: int, input_length: int, model=None, start_memory=None):
    """
    测试指定模型在不同batch size和输入长度下的推理性能。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用的设备: {device}")

    try:
        # 清除缓存
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            gc.collect()

        # 加载 tokenizer
        print("正在加载 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # 加载模型
        print("正在加载模型...")
        # 记录加载模型前的显存
        if not model:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16, # 使用bfloat16以节省显存并加速
                device_map="auto" # 自动将模型分发到可用的设备上
            )
            model.eval()
        
        # 记录加载模型后的显存
        model_memory = get_gpu_memory_usage(device) - start_memory
        print(f"模型加载完成，模型占用的显存: {model_memory:.2f} GB")

        # 准备输入数据
        print(f"\n开始测试: batch_size={batch_size}, input_length={input_length}")
        dummy_input = "a" * input_length
        inputs = tokenizer([dummy_input] * batch_size, return_tensors="pt", padding=True).to(device)
        
        # 记录输入数据后的显存
        max_memory_before_gen = get_gpu_memory_usage(device)
        
        # 预热模型，避免首次运行的开销影响结果
        print("正在进行模型预热...")
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=1, pad_token_id=tokenizer.eos_token_id)
            
        print("预热完成。")

        # 记录开始生成前的时间和显存
        start_time = time.time()
        
        # 记录推理过程中的最大显存占用
        torch.cuda.reset_peak_memory_stats(device)
        
        # 生成第一个token
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=1, pad_token_id=tokenizer.eos_token_id)
            
        first_token_time = time.time() - start_time
        print(f"生成第一个 token 的时间: {first_token_time:.4f} 秒")
        
        # 记录后续token生成时间
        subsequent_tokens_times = []
        num_tokens_to_generate = 1024 # 测试后续1024个token的平均时间
        
        # 准备输入，使用上一步的输出作为新的输入
        new_inputs = {'input_ids': outputs, 'attention_mask': inputs['attention_mask']}
        
        print(f"正在测试后续 {num_tokens_to_generate} 个 token...")
        
        # for _ in range(num_tokens_to_generate):
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=num_tokens_to_generate, pad_token_id=tokenizer.eos_token_id)
        subsequent_tokens_times.append(time.time() - start_time)
        new_inputs = {'input_ids': outputs, 'attention_mask': new_inputs['attention_mask']}

        avg_subsequent_token_time = sum(subsequent_tokens_times) / num_tokens_to_generate
        print(f"后续每个 token 的平均生成时间: {avg_subsequent_token_time:.4f} 秒")
        
        # 获取最大显存占用
        max_memory_usage = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"推理过程中占用的最大显存: {max_memory_usage:.2f} GB")

    except Exception as e:
        print(f"发生错误: {e}")


def load_MultiExpertModel(args):
    library = ExpertLibrary.get_expert_library(
        repo_id=args.library_id,
        token=args.remote_token,
        exclude_selection=None,
        destination_id=args.destination_library_id,
        selection=args.expert_selection,
    )
    an_expert = library[next(iter(library.keys()))]
    base_model = an_expert.expert_info.expert_model
    if base_model is None:
        base_model = an_expert.expert_info.model
    train_cfg = ExpertConfig.from_dict(an_expert.training_config)
    loading_kwargs = {
        "device_map": args.device_map,
        "precision": args.precision,
    }

    from mttl.models.containers.selectors import (
            ArrowSelectorConfig,
            AverageActivationSelectorConfig,
            PhatgooseSelectorConfig,
        )

    if args.merge_or_route == "phatgoose":
        selector_config = PhatgooseSelectorConfig.from_training_config(args)
    elif args.merge_or_route == "arrow":
        selector_config = ArrowSelectorConfig.from_training_config(args)
    elif args.merge_or_route == "avg_act":
        selector_config = AverageActivationSelectorConfig.from_training_config(args)
    
    if not selector_config.selector_data_id:
            selector_config.selector_data_id = fetch_prototypes(args, library)

    model = MultiExpertModel.from_pretrained_library(
        library,
        selector_config=selector_config,
        **loading_kwargs,
    )

    return model

if __name__ == "__main__":
    # MODEL_NAME = "mistralai/Mistral-7B-v0.1"  
    MODEL_NAME = "microsoft/phi-2"
    BATCH_SIZE = 8
    INPUT_LENGTH = 2048

    args = EvaluationConfig.parse()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    start_memory = get_gpu_memory_usage(device)

    model = load_MultiExpertModel(args)

    # model = None

    test_inference_performance(MODEL_NAME, BATCH_SIZE, INPUT_LENGTH, model, start_memory)