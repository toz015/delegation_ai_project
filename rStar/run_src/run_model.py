#!/usr/bin/env python3
"""
Flexible model runner with minimal required parameters.
"""

import os
import sys
from argparse import Namespace

sys.path.insert(0, os.getcwd())
from common.arguments import post_process_args
from run_src import do_generate


def run_model(dataset_name, hf_token, answer_sheets_dir, run_outputs_dir, start_idx, end_idx, **kwargs):
    """Run model with minimal required parameters."""
    
    # Default values
    defaults = {
        'model_ckpt': 'Qwen/Qwen2.5-7B-Instruct',
        'api': 'vllm',
        'temperature': 0.8,
        'top_k': 40,
        'top_p': 0.95,
        'max_tokens': 256,
        'seed': 42,
        'max_model_len': 32768,
        'gpu_memory_utilization': 0.35,
        'disable_a5': False,
        'num_rollouts': 16,
        'max_depth_allowed': 5,
        'num_subquestions': 2,
        'num_votes': 1,
        'disable_a1': False,
        'max_nodes_a1_a3': 5,
        'max_nodes_others': 1,
        'tensor_parallel_size': 1,
        'half_precision': True,
        'verbose': False
    }
    
    # Update defaults with provided kwargs
    defaults.update(kwargs)
    
    # Auto-generate note
    model_name = defaults['model_ckpt'].split('/')[-1]
    reasoning_status = "without_rephrasing" if defaults['disable_a5'] else "with_rephrasing"
    note = f"rStar_{dataset_name}_{model_name}_{reasoning_status}_{start_idx}_{end_idx}"
    
    # Auto-determine test filename
    test_json_filename = "test_all" if dataset_name == "STG" else "test"
    
    # Configure arguments
    args = Namespace()
    
    # Required parameters
    args.dataset_name = dataset_name
    args.hf_token = hf_token
    args.answer_sheets_dir = answer_sheets_dir
    args.run_outputs_dir = run_outputs_dir
    args.start_idx = start_idx
    args.end_idx = end_idx
    
    # Model configuration
    args.model_ckpt = defaults['model_ckpt']
    args.note = note
    args.test_json_filename = test_json_filename
    args.disable_a5 = defaults['disable_a5']
    
    # API & Generation settings
    args.api = defaults['api']
    args.temperature = defaults['temperature']
    args.top_k = defaults['top_k']
    args.top_p = defaults['top_p']
    args.max_tokens = defaults['max_tokens']
    args.seed = defaults['seed']
    
    # vLLM Memory Settings
    args.max_model_len = defaults['max_model_len']
    args.gpu_memory_utilization = defaults['gpu_memory_utilization']
    
    # MCTS settings
    args.num_rollouts = defaults['num_rollouts']
    args.max_depth_allowed = defaults['max_depth_allowed']
    args.num_a1_steps = None
    args.num_subquestions = defaults['num_subquestions']
    args.num_votes = defaults['num_votes']
    args.disable_a1 = defaults['disable_a1']
    args.mcts_discount_factor = 1.0
    args.mcts_exploration_weight = 2.0
    args.mcts_weight_scheduler = "const"
    args.mcts_num_last_votes = 16
    
    # Node limits
    args.max_nodes_a1_a3 = defaults['max_nodes_a1_a3']
    args.max_nodes_others = defaults['max_nodes_others']
    
    # Paths
    args.data_root = "data"
    args.prompts_root = "prompts"
    args.run_outputs_root = args.run_outputs_dir
    args.eval_outputs_root = args.run_outputs_dir
    
    # Prompt templates
    args.decompose_template_path = os.path.join(args.prompts_root, dataset_name, "decompose", "decompose_template.json")
    args.decompose_prompt_path = os.path.join(args.prompts_root, dataset_name, "decompose", "decompose_prompt.txt")
    args.decompose_prompt_rephrased_path = os.path.join(args.prompts_root, dataset_name, "decompose", "decompose_prompt_rephrased.txt")
    args.fewshot_cot_prompt_path = os.path.join(args.prompts_root, dataset_name, "fewshot_cot", "fewshot_cot_prompt.txt")
    args.fewshot_cot_config_path = os.path.join(args.prompts_root, dataset_name, "fewshot_cot", "fewshot_cot_config.json")
    args.fewshot_ost_prompt_path = os.path.join(args.prompts_root, dataset_name, "fewshot_ost", "fewshot_ost_prompt.txt")
    args.fewshot_ost_config_path = os.path.join(args.prompts_root, dataset_name, "fewshot_ost", "fewshot_ost_config.json")
    args.rephrasing_prompt_template_path = os.path.join(args.prompts_root, dataset_name, "rephrasing_prompt_template.txt")
    args.fewshot_cot_prompt_rephrased_path = args.fewshot_cot_prompt_path
    args.fewshot_ost_prompt_rephrased_path = args.fewshot_ost_prompt_path
    
    # Precision / Parallelism
    args.model_parallel = False
    args.tensor_parallel_size = defaults['tensor_parallel_size']
    args.half_precision = defaults['half_precision']
    args.verbose = defaults['verbose']
    
    # Flags
    args.modify_prompts_for_rephrasing = False
    args.enable_potential_score = False
    args.save_tree = False
    
    # Finalize and run
    print("🔧 Processing arguments...")
    args = post_process_args(args)
    print("✅ Configuration complete!")
    print(f"📊 Processing {args.end_idx - args.start_idx} {dataset_name} problems (questions {args.start_idx}-{args.end_idx-1})")
    print(f"🎯 Model: {args.model_ckpt}")
    print(f"🔧 API: {args.api}")
    print(f"🔄 Reasoning path: A5 (rephrasing) {'DISABLED' if defaults['disable_a5'] else 'ENABLED'}")
    print(f"📁 Output directory: {args.answer_sheets_dir}")
    print(f"📚 Dataset: {dataset_name}")
    
    do_generate.main(args)
    print("✅ Processing completed!")


# Convenience functions
def run_stg_qwen(hf_token, start_idx=0, end_idx=100, **kwargs):
    """Run STG with Qwen model"""
    return run_model(
        dataset_name="STG",
        hf_token=hf_token,
        answer_sheets_dir="outputs/answer_sheets_qwen_stg",
        run_outputs_dir="outputs/run_outputs_qwen_stg",
        start_idx=start_idx,
        end_idx=end_idx,
        **kwargs
    )


def run_gsm8k_qwen(hf_token, start_idx=0, end_idx=100, **kwargs):
    """Run GSM8K with Qwen model"""
    return run_model(
        dataset_name="GSM8K",
        hf_token=hf_token,
        answer_sheets_dir="outputs/answer_sheets_qwen_gsm8k",
        run_outputs_dir="outputs/run_outputs_qwen_gsm8k",
        start_idx=start_idx,
        end_idx=end_idx,
        **kwargs
    )


def run_math_qwen(hf_token, start_idx=0, end_idx=100, **kwargs):
    """Run MATH with Qwen model"""
    return run_model(
        dataset_name="MATH",
        hf_token=hf_token,
        answer_sheets_dir="outputs/answer_sheets_qwen_math",
        run_outputs_dir="outputs/run_outputs_qwen_math",
        start_idx=start_idx,
        end_idx=end_idx,
        **kwargs
    )


def run_stg_mistral(hf_token, start_idx=0, end_idx=100, **kwargs):
    """Run STG with Mistral model"""
    return run_model(
        dataset_name="STG",
        hf_token=hf_token,
        answer_sheets_dir="outputs/answer_sheets_mistral_stg",
        run_outputs_dir="outputs/run_outputs_mistral_stg",
        start_idx=start_idx,
        end_idx=end_idx,
        model_ckpt="mistralai/Mistral-7B-Instruct-v0.2",
        max_model_len=32768,
        **kwargs
    )


if __name__ == '__main__':
    print("📝 Usage examples:")
    print("1. run_stg_qwen('your_token', start_idx=0, end_idx=50)")
    print("2. run_gsm8k_qwen('your_token', start_idx=0, end_idx=100)")
    print("3. run_math_qwen('your_token', start_idx=0, end_idx=50)")
    print("4. run_stg_mistral('your_token', start_idx=0, end_idx=50)")
    print("5. run_model(dataset_name='STG', hf_token='your_token', ...)")
