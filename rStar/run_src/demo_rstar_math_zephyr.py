#!/usr/bin/env python3
"""
Qwen2.5-7B-Instruct model configuration for MATH processing
- Uses Qwen2.5-7B-Instruct model
- Enables A5 (rephrasing) for enhanced reasoning
- Processes questions 0-300 (200 questions)
"""


from argparse import Namespace
import sys
import os
import math

# Add current directory to Python path
sys.path.insert(0, os.getcwd())

from common.arguments import post_process_args
from run_src import do_generate

# Configure arguments for MATH with alternative model
args = Namespace()
args.dataset_name = "MATH"

args.model_ckpt = "HuggingFaceH4/zephyr-7b-beta"

args.hf_token = os.getenv("HUGGINGFACE_HUB_TOKEN", None)
args.note = "rStar_MATH_Zephyr7B_beta"
args.test_json_filename = "test_all"

# API & Generation settings
args.api = "vllm"
args.temperature = 0.8
args.top_k = 40
args.top_p = 0.95
args.max_tokens = 256
args.seed = 42


args.max_model_len = 4096  # Keep 4096 - you have enough memory
args.gpu_memory_utilization = 0.85  # Increase to 85% for proper allocation
args.max_num_seqs = 128  # Reduce from default 256 to save memory


# MCTS settings
args.num_rollouts = 16
args.max_depth_allowed = 5
args.num_a1_steps = None
args.num_subquestions = 2
args.num_votes = 1
args.disable_a1 = False
# Mistral args.disable_a5 = False

args.disable_a5 = True
args.mcts_discount_factor = 1.0
args.mcts_exploration_weight = 2.0
args.mcts_weight_scheduler = "const"
args.mcts_num_last_votes = 16

# Node limits
args.max_nodes_a1_a3 = 5
args.max_nodes_others = 1

# ====== Paths ======
args.data_root = "data"
args.prompts_root = "prompts"
args.answer_sheets_dir = "outputs/answer_sheets_zephyr_math"
args.run_outputs_dir = "outputs/run_outputs_zephyr_math"
args.run_outputs_root = args.run_outputs_dir
args.eval_outputs_root = args.run_outputs_dir
args.start_idx = 342
#args.end_idx = 1318
args.end_idx = 500



# ====== Prompt templates ======
args.decompose_template_path = os.path.join(args.prompts_root, "MATH", "decompose", "decompose_template.json")
args.decompose_prompt_path = os.path.join(args.prompts_root, "MATH", "decompose", "decompose_prompt.txt")
args.decompose_prompt_rephrased_path = os.path.join(args.prompts_root, "MATH", "decompose", "decompose_prompt_rephrased.txt")
args.fewshot_cot_prompt_path = os.path.join(args.prompts_root, "MATH", "fewshot_cot", "fewshot_cot_prompt.txt")
args.fewshot_cot_config_path = os.path.join(args.prompts_root, "MATH", "fewshot_cot", "fewshot_cot_config.json")
args.fewshot_ost_prompt_path = os.path.join(args.prompts_root, "MATH", "fewshot_ost", "fewshot_ost_prompt.txt")
args.fewshot_ost_config_path = os.path.join(args.prompts_root, "MATH", "fewshot_ost", "fewshot_ost_config.json")
args.rephrasing_prompt_template_path = os.path.join(args.prompts_root, "MATH", "rephrasing_prompt_template.txt")
args.fewshot_cot_prompt_rephrased_path = args.fewshot_cot_prompt_path
args.fewshot_ost_prompt_rephrased_path = args.fewshot_ost_prompt_path

# ====== Precision / Parallelism ======
args.model_parallel = False
args.tensor_parallel_size = 1
args.half_precision = True
args.verbose = False

# ====== vLLM specific parameters ======
args.max_num_seqs = 256
args.max_model_len = None  # Will be auto-determined by vLLM_API
args.gpu_memory_utilization = None  # Will use default 0.9

# ====== Flags ======
args.modify_prompts_for_rephrasing = False
args.enable_potential_score = False
args.save_tree = False

# ====== Finalize and run ======
print("🔧 Processing arguments...")
args = post_process_args(args)
print("✅ Configuration complete!")
print(f"📊 Processing {args.end_idx - args.start_idx} MATH problems (questions {args.start_idx}-{args.end_idx-1})")
print(f"🎯 Model: {args.model_ckpt}")
print(f"🔧 API: {args.api}")
print(f"🔄 Reasoning path: A5 (rephrasing) ENABLED")
print(f"📁 Output directory: {args.answer_sheets_dir}")
print(f"⚡ Zephyr7B_beta CONFIGURATION:")
print(f"   • MCTS rollouts: {args.num_rollouts} (balanced speed/quality)")
print(f"   • Max depth: {args.max_depth_allowed}")
print(f"   • Node limits: {args.max_nodes_a1_a3}")
print(f"   • Exploration weight: {args.mcts_exploration_weight}")
print(f"   • Weight scheduler: {args.mcts_weight_scheduler}")
print(f"   • Rephrasing: ENABLED (enhanced reasoning)")
print(f"🚀 Processing: {args.end_idx - args.start_idx} questions ({args.start_idx}-{args.end_idx-1})")

# Run the generation with proper multiprocessing guard
if __name__ == '__main__':
    do_generate.main(args)
    print("✅ MATH Zephyr7B_beta processing completed!")
