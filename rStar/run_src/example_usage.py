#!/usr/bin/env python3
"""
Example usage of the flexible model runner.
"""

from run_model import run_model, run_stg_qwen, run_gsm8k_qwen, run_math_qwen, run_stg_mistral

# Your Hugging Face token (replace with your actual token)
HF_TOKEN = "your_hf_token_here"

def example_1_basic_usage():
    """Example 1: Basic usage with minimal parameters"""
    print("=== Example 1: Basic STG with Qwen ===")
    run_stg_qwen(
        hf_token=HF_TOKEN,
        start_idx=0,
        end_idx=10  # Process questions 0-9
    )

def example_2_custom_parameters():
    """Example 2: Custom parameters"""
    print("=== Example 2: Custom parameters ===")
    run_stg_qwen(
        hf_token=HF_TOKEN,
        start_idx=10,
        end_idx=20,
        disable_a5=True,  # Disable rephrasing
        temperature=0.7,  # Lower temperature
        num_rollouts=8,   # Fewer rollouts for speed
        max_tokens=512    # More tokens for longer answers
    )

def example_3_different_dataset():
    """Example 3: Different dataset"""
    print("=== Example 3: GSM8K dataset ===")
    run_gsm8k_qwen(
        hf_token=HF_TOKEN,
        start_idx=0,
        end_idx=50
    )

def example_4_different_model():
    """Example 4: Different model"""
    print("=== Example 4: Mistral model ===")
    run_stg_mistral(
        hf_token=HF_TOKEN,
        start_idx=0,
        end_idx=25
    )

def example_5_custom_run():
    """Example 5: Fully custom run"""
    print("=== Example 5: Custom run ===")
    run_model(
        dataset_name="MATH",
        hf_token=HF_TOKEN,
        answer_sheets_dir="outputs/custom_math_run",
        run_outputs_dir="outputs/custom_math_run",
        start_idx=0,
        end_idx=15,
        model_ckpt="Qwen/Qwen2.5-7B-Instruct",
        disable_a5=True,
        temperature=0.6,
        num_rollouts=12,
        max_depth_allowed=4
    )

def example_6_batch_runs():
    """Example 6: Batch runs for different question ranges"""
    print("=== Example 6: Batch runs ===")
    
    # Run multiple batches
    batches = [
        (0, 25),
        (25, 50),
        (50, 75),
        (75, 100)
    ]
    
    for start, end in batches:
        print(f"Processing questions {start}-{end-1}")
        run_stg_qwen(
            hf_token=HF_TOKEN,
            start_idx=start,
            end_idx=end,
            disable_a5=True  # Disable rephrasing for speed
        )

if __name__ == "__main__":
    print("🚀 Flexible Model Runner Examples")
    print("=" * 50)
    
    # Uncomment the example you want to run:
    
    # example_1_basic_usage()
    # example_2_custom_parameters()
    # example_3_different_dataset()
    # example_4_different_model()
    # example_5_custom_run()
    # example_6_batch_runs()
    
    print("\n📝 To run an example:")
    print("1. Replace 'your_hf_token_here' with your actual Hugging Face token")
    print("2. Uncomment the example function you want to run")
    print("3. Run: python3 example_usage.py")
    
    print("\n🔧 Quick usage:")
    print("from run_model import run_stg_qwen")
    print("run_stg_qwen('your_token', start_idx=0, end_idx=50)")





