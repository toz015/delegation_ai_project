#!/usr/bin/env python3
"""
Extract LLM answers using discriminator logic
This script uses the same logic as do_discriminate.py to extract answers and confidence scores
"""

import os
import json
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Any

# Add current directory to Python path
sys.path.insert(0, os.getcwd())

from common.utils import read_json
from eval_src.Evaluator import MATHEvaluator
from run_src.rstar_utils import concat_solution_trace


class Candidate:
    def __init__(
        self,
        solution_trace,
        final_step,
        final_answer,
        id,
        freq=1,
        trace_reward=1.0,
    ):
        self.solution_trace = solution_trace
        self.final_step = final_step
        self.final_answer = final_answer
        self.id = id
        self.freq = freq
        self.trace_reward = trace_reward


def group_candidates_by_answer(candidates: list[Candidate], evaluator, criteria="freq"):
    """Return answer2candidates, answer2confidence, answer2cnt."""
    answer2candidates = {}
    answer2confidence = defaultdict(float)
    answer2cnt = defaultdict(int)

    for c in candidates:
        has_existed = False
        for existing_answer in answer2candidates.keys():
            if evaluator.check_answers_equiv(c.final_answer, existing_answer):
                has_existed = True
                answer2candidates[str(existing_answer)].extend([c] * c.freq)
                answer2confidence[str(existing_answer)] += c.trace_reward if criteria == "reward" else c.freq
                answer2cnt[str(existing_answer)] += c.freq
                break

        if not has_existed:
            if str(c.final_answer) in answer2candidates:
                answer2candidates[str(c.final_answer)].extend([c] * c.freq)
            else:
                answer2candidates[str(c.final_answer)] = [c] * c.freq
            answer2confidence[str(c.final_answer)] += c.trace_reward if criteria == "reward" else c.freq
            answer2cnt[str(c.final_answer)] += c.freq

    # Normalize confidence scores
    candidates_count = sum([candidate.freq for candidate in candidates])
    for ans in answer2confidence.keys():
        answer2confidence[ans] /= candidates_count

    return answer2candidates, answer2confidence, answer2cnt


def extract_first_answer_from_generator(output_dir: str, question_range: tuple) -> Dict[int, Dict[str, Any]]:
    """
    Extract the first answer from each question's traces for a generator.
    
    Args:
        output_dir: Path to the generator's output directory
        question_range: Tuple of (start_idx, end_idx)
    
    Returns:
        Dictionary mapping question index to first answer data
    """
    start_idx, end_idx = question_range
    results = {}
    
    # Find the answer sheets directory
    answer_sheets_dir = None
    for root, dirs, files in os.walk(output_dir):
        if "answer_sheets" in dirs:
            answer_sheets_dir = os.path.join(root, "answer_sheets")
            break
    
    if not answer_sheets_dir or not os.path.exists(answer_sheets_dir):
        print(f"⚠️  No answer_sheets directory found in {output_dir}")
        return results
    
    print(f"📁 Processing {answer_sheets_dir}")
    
    # Initialize evaluator
    evaluator = MATHEvaluator()
    
    # Process each question in the range
    for question_idx in range(start_idx, end_idx):
        question_file = os.path.join(answer_sheets_dir, f"Question {question_idx:04d} - Answer.json")
        
        if not os.path.exists(question_file):
            print(f"⚠️  Question {question_idx} file not found: {question_file}")
            continue
        
        try:
            # Read the answer file
            answer_data = read_json(question_file)
            golden_answer = answer_data.get("gold_answer")
            
            # Find the corresponding trace files
            final_solutions_file = os.path.join(answer_sheets_dir, f"Question {question_idx:04d} - Final Solutions.json")
            rollout_solutions_file = os.path.join(answer_sheets_dir, f"Question {question_idx:04d} - Rollout Solutions.json")
            
            trace_data = []
            if os.path.exists(final_solutions_file):
                trace_data.extend(read_json(final_solutions_file))
            if os.path.exists(rollout_solutions_file):
                trace_data.extend(read_json(rollout_solutions_file))
            
            if not trace_data:
                print(f"⚠️  No trace data found for question {question_idx}")
                continue
            
            # Get the first answer from the first trace
            first_answer = None
            first_trace = trace_data[0] if trace_data else None
            
            if first_trace:
                trace = first_trace["trace"] if "trace" in first_trace else first_trace
                solution_trace, final_step, _, reward = concat_solution_trace(trace)
                first_answer = evaluator.extract_answer_from_model_completion(final_step)
            
            # Store results
            results[question_idx] = {
                "first_answer": first_answer,
                "golden_answer": golden_answer,
                "total_traces": len(trace_data),
                "has_answer": first_answer is not None
            }
            
            status = "✅" if first_answer else "❌"
            print(f"{status} Question {question_idx}: First answer = {first_answer}, Golden = {golden_answer}")
            
        except Exception as e:
            print(f"❌ Error processing question {question_idx}: {e}")
            continue
    
    return results


def calculate_individual_accuracy(results: Dict[int, Dict[str, Any]]) -> Dict[str, float]:
    """
    Calculate accuracy for a single generator.
    
    Args:
        results: Results dictionary from extract_first_answer_from_generator
        
    Returns:
        Dictionary with accuracy metrics
    """
    total_questions = len(results)
    questions_with_answer = sum(1 for q_data in results.values() if q_data.get('has_answer'))
    
    # Count correct answers (exact match with golden answer)
    correct_answers = 0
    valid_comparisons = 0
    
    for q_data in results.values():
        first_answer = q_data.get('first_answer')
        golden_answer = q_data.get('golden_answer')
        
        if first_answer is not None and golden_answer is not None:
            valid_comparisons += 1
            # Try to compare as numbers if possible, otherwise as strings
            try:
                if float(first_answer) == float(golden_answer):
                    correct_answers += 1
            except (ValueError, TypeError):
                if str(first_answer).strip() == str(golden_answer).strip():
                    correct_answers += 1
    
    # Calculate metrics
    answer_coverage = questions_with_answer / total_questions if total_questions > 0 else 0
    accuracy = correct_answers / valid_comparisons if valid_comparisons > 0 else 0
    # Only count questions where we have valid answers for overall accuracy
    overall_accuracy = correct_answers / questions_with_answer if questions_with_answer > 0 else 0
    
    return {
        "total_questions": total_questions,
        "questions_with_answer": questions_with_answer,
        "valid_comparisons": valid_comparisons,
        "correct_answers": correct_answers,
        "answer_coverage": answer_coverage,
        "accuracy": accuracy,
        "overall_accuracy": overall_accuracy
    }


def calculate_majority_vote_accuracy(all_results: Dict[str, Dict[int, Dict[str, Any]]]) -> Dict[str, float]:
    """
    Calculate majority vote accuracy across all generators.
    
    Args:
        all_results: Dictionary mapping generator names to their results
        
    Returns:
        Dictionary with majority vote accuracy metrics
    """
    # Get all question indices that exist across all generators
    all_question_indices = set()
    for generator_results in all_results.values():
        all_question_indices.update(generator_results.keys())
    
    total_questions = len(all_question_indices)
    majority_correct = 0
    valid_majority_votes = 0
    
    for question_idx in all_question_indices:
        # Collect answers from all generators for this question
        generator_answers = {}
        golden_answer = None
        
        for generator_name, results in all_results.items():
            if question_idx in results:
                q_data = results[question_idx]
                answer = q_data.get('first_answer')
                golden_answer = q_data.get('golden_answer')  # Should be the same for all generators
                
                if answer is not None:
                    generator_answers[generator_name] = answer
        
        if len(generator_answers) > 0 and golden_answer is not None:
            valid_majority_votes += 1
            
            # Count votes for each answer
            answer_votes = Counter(generator_answers.values())
            
            # Get the majority answer (most common answer)
            if answer_votes:
                majority_answer = answer_votes.most_common(1)[0][0]
                
                # Check if majority answer is correct
                try:
                    if float(majority_answer) == float(golden_answer):
                        majority_correct += 1
                except (ValueError, TypeError):
                    if str(majority_answer).strip() == str(golden_answer).strip():
                        majority_correct += 1
    
    majority_accuracy = majority_correct / valid_majority_votes if valid_majority_votes > 0 else 0
    # Only count questions where we have valid majority votes for overall accuracy
    overall_majority_accuracy = majority_correct / valid_majority_votes if valid_majority_votes > 0 else 0
    
    return {
        "total_questions": total_questions,
        "valid_majority_votes": valid_majority_votes,
        "majority_correct": majority_correct,
        "majority_accuracy": majority_accuracy,
        "overall_majority_accuracy": overall_majority_accuracy
    }


def main():
    """Main function to extract first answers from all generators and calculate accuracies."""
    print("🚀 Starting First Answer Extraction...")
    
    # Define the LLM generators and their output directories
    llm_generators = {
        "Zephyr_7b_beta": "outputs/organized/MATH/Zephyr-7B-Beta",
        "Phi3_mini_4k": "outputs/organized/MATH/Phi-3-mini-4k-instruct",
        "Mistral_7B_instruct": "outputs/organized/MATH/Mistral-7B-Instruct-v0.2"
    }
    
    question_range = (0, 500)
    
    # Extract first answers from each generator
    all_results = {}
    individual_accuracies = {}
    
    for llm_name, output_dir in llm_generators.items():
        print(f"\n{'='*60}")
        print(f"Processing {llm_name}")
        print(f"{'='*60}")
        
        if not os.path.exists(output_dir):
            print(f"⚠️  Output directory not found: {output_dir}")
            continue
        
        results = extract_first_answer_from_generator(output_dir, question_range)
        all_results[llm_name] = results
        
        # Calculate individual accuracy
        accuracy_metrics = calculate_individual_accuracy(results)
        individual_accuracies[llm_name] = accuracy_metrics
        
        print(f"✅ Extracted {len(results)} questions from {llm_name}")
        print(f"📊 {llm_name} Accuracy: {accuracy_metrics['correct_answers']}/{accuracy_metrics['questions_with_answer']} valid answers ({accuracy_metrics['overall_accuracy']:.1%})")
    
    # Calculate majority vote accuracy
    majority_accuracy = calculate_majority_vote_accuracy(all_results)
    
    # Create output data structure
    output_data = {
        "metadata": {
            "llm_generators": list(llm_generators.keys()),
            "question_range": question_range,
            "extraction_method": "first_answer_only",
            "timestamp": "2025-01-09"
        },
        "results": all_results,
        "individual_accuracies": individual_accuracies,
        "majority_vote_accuracy": majority_accuracy
    }
    
    # Save results
    output_filename = f"first_answers_accuracy_{question_range[0]}_{question_range[1]-1}.json"
    with open(output_filename, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n🎉 Extraction complete! Results saved to {output_filename}")
    
    # Print final accuracy summary
    print(f"\n{'='*80}")
    print("FINAL ACCURACY SUMMARY")
    print(f"{'='*80}")
    
    print("\n📊 Individual Generator Accuracies:")
    for llm_name, metrics in individual_accuracies.items():
        print(f"  {llm_name:20} | {metrics['correct_answers']:3}/{metrics['questions_with_answer']:3} valid | {metrics['overall_accuracy']:6.1%}")
    
    print(f"\n🗳️  Majority Vote Accuracy:")
    print(f"  Majority Vote      | {majority_accuracy['majority_correct']:3}/{majority_accuracy['valid_majority_votes']:3} valid | {majority_accuracy['overall_majority_accuracy']:6.1%}")
    
    print(f"\n📈 Accuracy Improvement:")
    if individual_accuracies:
        best_individual = max(individual_accuracies.values(), key=lambda x: x['overall_accuracy'])
        improvement = majority_accuracy['overall_majority_accuracy'] - best_individual['overall_accuracy']
        print(f"  Majority Vote vs Best Individual: {improvement:+.1%} improvement")
    else:
        print(f"  No individual generators processed successfully")


if __name__ == "__main__":
    main() 