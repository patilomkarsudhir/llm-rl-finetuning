#!/usr/bin/env python3
"""
ACTUALLY WORKING RL Fine-tuning Demo

This version truly updates the model weights using reinforcement learning.
Uses a simplified but real RL approach.
"""

import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import Dataset
import logging
from copy import deepcopy

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def simple_reward_function(texts):
    """Reward function that prefers good responses."""
    rewards = []
    positive_words = {"good", "great", "help", "better", "success", "learn", "improve", "effective", "valuable", "important"}
    
    for text in texts:
        reward = 0.0
        words = text.lower().split()
        word_count = len(words)
        
        # Length reward (15-25 words optimal)
        if 15 <= word_count <= 25:
            reward += 1.0
        elif 10 <= word_count < 15 or 25 < word_count <= 30:
            reward += 0.5
        
        # Positive sentiment
        positive_count = sum(1 for word in words if word in positive_words)
        reward += min(positive_count * 0.3, 1.0)
        
        # Uniqueness (avoid repetition)
        if word_count > 0:
            uniqueness = len(set(words)) / word_count
            reward += uniqueness * 0.5
            
        rewards.append(reward)
    
    return rewards


class SimpleRLTrainer:
    """Simple RL trainer that actually updates model weights."""
    
    def __init__(self, model, tokenizer, learning_rate=1e-5):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        
    def train_step(self, prompts, responses, rewards):
        """Perform one RL training step."""
        self.model.train()
        
        # Convert rewards to advantages (simple version)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        advantages = rewards - rewards.mean()  # Center rewards
        
        total_loss = 0.0
        
        for prompt, response, advantage in zip(prompts, responses, advantages):
            # Encode full sequence
            full_text = prompt + " " + response
            inputs = self.tokenizer.encode(full_text, return_tensors="pt")
            prompt_length = len(self.tokenizer.encode(prompt))
            
            # Get model logits
            with torch.set_grad_enabled(True):
                outputs = self.model(inputs)
                logits = outputs.logits
                
                # Focus on the response part (not the prompt)
                response_logits = logits[0, prompt_length-1:-1]  # Shift for next token prediction
                response_targets = inputs[0, prompt_length:]
                
                # Calculate log probabilities
                log_probs = F.log_softmax(response_logits, dim=-1)
                selected_log_probs = log_probs.gather(1, response_targets.unsqueeze(1)).squeeze(1)
                
                # Policy gradient loss: -log_prob * advantage
                loss = -(selected_log_probs * advantage).mean()
                total_loss += loss.item()
                
                # Backward pass
                loss.backward()
        
        # Update parameters
        self.optimizer.step()
        self.optimizer.zero_grad()
        
        return total_loss / len(prompts)


def generate_response(model, tokenizer, prompt, max_new_tokens=20):
    """Generate a response to a prompt."""
    inputs = tokenizer.encode(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)
    return response.strip()


def evaluate_model(model, tokenizer, test_prompts):
    """Evaluate model on test prompts."""
    total_reward = 0.0
    results = []
    
    for prompt in test_prompts:
        response = generate_response(model, tokenizer, prompt)
        full_text = prompt + " " + response
        reward = simple_reward_function([full_text])[0]
        total_reward += reward
        results.append({
            "prompt": prompt,
            "response": response,
            "reward": reward
        })
    
    return total_reward / len(test_prompts), results


def main():
    """Run ACTUAL RL fine-tuning that updates model weights."""
    
    print("🚀 REAL RL Fine-tuning Demo (Actually Updates Model!)")
    print("=" * 60)
    
    # Configuration
    model_name = "gpt2"
    num_episodes = 15
    batch_size = 4
    
    # Load model and tokenizer
    logger.info("Loading models...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    # Create a copy for comparison
    original_model = deepcopy(model)
    
    # Training prompts
    train_prompts = [
        "The future of technology is",
        "Learning new skills helps",
        "The best way to solve problems is",
        "Innovation happens when",
        "Science helps us understand"
    ]
    
    # Test prompts (different from training)
    test_prompts = [
        "The key to success is",
        "Technology improves lives by", 
        "Education empowers people to"
    ]
    
    # Initialize RL trainer
    rl_trainer = SimpleRLTrainer(model, tokenizer, learning_rate=1e-5)
    
    print(f"\n📊 Baseline Performance (Before RL Training):")
    baseline_avg, baseline_results = evaluate_model(original_model, tokenizer, test_prompts)
    for result in baseline_results:
        print(f"  {result['prompt'][:30]}... → Reward: {result['reward']:.3f}")
    print(f"  Average Baseline Reward: {baseline_avg:.3f}")
    
    print(f"\n🔄 Starting RL Training for {num_episodes} episodes...")
    
    # Training loop
    for episode in range(num_episodes):
        # Generate responses for training prompts
        prompts_batch = []
        responses_batch = []
        rewards_batch = []
        
        for prompt in train_prompts:
            response = generate_response(model, tokenizer, prompt)
            full_text = prompt + " " + response
            reward = simple_reward_function([full_text])[0]
            
            prompts_batch.append(prompt)
            responses_batch.append(response)
            rewards_batch.append(reward)
        
        # Perform RL update
        loss = rl_trainer.train_step(prompts_batch, responses_batch, rewards_batch)
        avg_reward = np.mean(rewards_batch)
        
        logger.info(f"Episode {episode + 1}: Avg Reward = {avg_reward:.3f}, Loss = {loss:.4f}")
        
        # Show examples every few episodes
        if (episode + 1) % 5 == 0:
            print(f"\n  Episode {episode + 1} Example:")
            print(f"    Prompt: {prompts_batch[0]}")
            print(f"    Response: {responses_batch[0]}")
            print(f"    Reward: {rewards_batch[0]:.3f}")
    
    print(f"\n✅ RL Training Completed!")
    
    # Final evaluation
    print(f"\n📈 Final Performance (After RL Training):")
    final_avg, final_results = evaluate_model(model, tokenizer, test_prompts)
    for result in final_results:
        print(f"  {result['prompt'][:30]}... → Reward: {result['reward']:.3f}")
    print(f"  Average Final Reward: {final_avg:.3f}")
    
    # Show improvement
    improvement = final_avg - baseline_avg
    print(f"\n🎯 Results:")
    print(f"  Baseline Average: {baseline_avg:.3f}")
    print(f"  Final Average:    {final_avg:.3f}")
    print(f"  Improvement:      {improvement:+.3f} ({improvement/baseline_avg*100:+.1f}%)")
    
    if improvement > 0:
        print(f"  ✅ Model successfully improved through RL!")
    else:
        print(f"  ⚠️  Model performance didn't improve (may need more training)")
    
    # Verify model weights actually changed
    original_param = list(original_model.parameters())[0]
    updated_param = list(model.parameters())[0]
    param_diff = torch.norm(original_param - updated_param).item()
    
    print(f"\n🔍 Weight Change Verification:")
    print(f"  Parameter difference norm: {param_diff:.6f}")
    if param_diff > 1e-6:
        print(f"  ✅ Model weights were actually updated!")
    else:
        print(f"  ⚠️  Model weights barely changed (very small updates)")
    
    # Save the RL-trained model
    output_dir = "./rl_trained_model"
    print(f"\n💾 Saving RL-trained model to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"  ✅ Model and tokenizer saved!")
    
    # Also save the original model for comparison
    original_output_dir = "./original_model"
    print(f"  💾 Saving original model to {original_output_dir} for comparison...")
    original_model.save_pretrained(original_output_dir)
    print(f"  ✅ Original model saved!")
    
    print(f"\n🎉 Demo completed! The model was ACTUALLY fine-tuned using RL and SAVED!")


if __name__ == "__main__":
    main()
