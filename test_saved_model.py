#!/usr/bin/env python3
"""
Test the RL-trained model that was saved.

This script loads and compares the original vs RL-trained models.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os


def simple_reward_function(texts):
    """Same reward function as used in training."""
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


def generate_and_score(model, tokenizer, prompt, num_samples=3):
    """Generate responses and return the best one."""
    best_response = ""
    best_reward = -1
    all_results = []
    
    for i in range(num_samples):
        inputs = tokenizer.encode(prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_new_tokens=20,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True).strip()
        full_text = prompt + " " + response
        reward = simple_reward_function([full_text])[0]
        
        all_results.append({"response": response, "reward": reward})
        
        if reward > best_reward:
            best_reward = reward
            best_response = response
    
    return best_response, best_reward, all_results


def main():
    """Test the saved RL-trained model."""
    
    print("🧪 Testing Saved RL-Trained Model")
    print("=" * 50)
    
    # Check if models exist
    rl_model_path = "./rl_trained_model"
    original_model_path = "./original_model"
    
    if not os.path.exists(rl_model_path):
        print(f"❌ RL-trained model not found at {rl_model_path}")
        print("   Run actual_rl_demo.py first to train and save the model.")
        return
    
    if not os.path.exists(original_model_path):
        print(f"⚠️  Original model not found at {original_model_path}")
        print("   Loading from HuggingFace instead...")
        original_model_path = "gpt2"
    
    # Load models
    print("📦 Loading models...")
    rl_tokenizer = AutoTokenizer.from_pretrained(rl_model_path)
    rl_model = AutoModelForCausalLM.from_pretrained(rl_model_path)
    
    # For original model, use the tokenizer from the RL model since they should be the same
    if os.path.exists(original_model_path) and original_model_path != "gpt2":
        original_model = AutoModelForCausalLM.from_pretrained(original_model_path)
        original_tokenizer = rl_tokenizer  # Use same tokenizer
    else:
        # Load fresh from HuggingFace
        original_model = AutoModelForCausalLM.from_pretrained("gpt2")
        original_tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if original_tokenizer.pad_token is None:
            original_tokenizer.pad_token = original_tokenizer.eos_token
    
    print("✅ Models loaded successfully!")
    
    # Test prompts
    test_prompts = [
        "The secret to happiness is",
        "Artificial intelligence will",
        "The most important skill is",
        "Future generations will",
        "Scientific research helps"
    ]
    
    print(f"\n🔬 Comparing Models on {len(test_prompts)} Test Prompts:")
    print("=" * 70)
    
    total_original_reward = 0
    total_rl_reward = 0
    
    for i, prompt in enumerate(test_prompts):
        print(f"\n📝 Prompt {i+1}: {prompt}")
        
        # Test original model
        orig_response, orig_reward, _ = generate_and_score(original_model, original_tokenizer, prompt)
        
        # Test RL-trained model
        rl_response, rl_reward, _ = generate_and_score(rl_model, rl_tokenizer, prompt)
        
        # Show results
        print(f"   Original:   {orig_response}")
        print(f"   Reward:     {orig_reward:.3f}")
        print(f"   RL-Trained: {rl_response}")
        print(f"   Reward:     {rl_reward:.3f}")
        
        improvement = rl_reward - orig_reward
        if improvement > 0:
            print(f"   📈 Improvement: +{improvement:.3f}")
        elif improvement < 0:
            print(f"   📉 Decline: {improvement:.3f}")
        else:
            print(f"   ➡️  No change")
        
        total_original_reward += orig_reward
        total_rl_reward += rl_reward
    
    # Summary
    avg_original = total_original_reward / len(test_prompts)
    avg_rl = total_rl_reward / len(test_prompts)
    overall_improvement = avg_rl - avg_original
    
    print(f"\n📊 Overall Results:")
    print(f"   Original Model Average:    {avg_original:.3f}")
    print(f"   RL-Trained Model Average:  {avg_rl:.3f}")
    print(f"   Overall Improvement:       {overall_improvement:+.3f} ({overall_improvement/avg_original*100:+.1f}%)")
    
    if overall_improvement > 0:
        print(f"   ✅ RL training was successful!")
    else:
        print(f"   ⚠️  RL training didn't improve average performance")
    
    # Model info
    print(f"\n📂 Model Locations:")
    print(f"   RL-Trained Model: {os.path.abspath(rl_model_path)}")
    if os.path.exists(original_model_path):
        print(f"   Original Model:   {os.path.abspath(original_model_path)}")
    
    print(f"\n💡 Usage:")
    print(f"   You can load the RL-trained model with:")
    print(f"   model = AutoModelForCausalLM.from_pretrained('{rl_model_path}')")
    print(f"   tokenizer = AutoTokenizer.from_pretrained('{rl_model_path}')")


if __name__ == "__main__":
    main()
