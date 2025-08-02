#!/usr/bin/env python3
"""
Simple usage example showing how to load and use the RL-trained model.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


def generate_response(model, tokenizer, prompt, max_new_tokens=30):
    """Generate a response using the model."""
    inputs = tokenizer(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode only the new tokens (response)
    response = tokenizer.decode(
        outputs[0][len(inputs["input_ids"][0]):], 
        skip_special_tokens=True
    ).strip()
    
    return response


def main():
    print("🤖 RL-Trained Language Model Demo")
    print("=" * 40)
    
    # Load the RL-trained model
    print("📦 Loading RL-trained model...")
    try:
        model = AutoModelForCausalLM.from_pretrained('./rl_trained_model')
        tokenizer = AutoTokenizer.from_pretrained('./rl_trained_model')
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("   Make sure you've run actual_rl_demo.py first to train and save the model.")
        return
    
    # Interactive demo
    print("\n💬 Interactive Demo (type 'quit' to exit)")
    print("Enter a prompt and see how the RL-trained model responds:")
    print("-" * 40)
    
    while True:
        try:
            prompt = input("\nPrompt: ").strip()
            
            if prompt.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not prompt:
                continue
            
            print("🤔 Generating response...")
            response = generate_response(model, tokenizer, prompt)
            print(f"🤖 Response: {response}")
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
