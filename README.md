# LLM Reinforcement Learning Fine-tuning Project

This project demonstrates extending a basic language model demo with **actual reinforcement learning fine-tuning** that updates model weights and saves the improved model.

## 🚀 Overview

The project shows how to:
- Extend toy_llm_demo.py with real RL fine-tuning
- Use REINFORCE algorithm to actually update model weights
- Save and load RL-trained models
- Evaluate and compare model performance before and after training

## 📁 Project Structure

```
my-llm-project/
├── toy_llm_demo.py          # Original masked language model demo
├── actual_rl_demo.py        # ⭐ Main RL fine-tuning implementation  
├── test_saved_model.py      # Test script to verify saved model
├── demo_usage.py            # Interactive demo for trained model
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── rl_env/                 # Virtual environment
├── rl_trained_model/       # Saved RL-trained model
└── original_model/         # Saved original model for comparison
```

## 🛠️ Setup

1. **Create and activate virtual environment:**
   ```bash
   python3 -m venv rl_env
   source rl_env/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install torch transformers datasets accelerate protobuf
   ```

## 🎯 Quick Start

### Run RL Fine-tuning

Train the model using reinforcement learning:

```bash
source rl_env/bin/activate
python actual_rl_demo.py
```

This will:
- Load GPT-2 model and train it using REINFORCE algorithm
- Actually update model weights through gradient-based RL
- Save the improved model to `./rl_trained_model/`

### Test the Trained Model

Verify the saved model works and performs better:

```bash
python test_saved_model.py
```

### Interactive Demo

Try the trained model interactively:

```bash
python demo_usage.py
```
- Model comparison tools

## 🧠 Key Concepts

### 1. Reward Model
The reward model evaluates text quality based on:
- **Length**: Prefers moderate length (15-25 words)
- **Sentiment**: Favors positive/constructive content
- **Complexity**: Rewards diverse vocabulary

### 2. PPO Training
Uses Proximal Policy Optimization to:
- Generate text from prompts
- Evaluate quality with reward model
- Update model parameters to maximize rewards
- Maintain stability with KL divergence constraints

### 3. Evaluation
Comprehensive evaluation includes:
- Generation quality metrics
- Before/after model comparison
- Reward model validation
- Automated reporting

## 📊 Example Output

```
🚀 Simple RL Fine-tuning Demo
==================================================
Episode 1: Average reward = 0.45
Episode 5: Average reward = 0.62
Episode 10: Average reward = 0.78

Examples after episode 10:
Prompt: The future of technology is
Response: bright and full of innovative solutions that will help improve our daily lives
Reward: 0.85

✅ Training completed!
```

## 🔧 Configuration

### Quick Demo Settings
```python
model_name = "gpt2"
max_length = 50
num_episodes = 20
batch_size = 4
```

### Full Demo Settings
Use `config.py` to customize:
- Model selection (GPT-2, DistilGPT-2, etc.)
- Training hyperparameters
- Reward model parameters
- Evaluation settings

Available presets:
- `quick_demo`: Fast training (20 episodes)
- `full_training`: Complete training (500 episodes)
- `memory_efficient`: Low memory usage

## 📈 Monitoring Training

### TensorBoard
View training progress in real-time:
```bash
tensorboard --logdir ./rl_outputs/logs
```

### Weights & Biases (Optional)
Configure wandb in `config.py`:
```python
log_with = "wandb"
wandb_project = "rl-finetune-demo"
```

## 🧪 Advanced Usage

### Custom Reward Functions
Modify the reward model in `rl_finetune_demo.py`:

```python
def custom_reward_function(texts):
    rewards = []
    for text in texts:
        # Your custom logic here
        reward = calculate_your_metric(text)
        rewards.append(reward)
    return rewards
```

### Custom Datasets
Use `dataset_utils.py` to create custom training data:

```python
from dataset_utils import create_training_dataset

# Create dataset with custom prompts
custom_prompts = ["Your custom prompt 1", "Your custom prompt 2"]
dataset = Dataset.from_dict({"query": custom_prompts})
```

## 📋 Troubleshooting

### Memory Issues
- Use `memory_efficient` preset in config
- Reduce batch size and sequence length
- Consider using DistilGPT-2 instead of GPT-2

### Slow Training
- Reduce number of episodes for testing
- Use smaller models (DistilGPT-2)
- Adjust batch size and PPO epochs

### CUDA Errors
- Ensure PyTorch CUDA version matches your GPU
- Check GPU memory usage
- Try CPU-only training for small models

## 📚 Learning Resources

### RLHF Background
- [Hugging Face RLHF Blog](https://huggingface.co/blog/rlhf)
- [TRL Documentation](https://huggingface.co/docs/trl)
- [PPO Paper](https://arxiv.org/abs/1707.06347)

### Code Examples
- [TRL Examples](https://github.com/huggingface/trl/tree/main/examples)
- [PPO Training Scripts](https://github.com/huggingface/trl/tree/main/examples/scripts)

## 🤝 Contributing

Feel free to extend this demo with:
- Additional reward model components
- New evaluation metrics
- Different RL algorithms
- Advanced training techniques

## 📄 License

This project is for educational purposes. Model weights and training data should respect their original licenses.

## 🆘 Support

If you encounter issues:
1. Check the troubleshooting section above
2. Review the TRL documentation
3. Ensure all dependencies are correctly installed
4. Try the simple demo first before the full implementation

---

**Happy RL Fine-tuning! 🎉**
