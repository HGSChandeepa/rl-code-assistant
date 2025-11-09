import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import torch
from transformers import AutoModelForCausalLM
from src import CodeDataLoader, PPOCodeTrainer, CodeCompletionReward

def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Load data
    data_loader = CodeDataLoader(config)
    dataset = data_loader.load_and_tokenize()
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        config['training']['base_model']['output_dir'],
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map=config['model']['device_map']
    )
    
    # Setup PPO
    ppo_trainer = PPOCodeTrainer(config, base_model, data_loader.tokenizer, dataset)
    reward_fn = CodeCompletionReward(data_loader.tokenizer)
    
    # Train
    ppo_trainer.train(reward_fn, num_epochs=config['training']['ppo']['num_epochs'])
    
    print(f"PPO training completed. Models saved to {config['training']['ppo']['output_dir']}_epoch_*")

if __name__ == "__main__":
    main()