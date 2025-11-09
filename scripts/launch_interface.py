import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import argparse
from transformers import AutoModelForCausalLM
from src import CodeDataLoader, create_interface

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, help="Path to model")
    args = parser.parse_args()
    
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    data_loader = CodeDataLoader(config)
    
    # Load model
    model_path = args.model or config['training']['ppo']['output_dir'] + "_epoch_2"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map=config['model']['device_map']
    )
    
    print(f"Launching interface with model: {model_path}")
    create_interface(model, data_loader.tokenizer, config)

if __name__ == "__main__":
    main()