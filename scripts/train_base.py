import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from src import CodeDataLoader, BaseModelTrainer

def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Load data
    data_loader = CodeDataLoader(config)
    dataset = data_loader.load_and_tokenize()
    
    # Train base model
    trainer = BaseModelTrainer(config, data_loader.tokenizer)
    model = trainer.train(dataset)
    
    print(f"Base model saved to {config['training']['base_model']['output_dir']}")

if __name__ == "__main__":
    main()