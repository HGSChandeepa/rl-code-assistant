import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import argparse
from transformers import AutoModelForCausalLM
from src import CodeDataLoader, Evaluator

def evaluate_model(model_path, config, dataset):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map=config['model']['device_map']
    )
    
    evaluator = Evaluator(config, model, dataset.tokenizer)
    results = evaluator.evaluate(dataset["test"])
    
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    args = parser.parse_args()
    
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    data_loader = CodeDataLoader(config)
    dataset = data_loader.load_and_tokenize()
    
    results = evaluate_model(args.model, config, data_loader)
    
    print(f"\n=== Results for {args.model} ===")
    print(f"BLEU Score: {results['bleu']:.4f}")
    print(f"Token Accuracy: {results['token_accuracy']:.4f}")
    print("\nSample predictions:")
    for i, pred in enumerate(results['sample_predictions'], 1):
        print(f"\n{i}. {pred[:100]}...")

if __name__ == "__main__":
    main()