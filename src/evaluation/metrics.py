import torch
from transformers import pipeline
from tqdm import tqdm
import evaluate

class Evaluator:
    def __init__(self, config, model, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.model = model
        self.device = 0 if torch.cuda.is_available() else -1
        self.pipe = pipeline(
            "text-generation", 
            model=model, 
            tokenizer=tokenizer, 
            device=self.device
        )
        self.bleu = evaluate.load("bleu")
    
    def evaluate(self, dataset_split, num_samples=None):
        if num_samples is None:
            num_samples = self.config['evaluation']['num_samples']
        
        predictions, references = [], []
        
        for i in tqdm(range(min(num_samples, len(dataset_split))), desc="Evaluating"):
            sample = dataset_split[i]
            prompt = self.tokenizer.decode(
                sample["input_ids"][:50], 
                skip_special_tokens=True
            )
            
            # Generate completion
            with torch.no_grad():
                output = self.pipe(
                    prompt, 
                    max_new_tokens=self.config['evaluation']['max_new_tokens'],
                    do_sample=False
                )[0]["generated_text"]
                completion = output[len(prompt):]
            
            ground_truth = self.tokenizer.decode(
                sample["input_ids"][50:100], 
                skip_special_tokens=True
            )
            
            predictions.append(completion)
            references.append([ground_truth])
        
        # Compute BLEU
        bleu_score = self.bleu.compute(
            predictions=predictions, 
            references=references
        )
        
        # Token accuracy
        total_tokens, correct_tokens = 0, 0
        for pred, ref in zip(predictions, references):
            pred_tokens = self.tokenizer.encode(pred)
            ref_tokens = self.tokenizer.encode(ref[0])
            min_len = min(len(pred_tokens), len(ref_tokens))
            correct_tokens += sum(
                p == r for p, r in zip(pred_tokens[:min_len], ref_tokens[:min_len])
            )
            total_tokens += min_len
        
        token_acc = correct_tokens / total_tokens if total_tokens > 0 else 0
        
        return {
            "bleu": bleu_score["bleu"],
            "token_accuracy": token_acc,
            "sample_predictions": predictions[:3]
        }