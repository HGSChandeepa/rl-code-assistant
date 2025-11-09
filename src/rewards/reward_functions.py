import ast

class CodeCompletionReward:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
    
    def __call__(self, prompt, completion, ground_truth=None):
        total_reward = 0.0
        
        # Reward 1: Syntax validity
        try:
            ast.parse(completion)
            total_reward += 2.0
        except:
            pass
        
        # Reward 2: Ground truth matching
        if ground_truth and ground_truth.strip():
            # Exact match
            if completion.strip() == ground_truth.strip():
                total_reward += 5.0
            
            # Token overlap
            pred_tokens = self.tokenizer.encode(completion)
            gt_tokens = self.tokenizer.encode(ground_truth)
            overlap = len(set(pred_tokens) & set(gt_tokens))
            total_reward += overlap * 0.1
        
        # Reward 3: Length penalty
        word_count = len(completion.split())
        total_reward -= abs(word_count - 10) * 0.01
        
        return total_reward