from datasets import load_dataset
from transformers import AutoTokenizer

class CodeDataLoader:
    def __init__(self, config):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config['model']['name'])
        self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def load_and_tokenize(self):
        print("Loading code dataset...")
        dataset = load_dataset(
            self.config['data']['dataset_name'], 
            self.config['data']['subset'], 
            split=f"train[:{self.config['data']['max_samples']}]"
        )
        
        tokenized = dataset.map(
            self._tokenize_function, 
            batched=True, 
            remove_columns=dataset.column_names
        )
        tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])
        return tokenized.train_test_split(test_size=self.config['data']['test_size'])
    
    def _tokenize_function(self, examples):
        code = [ex["whole_func_string"] for ex in examples]
        return self.tokenizer(
            code,
            truncation=True,
            max_length=self.config['model']['max_length'],
            padding="max_length",
            return_tensors="pt"
        )