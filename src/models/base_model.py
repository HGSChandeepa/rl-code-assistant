import torch
from transformers import (
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer
)

class BaseModelTrainer:
    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def train(self, dataset):
        model = AutoModelForCausalLM.from_pretrained(
            self.config['model']['name'],
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map=self.config['model']['device_map']
        )
        
        training_args = TrainingArguments(
            output_dir=self.config['training']['base_model']['output_dir'],
            num_train_epochs=self.config['training']['base_model']['num_epochs'],
            per_device_train_batch_size=self.config['training']['base_model']['batch_size'],
            gradient_accumulation_steps=self.config['training']['base_model']['gradient_accumulation'],
            learning_rate=self.config['training']['base_model']['learning_rate'],
            weight_decay=0.01,
            save_strategy="epoch",
            logging_steps=100,
            fp16=torch.cuda.is_available(),
            report_to="none",
        )
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset["train"],
        )
        
        trainer.train()
        model.save_pretrained(self.config['training']['base_model']['output_dir'])
        return model