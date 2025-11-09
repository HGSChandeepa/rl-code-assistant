import torch
from transformers import AutoModelForCausalLM
from trl import PPOTrainer, PPOConfig
from peft import LoraConfig

class PPOCodeTrainer:
    def __init__(self, config, base_model, tokenizer, dataset):
        self.config = config
        self.tokenizer = tokenizer
        
        peft_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=config['training']['ppo']['lora_r'],
            lora_alpha=config['training']['ppo']['lora_alpha'],
            lora_dropout=0.05,
            target_modules=["c_attn", "c_proj"]
        )
        
        ppo_config = PPOConfig(
            model_name="code_completion_ppo",
            learning_rate=config['training']['ppo']['learning_rate'],
            batch_size=config['training']['ppo']['batch_size'],
            mini_batch_size=config['training']['ppo']['mini_batch_size'],
            gradient_accumulation_steps=2,
            optimize_cuda_cache=True,
        )
        
        self.trainer = PPOTrainer(
            config=ppo_config,
            model=base_model,
            ref_model=None,
            tokenizer=tokenizer,
            dataset=dataset["train"],
            peft_config=peft_config,
        )
    
    def train(self, reward_fn, num_epochs=3):
        for epoch in range(num_epochs):
            print(f"\n=== PPO Epoch {epoch+1}/{num_epochs} ===")
            self._train_epoch(reward_fn, epoch)
            
            # Save checkpoint
            checkpoint_dir = f"{self.config['training']['ppo']['output_dir']}_epoch_{epoch}"
            self.trainer.save_model(checkpoint_dir)
    
    def _train_epoch(self, reward_fn, epoch):
        from tqdm import tqdm
        
        for batch in tqdm(self.trainer.dataloader, desc=f"Epoch {epoch+1}"):
            query_tensors = batch["input_ids"]
            
            # Generate completions
            response_tensors = []
            for query in query_tensors:
                response = self.trainer.generate(
                    query, 
                    max_new_tokens=50, 
                    do_sample=True
                )
                response_tensors.append(response.squeeze()[-50:])
            
            # Compute rewards
            rewards = []
            for query, response in zip(query_tensors, response_tensors):
                prompt = self.tokenizer.decode(query, skip_special_tokens=True)
                completion = self.tokenizer.decode(response, skip_special_tokens=True)
                
                # Extract ground truth (next line)
                orig_code = prompt
                ground_truth = orig_code.split('\n')[-1] if '\n' in orig_code else ""
                
                reward = reward_fn(prompt, completion, ground_truth)
                rewards.append(torch.tensor(reward, dtype=torch.float32))
            
            # PPO update
            stats = self.trainer.step(query_tensors, response_tensors, rewards)
            self.trainer.log_stats(stats, batch, rewards)