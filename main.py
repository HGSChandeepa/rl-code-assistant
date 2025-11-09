import subprocess
import sys

def run_pipeline():
    """Run complete training and evaluation pipeline"""
    steps = [
        ("Training Base Model", ["python", "scripts/train_base.py"]),
        ("Evaluating Base Model", ["python", "scripts/evaluate.py", "--model", "./models/base_finetuned"]),
        ("Training PPO Model", ["python", "scripts/train_ppo.py"]),
        ("Evaluating PPO Model", ["python", "scripts/evaluate.py", "--model", "./models/ppo_trained_epoch_2"]),
        ("Launching Interface", ["python", "scripts/launch_interface.py", "--model", "./models/ppo_trained_epoch_2"])
    ]
    
    for step_name, command in steps:
        print(f"\n{'='*50}")
        print(f"Running: {step_name}")
        print(f"{'='*50}\n")
        
        result = subprocess.run(command)
        if result.returncode != 0:
            print(f"Error in {step_name}")
            sys.exit(1)
    
    print("\nPipeline completed successfully!")

if __name__ == "__main__":
    run_pipeline()