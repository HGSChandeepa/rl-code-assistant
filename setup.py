from setuptools import setup, find_packages

setup(
    name="rl-code-assistant",
    version="0.1.0",
    description="PPO-enhanced code completion assistant",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "datasets>=2.10.0",
        "trl>=0.5.0",
        "peft>=0.4.0",
        "evaluate>=0.4.0",
        "gradio>=3.35.0",
        "pyyaml>=6.0",
    ],
    python_requires=">=3.8",
)