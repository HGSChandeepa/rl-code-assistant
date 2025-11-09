import gradio as gr
import torch

def create_interface(model, tokenizer, config):
    def generate_code(prompt, max_tokens, temperature):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        generated = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], 
            skip_special_tokens=True
        )
        return generated
    
    demo = gr.Interface(
        fn=generate_code,
        inputs=[
            gr.Textbox(
                label="Code Prompt", 
                lines=5, 
                placeholder="def fibonacci(n):\n    "
            ),
            gr.Slider(10, 200, value=50, label="Max Tokens"),
            gr.Slider(0.1, 1.0, value=0.7, label="Temperature")
        ],
        outputs=gr.Code(label="Completion", language="python"),
        title="RL-Powered Code Assistant",
        description="Code completions enhanced with Proximal Policy Optimization"
    )
    
    return demo.launch(
        share=config['interface']['share'],
        server_port=config['interface']['server_port']
    )