from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import torch

def advanced_generation():
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained(
        "gpt2", 
        pad_token_id=tokenizer.eos_token_id
    )
    
    # Encode input
    input_text = "I enjoy walking with my cute dog"
    inputs = tokenizer.encode(input_text, return_tensors='pt')
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Generate with different strategies
    print("=== Greedy Search ===")
    greedy_output = model.generate(inputs, max_new_tokens=50, do_sample=False)
    print(tokenizer.decode(greedy_output[0], skip_special_tokens=True))
    
    print("\n=== Beam Search ===")
    beam_output = model.generate(
        inputs, 
        max_new_tokens=50, 
        num_beams=5, 
        early_stopping=True,
        no_repeat_ngram_size=2
    )
    print(tokenizer.decode(beam_output[0], skip_special_tokens=True))
    
    print("\n=== Top-p Sampling ===")
    sample_output = model.generate(
        inputs,
        max_new_tokens=50,
        do_sample=True,
        top_p=0.92,
        top_k=0,
        temperature=0.7
    )
    print(tokenizer.decode(sample_output[0], skip_special_tokens=True))

if __name__ == "__main__":
    advanced_generation()