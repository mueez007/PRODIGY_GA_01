from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import os

def test_checkpoints():
    print("🧪 Testing Trained Model Checkpoints")
    print("=" * 60)
    
    checkpoints = [
        "./models/trained_gpt2/checkpoint-2500",
        "./models/trained_gpt2/checkpoint-2000"
    ]
    
    test_prompts = [
        "First Citizen:",
        "ROMEO:",
        "HAMLET:",
        "The King said:",
        "Once upon a time in Verona"
    ]
    
    for checkpoint_path in checkpoints:
        if os.path.exists(checkpoint_path):
            print(f"\n🚀 Testing checkpoint: {checkpoint_path}")
            print("-" * 50)
            
            try:
                # Load the trained model
                tokenizer = GPT2Tokenizer.from_pretrained(checkpoint_path)
                model = GPT2LMHeadModel.from_pretrained(checkpoint_path)
                
                print("✅ Model loaded successfully!")
                
                # Test with different prompts
                for prompt in test_prompts[:2]:  # Test first 2 prompts for each checkpoint
                    print(f"\n📝 Prompt: '{prompt}'")
                    
                    inputs = tokenizer.encode(prompt, return_tensors="pt")
                    
                    with torch.no_grad():
                        outputs = model.generate(
                            inputs,
                            max_length=100,
                            num_return_sequences=1,
                            temperature=0.7,
                            do_sample=True,
                            top_p=0.9,
                            pad_token_id=tokenizer.eos_token_id,
                            no_repeat_ngram_size=2
                        )
                    
                    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    print(f"📖 Generated: {generated_text}")
                    print("-" * 40)
                    
            except Exception as e:
                print(f"❌ Error loading {checkpoint_path}: {e}")
        else:
            print(f"❌ Checkpoint not found: {checkpoint_path}")

def compare_with_base():
    print(f"\n🔍 Comparing with Base GPT-2")
    print("-" * 50)
    
    # Test base GPT-2 for comparison
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    
    prompt = "First Citizen:"
    inputs = tokenizer.encode(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=100,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"📝 Base GPT-2 output: {generated_text}")

if __name__ == "__main__":
    test_checkpoints()
    compare_with_base()