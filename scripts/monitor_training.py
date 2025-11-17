import os
import glob
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

def simple_monitor():
    print("🔍 Monitoring Training Progress")
    print("=" * 50)
    
    # Check for trained model files
    possible_paths = [
        "./trained_model",
        "./models/trained_gpt2", 
        "./models/simple_gpt2",
        "./output"
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            print(f"✅ Found: {path}")
            files = os.listdir(path)
            print(f"   Files: {files}")
            
            # Check file sizes
            for file in files:
                file_path = os.path.join(path, file)
                if os.path.isfile(file_path):
                    size = os.path.getsize(file_path) / (1024 * 1024)  # MB
                    print(f"   📁 {file}: {size:.2f} MB")
        else:
            print(f"❌ Not found: {path}")
    
    # Check for checkpoints
    checkpoint_dirs = glob.glob("./**/checkpoint-*", recursive=True)
    if checkpoint_dirs:
        print(f"\n📂 Found {len(checkpoint_dirs)} checkpoints:")
        for checkpoint in checkpoint_dirs:
            print(f"   ✅ {checkpoint}")
    else:
        print(f"\n📂 No checkpoints found yet")
    
    # Try to generate sample if model exists
    test_generation()

def test_generation():
    """Try to generate text with any available model"""
    print(f"\n🧪 Testing Generation")
    print("-" * 40)
    
    model_paths = [
        "./trained_model",
        "./models/trained_gpt2",
        "./models/simple_gpt2"
    ]
    
    for model_path in model_paths:
        if os.path.exists(model_path) and any(f.endswith('.bin') or f == 'pytorch_model.bin' for f in os.listdir(model_path)):
            try:
                print(f"🔄 Loading model from: {model_path}")
                tokenizer = GPT2Tokenizer.from_pretrained(model_path)
                model = GPT2LMHeadModel.from_pretrained(model_path)
                
                # Test generation
                prompt = "First Citizen:"
                inputs = tokenizer.encode(prompt, return_tensors="pt")
                
                with torch.no_grad():
                    outputs = model.generate(
                        inputs,
                        max_length=50,
                        temperature=0.8,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id
                    )
                
                generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
                print(f"✅ Success! Generated: {generated}")
                return
                
            except Exception as e:
                print(f"⚠️  Could not load {model_path}: {e}")
    
    # If no trained model, test with base GPT-2
    try:
        print("🔄 Testing with base GPT-2...")
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        model = GPT2LMHeadModel.from_pretrained("gpt2")
        
        prompt = "First Citizen:"
        inputs = tokenizer.encode(prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_length=50,
                temperature=0.8,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"📝 Base GPT-2 output: {generated}")
        
    except Exception as e:
        print(f"❌ Could not load base GPT-2: {e}")

if __name__ == "__main__":
    simple_monitor()