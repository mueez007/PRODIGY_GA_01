from transformers import GPT2LMHeadModel, GPT2Tokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import Dataset
import torch
import os

def load_and_prepare_data():
    """Load and prepare the Shakespeare dataset"""
    print("📖 Loading dataset...")
    
    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()
    
    # Split into chunks for training
    chunk_size = 512  # GPT-2 context size
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    
    # Create dataset
    dataset = Dataset.from_dict({"text": chunks})
    print(f"✅ Loaded {len(chunks)} text chunks")
    
    return dataset

def train_gpt2():
    """Train GPT-2 on the Shakespeare dataset"""
    
    # Load tokenizer and model
    print("🔄 Loading GPT-2 model and tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    
    # Add padding token
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load and tokenize data
    dataset = load_and_prepare_data()
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=512, padding="max_length")
    
    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    tokenized_dataset = tokenized_dataset.remove_columns(["text"])
    
    # Data collator for language modeling
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # We're doing causal LM, not masked LM
    )
    
    # Training arguments optimized for M4 MacBook
    training_args = TrainingArguments(
        output_dir="./models/trained_gpt2",
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=1,  # Small batch size for CPU
        save_steps=500,
        save_total_limit=2,
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        logging_steps=100,
        report_to=None,  # Disable wandb/tensorboard
    )
    
    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_dataset,
    )
    
    # Start training
    print("🚀 Starting training...")
    trainer.train()
    
    # Save the final model
    trainer.save_model()
    tokenizer.save_pretrained("./models/trained_gpt2")
    print("✅ Training completed! Model saved in './models/trained_gpt2'")

def test_generation():
    """Test text generation with the trained model"""
    print("\n🧪 Testing generation...")
    
    try:
        tokenizer = GPT2Tokenizer.from_pretrained("./models/trained_gpt2")
        model = GPT2LMHeadModel.from_pretrained("./models/trained_gpt2")
        
        # Test prompts
        prompts = [
            "First Citizen:",
            "ROMEO:",
            "The future of",
            "Once upon a time"
        ]
        
        for prompt in prompts:
            print(f"\n📝 Prompt: '{prompt}'")
            print("-" * 40)
            
            inputs = tokenizer.encode(prompt, return_tensors="pt")
            
            with torch.no_grad():
                outputs = model.generate(
                    inputs,
                    max_length=100,
                    num_return_sequences=1,
                    temperature=0.8,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(generated_text)
            print("-" * 40)
            
    except Exception as e:
        print(f"⚠️  Could not test generation: {e}")

if __name__ == "__main__":
    train_gpt2()
    test_generation()