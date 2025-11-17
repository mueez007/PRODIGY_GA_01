from aitextgen import aitextgen
import os

def generate_text():
    # Load the trained model
    if os.path.exists("models/trained_model"):
        ai = aitextgen(model_folder="models/trained_model", to_gpu=False)
    else:
        print("No trained model found. Using pretrained GPT-2")
        ai = aitextgen(tf_gpt2="124M", to_gpu=False)
    
    # Generate single sample
    print("=== Single Generation ===")
    text = ai.generate(
        prompt="Once upon a time",
        max_length=100,
        temperature=0.8,
        top_p=0.9,
        top_k=50
    )
    print(text)
    print("\n" + "="*50 + "\n")
    
    # Generate multiple samples
    print("=== Multiple Generations ===")
    texts = ai.generate(
        n=3,
        prompt="The future of AI",
        max_length=150,
        temperature=0.7,
        top_p=0.9,
        batch_size=1
    )
    
    for i, text in enumerate(texts, 1):
        print(f"Sample {i}: {text}\n")

def generate_to_file():
    ai = aitextgen(model_folder="models/trained_model", to_gpu=False)
    
    # Generate bulk text to file
    ai.generate_to_file(
        n=10,
        batch_size=1,
        prompt="In a world where",
        max_length=200,
        temperature=0.8,
        top_p=0.9,
        output_file="outputs/generated_texts/samples.txt"
    )

if __name__ == "__main__":
    generate_text()
    # generate_to_file()  # Uncomment for bulk generation