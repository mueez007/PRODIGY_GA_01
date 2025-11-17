import requests
import os

def download_shakespeare():
    """Download Shakespeare plays"""
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    response = requests.get(url)
    
    with open("data/input.txt", "w") as f:
        f.write(response.text)
    print("Downloaded Shakespeare dataset!")

def download_tiny_stories():
    """Download Tiny Stories dataset (good for quick training)"""
    url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
    response = requests.get(url)
    
    with open("data/input.txt", "w") as f:
        # Take first 10,000 lines for manageable size
        lines = response.text.split('\n')[:10000]
        f.write('\n'.join(lines))
    print("Downloaded Tiny Stories dataset!")

if __name__ == "__main__":
    download_shakespeare()  # or download_tiny_stories()