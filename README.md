# GPT-2 Text Generation with Custom Fine-Tuning

Fine-tune GPT-2 on any text dataset to generate domain-specific content. Transform books, articles, code, or any text corpus into a custom AI writer.

## Features

- **Flexible Training**: Train on any text dataset
- **Multiple Decoding Methods**: Greedy search, beam search, sampling
- **Model Management**: Automatic checkpointing
- **File Output**: Save generated text to files
- **Apple Silicon Optimized**: Runs on M-series MacBooks

## Quick Start

```bash
# Install dependencies
pip install transformers torch datasets

# Prepare your dataset
echo "Your text here..." > data/input.txt or use download_data.py for a intermediat dataset

# check data is present
python scripts/check_data.py

# Train the model
python scripts/train.py

# check the training checkpoints
python scripts/test_checkpoints.py

# Generate text
python scripts/text_generation.py


Requirements

Python 3.8+

PyTorch

Transformers

Datasets