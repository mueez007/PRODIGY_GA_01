# scripts/check_data.py
def check_data():
    with open("data/input.txt", "r", encoding="utf-8") as f:
        content = f.read()
    
    print(f"📊 Dataset Analysis:")
    print(f"File size: {len(content):,} characters")
    print(f"Number of lines: {len(content.splitlines()):,}")
    print(f"File size: {len(content) / 1024 / 1024:.2f} MB")
    
    print(f"\n📝 First 500 characters:")
    print("=" * 50)
    print(content[:500])
    print("=" * 50)
    
    print(f"\n🔍 Sample of content:")
    print("=" * 50)
    lines = content.split('\n')
    # Show a few sample lines from different parts
    for i in range(0, min(10, len(lines)), max(1, len(lines)//10)):
        if lines[i].strip():  # Skip empty lines
            print(f"Line {i}: {lines[i][:100]}...")

if __name__ == "__main__":
    check_data()