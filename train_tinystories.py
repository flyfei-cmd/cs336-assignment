import os
import time
import tracemalloc
import json
import cProfile
import pstats
import io
from cs336_basics.bpe import train_bpe

def main():
    input_path = "cs336_basics/data/TinyStoriesV2-GPT4-train.txt"
    vocab_size = 10000
    special_tokens = ["<|endoftext|>"]
    
    print("Starting BPE training on TinyStories...")
    tracemalloc.start()
    start_time = time.time()
    
    # We will use cProfile to profile the execution
    pr = cProfile.Profile()
    pr.enable()
    
    vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
    
    pr.disable()
    end_time = time.time()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    duration = end_time - start_time
    peak_mb = peak / (1024 * 1024)
    
    print("\nTraining completed successfully!")
    print(f"Time taken: {duration:.2f} seconds ({duration/60:.2f} minutes)")
    print(f"Peak memory: {peak_mb:.2f} MB")
    
    # Save profiler stats
    s = io.StringIO()
    sortby = pstats.SortKey.CUMULATIVE
    ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
    ps.print_stats(30)
    profile_output = s.getvalue()
    print("\n--- Profile Stats (Top 30 Cumulative) ---")
    print(profile_output)
    
    with open("cs336_basics/profile_results.txt", "w", encoding="utf-8") as f:
        f.write(profile_output)
        
    # Serialize vocab and merges to disk
    os.makedirs("cs336_basics/trained_tokenizers", exist_ok=True)
    
    # Save vocab (using latin-1 to keep it 1-to-1 reversible for arbitrary bytes)
    serializable_vocab = {k: v.decode("latin-1") for k, v in vocab.items()}
    serializable_merges = [[p[0].decode("latin-1"), p[1].decode("latin-1")] for p in merges]
    
    with open("cs336_basics/trained_tokenizers/vocab.json", "w", encoding="utf-8") as f:
        json.dump(serializable_vocab, f, indent=2, ensure_ascii=False)
    with open("cs336_basics/trained_tokenizers/merges.json", "w", encoding="utf-8") as f:
        json.dump(serializable_merges, f, indent=2, ensure_ascii=False)
        
    # Find longest token in vocab
    longest_token_id = max(vocab, key=lambda k: len(vocab[k]))
    longest_token_bytes = vocab[longest_token_id]
    print(f"\nLongest token ID: {longest_token_id}")
    print(f"Longest token bytes length: {len(longest_token_bytes)}")
    print(f"Longest token as string: '{longest_token_bytes.decode('utf-8', errors='replace')}'")

if __name__ == "__main__":
    main()
