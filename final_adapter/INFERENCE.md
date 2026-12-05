# Final adapter (Trial 1, seed 42, GRPO checkpoint-200)

LoRA `mix` preset: q,k,v,o rank 4 + gate,up,down rank 1, alpha = 2r, 955,392 trainable parameters (fp32).
Validation accuracy 99.0% (easy 100 / medium 100 / hard 97). Kaggle public leaderboard 0.98333.

Reproduce the submission from the repository root:

    python mp2.py predict --prompt fewshot --adapter final_adapter --data test.csv --output submission.csv
