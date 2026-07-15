# Plivo LLM Speedrun Log

## Run 0: Baseline
- **Hypothesis**: Testing the default mediocre starter script configuration[cite: 2, 7].
- **Changes**: None.
- **Parameters**: 1,339,840[cite: 3]
- **Dev BPB**: 2.3718[cite: 3]
- **Conclusion**: Baseline established[cite: 2]. The model is under the 2M parameter cap, leaving room to make the network deeper[cite: 2, 7].

## Run 1: Architecture Depth & AdamW Optimization
- **Hypothesis**: Tying weights allows for a deeper model (6 layers instead of 4) within the 2M parameter cap[cite: 2, 4]. Switching to AdamW and adding gradient clipping will stabilize training.
- **Changes**: 
  - `model.py`: `n_layer = 6`, `tie_weights = True`[cite: 4]
  - `train.py`: Switched to `torch.optim.AdamW(weight_decay=0.01)`, added `clip_grad_norm_`.
- **Parameters**: 1,917,440
- **Dev BPB**: 2.3797[cite: 3]
- **Conclusion**: The execution worked, but the score degraded slightly[cite: 3]. Hypothesis: A deeper network combined with weight decay requires a proper learning rate schedule (warmup + decay) to converge effectively within the tight 2,000-step budget, rather than a completely constant learning rate.

## Run 2: Learning Rate Schedule Addition
- **Hypothesis**: Adding a linear warmup and cosine decay schedule will help the deeper 6-layer model converge smoothly.
- **Changes**: Added warmup (200 steps) and cosine decay to `train.py`. 
- **Parameters**: 1,917,440
- **Dev BPB**: 2.5349
- **Conclusion**: The BPB worsened. Hypothesis: Because the learning rate decays, the *average* learning rate was much lower than the baseline's constant 3e-4. The model simply didn't learn enough in 2,000 steps. We need to increase the peak learning rate and batch size.

## Run 3: The Command Line Fix (Batch & LR)
- **Hypothesis**: The learning rate schedule decayed too low. Increasing the peak learning rate and batch size will give the model enough momentum to learn within 2,000 steps.
- **Changes**: Ran `train.py` with `--batch 16` and `--lr 1e-3`.
- **Parameters**: 1,917,440
- **Dev BPB**: 2.0466
- **Conclusion**: Massive success. The combination of a deeper network, warmup/decay schedule, larger batch, and higher peak LR significantly outperformed the baseline.

## Run 4: Tokenizer Upgrade & Parameter Rebalancing
- **Hypothesis**: The default byte tokenizer wastes context window on 3-byte Hindi characters. A custom character-level tokenizer will improve efficiency. However, expanding the vocabulary requires cutting a layer to stay under the 2M parameter cap.
- **Changes**: 
  - `tokenizer.py`: Implemented a custom CharTokenizer (vocab size 816).
  - `model.py`: Reduced `n_layer` from 6 to 5 to afford the new embedding size.
  - `train.py`: Maintained `--batch 16` and `--lr 1e-3`.
- **Parameters**: 1,697,760
- **Dev BPB**: 1.9697
- **Conclusion**: Success. The tokenizer compression drastically improved learning efficiency, pushing the model comfortably below a 2.0 BPB while keeping parameters legal.
## Run 5: The "Wide and Shallow" Trade-off
- **Hypothesis**: Expanding the embedding dimension to 192 might yield better token representations than a deeper network, but it requires dropping back down to 4 layers to fit the budget.
- **Changes**: `model.py`: `n_embd = 192`, `n_layer = 4`.
- **Parameters**: 1,961,088
- **Dev BPB**: 1.9553
- **Conclusion**: Complete success! The wider embedding dimension proved slightly more effective than the 5th layer, resulting in the best performance yet while perfectly maximizing the 2M parameter budget constraint.