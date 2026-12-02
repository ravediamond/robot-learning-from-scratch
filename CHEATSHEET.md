# Cheat sheet: the 20 % that carries the course

Read this once before week 1, then keep it open at the desk. It holds no lab solution. Each section ends with a
pointer to the week page that teaches it in full.

How the 20 % was chosen: 33 concepts were counted across the 67 day folders under `weeks/`, the 62 planted review bugs
listed in `CURRICULUM.md` and the 40 items of `knowledge/08-question-bank.md`. The 15 at the top of that count come
first below. The method and the full table are in the pull request that added this file.

## 1. The 15 ideas, most used first

1. **Shapes and axes.** Every tensor has a meaning per axis: batch, time, joints, channels. Most planted bugs in the
   course run without an error and reduce, split or reshape the wrong axis. *Prevents:* a per-joint mean taken over
   joints, HWC read as CHW, heads cut along time.
2. **The episode is the unit.** Frames from one episode are correlated. Splits, windows, bootstrap resampling and
   returns all stop at episode boundaries. *Prevents:* a validation loss that is excellent because the same episodes
   sit on both sides, and confidence intervals far narrower than the data allows.
3. **Losses and logits.** MSE predicts the mean, L1 the median, cross-entropy takes logits, not probabilities.
   Temperature divides logits before the softmax. *Prevents:* temperature applied to probabilities, and an MSE head
   that averages two modes into a crash.
4. **Train mode and eval mode.** `model.eval()` switches dropout and normalisation layers; `torch.no_grad()` stops
   recording the graph. They are separate switches. *Prevents:* validation with dropout on, augmentation at test time,
   and a "best checkpoint" that changes when you rerun the evaluation.
5. **Action chunks.** The policy predicts H future actions at once and the robot executes part of them. Fewer
   decisions means less compounding error. *Prevents:* jerks at chunk boundaries (stale actions, a prefix not shifted).
6. **Data quality before training.** Rows sorted by episode and time, gaps found, frozen cameras and dead joints
   flagged, shards spread across workers. *Prevents:* training on shuffled time, and outlier rules that the outliers
   themselves have distorted.
7. **Evaluation protocol.** Closed loop on fixed, paired start states, with a schedule that alternates policies.
   Validation MSE can rank heads in the wrong order. *Prevents:* start states that change every call, and policies run
   back to back while the lighting drifts.
8. **Evaluation statistics.** Wilson intervals for small n, bootstrap over episodes, paired tests (McNemar), rates
   over all trials. *Prevents:* "9/10 beats 7/10" claims, a bootstrap that breaks the pairing, rates computed over
   failures only.
9. **Flow matching.** A straight path from noise to the action chunk, a network that regresses its velocity, an Euler
   sampler of about 10 steps. *Prevents:* a flipped time convention, an integer step index fed where t in [0, 1) is
   expected.
10. **Reinforcement learning (Part 2).** Returns, advantages, a clipped or soft objective, offline value learning.
    *Prevents:* returns that leak across episodes, `max` where PPO takes `min`, a missing tanh correction.
11. **Normalisation statistics.** Mean and std computed on the training split only, stored in the model as buffers,
    and undone on the way out. *Prevents:* statistics from validation data, and normalised actions sent to the motors.
12. **Weights and checkpoints.** Names in `state_dict`, `strict=True` loading, tied weights that share storage, LoRA
    with B starting at zero. *Prevents:* a `strict=False` load whose missing keys nobody reads, tied weights that were
    copied.
13. **Tokens and the VLM prefix.** Patches become tokens, a projector maps them into the language model's width, image,
    instruction and state form a prefix that is computed once. *Prevents:* a token merge without a permute, decoding an
    action bin to its edge.
14. **Masks.** A mask marks the real entries; a masked mean divides by the number of real entries. *Prevents:* a loss
    divided by the padded size, which shrinks the gradient on short episodes.
15. **Control and latency.** At 30 Hz one step is 33 ms; a 300 ms model call spans about 10 steps of motion.
    Percentiles come from measured times. *Prevents:* a derivative term scaled the wrong way, p99 computed from mean
    plus sigma, staleness measured from the time of receipt instead of the time of capture.

Ranks 16 to 24 (autograd, DAgger, attention, collapse, the transformer block, the baseline to beat, planning,
stability, kinematics) are in the week pages.

## 2. Shapes

Say a shape out loud as names, then sizes: "batch 32, time 10, joints 6", written `(B, T, J)`. Before any line that
changes a shape, ask which axis must survive. For a per-joint statistic it is joints; for a per-episode loss it is
batch; for attention over time, time stays where it is and only the feature axis is split.

```python
x = torch.arange(24).reshape(2, 3, 4)
print(x.shape, x.stride(), x.is_contiguous())
```

The four ways to change a shape:

| op | what it does | when it fails or lies |
|---|---|---|
| `view` | new shape over the same memory | raises on a non-contiguous tensor |
| `reshape` | `view` when it can, a copy when it must | never raises, so a wrong order passes silently |
| `transpose(a, b)` | swaps two axes | the result is non-contiguous |
| `permute(...)` | any reordering of axes | the only safe way to move an axis; `reshape` never moves one |

```python
img = torch.zeros(64, 48, 3)
print(img.permute(2, 0, 1).shape, img.reshape(3, 64, 48).shape)
```

Both print `(3, 64, 48)`. Only the first one keeps each pixel's colours together.

**Broadcasting rule:** align the shapes from the right; each pair of sizes must be equal or one of them must be 1.

```python
a = torch.zeros(5, 1, 3)
b = torch.zeros(4, 3)
print((a + b).shape)
```

**Reductions:** `dim=k` removes axis k; `keepdim=True` keeps it as size 1 so the result broadcasts back.

```python
x = torch.randn(8, 10, 6)
print(x.mean(dim=1).shape, x.mean(dim=1, keepdim=True).shape)
```

**Masks:** a boolean or 0/1 tensor with the same leading axes as the data, `True` on real entries. Two checks catch
most mask bugs: the mask sums to the total number of real steps, and changing a padded value does not change the loss.

```python
lengths = torch.tensor([3, 5, 2])
print(lengths.sum(), lengths.max(), lengths.numel())
```

Week 1, days 1 and 2: `weeks/w1-pytorch-basics/README.md`.

## 3. The training loop and the 8 bugs that break it

```python
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
for epoch in range(epochs):
    model.train()
    for obs, act in train_loader:
        loss = F.mse_loss(model(obs), act)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        val = sum(F.mse_loss(model(o), a).item() for o, a in val_loader)
```

The order zero, backward, step does not move. Before a long run: know the step-0 loss (about 1 for normalised
regression, about ln K for K classes) and overfit one batch.

| bug | what you see | day |
|---|---|---|
| no `zero_grad()` | gradients add up across steps, the fit drifts or explodes | W1 D3 |
| dropout on during evaluation | two evaluations of one checkpoint disagree | W1 D4 |
| split by frame, not by episode | validation loss too good to be true | W1 D5 |
| statistics from the validation set | the model cannot be rebuilt from the training data alone | W1 D5 |
| clipping before `backward()` | clipping acts on old or empty gradients | W2 D2 |
| LR schedule stepped at the wrong rate | warmup ends after a few batches, or cosine never decays | W2 D2 |
| stop-gradient lost | the target moves with the prediction, a JEPA collapses | W1 D3, W7 D2 |
| non-finite loss not caught | NaN spreads into every weight in one step | W2 D2 |

Week 1 day 4 and week 2 day 2: `weeks/w1-pytorch-basics/README.md`, `weeks/w2-training-real-data/README.md`.

## 4. Data and evaluation

- Split by episode: choose episode ids first, then collect their frames. Week 13 goes further: group splits so
  that near-duplicate episodes stay together.
- Compute mean and std on the training episodes, put them in the model with
  `register_buffer`, so they are saved, moved to the device and loaded with the weights. Un-normalise and clip actions
  before they reach the arm.
- A window of T steps never crosses an episode boundary; near the end it is padded and the
  mask marks the padding.
- In `ravediamond/paper-vs-hardware`, `SPLITS.md` lists four splits of the same 182 bowls
  episodes. The layout split holds out 25 episodes on 5 layouts that no training episode has; the index split holds out
  10 episodes whose layouts all appear in training. Only the first one tests a new scene.
- A number computed on the episodes the model trained on (split D in `SPLITS.md`) says
  how well it memorised. Report the split next to every number.
- With small n, 7/10 gives a Wilson interval of about [0.40, 0.89] and 9/10 about [0.60, 0.98] (`knowledge/07-robot-eval-statistics.md`):
  the two overlap, so the comparison proves nothing.
- Run both policies from the same start states and compare per start; McNemar uses only the
  discordant pairs.

Weeks 1, 2 and 6: `weeks/w6-robot-learning-eval/README.md`; primer `knowledge/07-robot-eval-statistics.md`.

## 5. Attention and transformers

**Scaled dot-product attention, in words.** Each query is compared with every key; the scores are divided by the
square root of the key width so the softmax does not saturate; the softmax turns each row into weights that sum to
one; the output is the weighted average of the values.

Shapes first: the input is `(B, T, D)`; queries, keys and values are `(B, T, d)`; the score matrix is `(B, T, T)`, one
row per query; the output is `(B, T, d)` again.

```
A = softmax(Q Kᵀ / √d + mask)
out = A V
```

- A mask adds minus infinity where attention is forbidden. Causal: above the diagonal, so step t sees steps up to
  and including t. Padding: on padded keys. A row with every key masked gives NaN unless handled.
- Multi-head attention splits the feature axis into h heads of width d/h, attends in each, concatenates and projects. The
  split is on features, never on time.
- In self-attention Q, K and V come from one sequence; in cross-attention the queries (action
  tokens) attend to keys and values from another (image and text features).
- The pre-norm block computes `x = x + Attn(LN(x))`, then `x = x + MLP(LN(x))`. The residual gives gradients a direct path.
- Without positions, attention ignores order. Sinusoidal positions are fixed; RoPE rotates queries and keys by an angle
  proportional to position, so their dot product depends on the offset between them.
- GPT-2 small has 124,439,808 parameters when the output layer shares the token embedding (`CURRICULUM.md`, W3 D4).

Week 3: `weeks/w3-transformers-gpt2/README.md`; primer `knowledge/01-transformers-attention.md`.

## 6. Generative heads and VLA on one page

Demonstrations are multimodal: left or right around the obstacle. A head trained with MSE predicts the mean, an
action no operator took. A generative head learns the distribution and samples one mode (`knowledge/04-diffusion-flow-matching.md`).

| piece | what it adds | the trap |
|---|---|---|
| VAE / CVAE (ACT) | a latent "style" variable z; at test time z = 0 | the encoder outputs a log-variance, and `exp(logvar)` used as the std |
| diffusion (DDPM) | noise the action in K steps, learn to predict the noise, remove it step by step | the two noise coefficients swapped |
| flow matching | a straight path from noise to data, regress the constant velocity, about 10 Euler steps | which end is noise: papers and their code disagree, read the code; 1 step falls back to the mean |
| classifier-free guidance | train with the condition sometimes dropped, mix conditional and unconditional velocity | the two weights swapped; two forward passes per step |
| chunking | H future actions per call (H = 50 at 30 Hz is about 1.7 s, `knowledge/03-vla.md`) | chunks sampled independently jump between modes at the switch |
| JEPA world model | predict the next embedding, not the next pixels | collapse: a constant embedding gives zero loss; fixes are EMA with stop-gradient, VICReg, SIGReg |
| VLM to VLA | image, instruction and state tokens form a cached prefix; an action expert cross-attends to it and outputs a velocity | the flow time must be t in [0, 1), not the integer step index |

Weeks 4, 5 and 7; primers `knowledge/03-vla.md`, `knowledge/04-diffusion-flow-matching.md`, `knowledge/05-jepa-ssl.md`.

## 7. One block per week

Every lab: `uv run pytest <lab dir> -k "not review"` for the build, `-k review` for the planted bug.

**Week 1, PyTorch from zero** (`weeks/w1-pytorch-basics/README.md`)
- Say: what `dim=k` removes; why gradients must be zeroed; why the split is by episode.
- Bug: a per-joint mean over the wrong axis.
- Run: `uv run pytest weeks/w1-pytorch-basics/d1-tensors-shapes -k "not review"`

**Week 2, training on real data** (`weeks/w2-training-real-data/README.md`)
- Say: why a window must not cross an episode; what warmup and clipping protect against; what the action-to-state lag in
  your own data is.
- Bug: clipping before `backward()`.
- Run: `uv run python weeks/w2-training-real-data/d4-real-so101-data/inspect_real.py` (on the Mac, after `download_bowls.py`)

**Week 3, attention to GPT-2** (`weeks/w3-transformers-gpt2/README.md`)
- Say: why divide by √d; what the causal mask hides; why pre-norm.
- Bug: the causal mask hides the diagonal.
- Run: `uv run pytest weeks/w3-transformers-gpt2/d4-gpt2-model -k "not review"`

**Week 4, generative models** (`weeks/w4-generative-flow/README.md`)
- Say: why MSE fails on two modes; what flow matching regresses; what one Euler step gives.
- Bug: the time convention flipped.
- Run: `uv run python weeks/w4-generative-flow/d3-flow-matching-2d/plot_flow.py`

**Week 5, VLMs and VLAs** (`weeks/w5-vlm-vla/README.md`)
- Say: why CLIP embeddings are normalised; how the prefix is assembled; why LoRA starts B at zero.
- Bug: a token merge without a permute.
- Run: `uv run pytest weeks/w5-vlm-vla/d5-mini-vla -k "not review"`

**Week 6, robot learning and evaluation** (`weeks/w6-robot-learning-eval/README.md`)
- Say: Wilson over the normal interval at small n; why paired starts; what DAgger fixes.
- Bug: a bootstrap over frames instead of episodes.
- Run: `uv run python weeks/w6-robot-learning-eval/d3-failure-detection/length_null_real.py`

**Week 7, JEPA and world models** (`weeks/w7-jepa-world-models/README.md`)
- Say: what collapse is and three fixes; what a linear probe shows and does not show; how CEM picks actions.
- Bug: EMA weights swapped.
- Run: `uv run pytest weeks/w7-jepa-world-models/d4-mini-lewm -k "not review"`

**Week 8, robotics basics and your register** (`weeks/w8-robotics-register/README.md`)
- Say: why IK is harder than FK; projection divides by depth; what latency does to a PID loop.
- Bug: a `strict=False` load whose result nobody reads.
- Run: `uv run pytest weeks/w8-robotics-register/d4-rederive-your-numbers -k "not review"`

**Week 9, mock interviews** (`weeks/w9-mock-interviews/README.md`)
- Say: your opener; the pass, fail and not-proven rule; the flywheel design with the humans placed in it.
- Bug: seven at once in one BC script, one hidden test per bug (D3).
- Run: `uv run pytest weeks/w9-mock-interviews/d3-fix-the-script`

**Part 2, weeks 10 to 14** (`ROADMAP.md`, `RE_TRACK.md`). Same day format. Week 10 is reinforcement learning (returns,
PPO, SAC, IQL, advantage conditioning); week 11 reward models and MuJoCo; week 12 the evaluation harness behind
`flagship/`; week 13 robot data engineering; week 14 deployment on the robot's computer. The ideas that return most:
the episode as the unit (returns, reward pairs, group splits), rates over all trials, and latency measured as
percentiles at capture time.

## 8. Before you start a lab

1. Run `uv run python scripts/review.py` (Mondays: the 10-minute delayed recall instead).
2. Write your guesses in `predict.md` before reading anything.
3. Read only the day's section of the week page.
4. Run `uv run python predict_run.py` and write one line per miss.
5. Run the failing tests first and read the assertion out loud.
6. AI off in exercise files; debug alone for 10 minutes before any hint.
7. Write the shape next to every tensor line.
8. After the review bug, write the one-line `BUG:`, answer `questions.md` out loud, then
   `uv run python scripts/review.py add <lab dir>` and tick `PROGRESS.md` honestly.
