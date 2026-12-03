# Lab 13: Vision Transformer (ViT) vs. CNN
**Inductive Bias, Patch Shuffling & Self-Attention Dynamics**

**Name:** Dua e Zainab  |  **Reg. No:** FA23-BAI-027

**Personalization:** last two non-zero digits of the registration number → **d1 = 2, d2 = 7**
→ `random_seed = (d1 × 10) + d2 = 27`

Run on Google Colab (Runtime → Run all). GPU is optional but speeds things up.

```python
import time, random
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets, transforms

d1, d2 = 2, 7
random_seed = d1 * 10 + d2          # = 27
random.seed(random_seed); np.random.seed(random_seed)
torch.manual_seed(random_seed); torch.cuda.manual_seed_all(random_seed)
torch.backends.cudnn.deterministic = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Seed:", random_seed, "| Device:", device)
```

**Output:**
```text
Seed: 27 | Device: cpu
```

## 1. Data: 4-class CIFAR-10 subset (Airplane, Automobile, Bird, Cat)
2,000 training images (500 per class) and 500 test images (125 per class).

```python
CLASSES = [0, 1, 2, 3]   # airplane, automobile, bird, cat
NAMES = ['airplane', 'automobile', 'bird', 'cat']
N_TRAIN_PC, N_TEST_PC = 500, 125

tf = transforms.ToTensor()
tr = datasets.CIFAR10('./data', train=True,  download=True, transform=tf)
te = datasets.CIFAR10('./data', train=False, download=True, transform=tf)

def subset(ds, per_class):
    X, Y = [], []
    cnt = {c: 0 for c in CLASSES}
    for img, y in ds:
        if y in cnt and cnt[y] < per_class:
            X.append(img); Y.append(CLASSES.index(y)); cnt[y] += 1
        if all(v == per_class for v in cnt.values()):
            break
    return torch.stack(X), torch.tensor(Y)

Xtr, Ytr = subset(tr, N_TRAIN_PC)
Xte, Yte = subset(te, N_TEST_PC)

# normalise with training-set statistics
mean = Xtr.mean((0, 2, 3), keepdim=True); std = Xtr.std((0, 2, 3), keepdim=True)
Xtr = (Xtr - mean) / std; Xte = (Xte - mean) / std
print(Xtr.shape, Xte.shape)

g = torch.Generator().manual_seed(random_seed)
train_loader = DataLoader(TensorDataset(Xtr, Ytr), batch_size=64, shuffle=True, generator=g)
```

**Output:**
```text
torch.Size([2000, 3, 32, 32]) torch.Size([500, 3, 32, 32])
```

## 2. Patch-shuffled test set
Every 32×32 test image is split into a **4×4 grid = 16 blocks (each 8×8 px)**; the blocks are randomly permuted (a different permutation for every image, seeded).

```python
def shuffle_blocks(X, grid=4, seed=random_seed):
    gen = torch.Generator().manual_seed(seed)
    N, C, H, W = X.shape
    bh, bw = H // grid, W // grid
    # (N,C,grid,bh,grid,bw) -> (N,grid*grid,C,bh,bw)
    blocks = X.reshape(N, C, grid, bh, grid, bw).permute(0, 2, 4, 1, 3, 5).reshape(N, grid*grid, C, bh, bw)
    out = torch.empty_like(blocks)
    for i in range(N):
        out[i] = blocks[i, torch.randperm(grid*grid, generator=gen)]
    out = out.reshape(N, grid, grid, C, bh, bw).permute(0, 3, 1, 4, 2, 5).reshape(N, C, H, W)
    return out

Xte_shuf = shuffle_blocks(Xte)

def show(X, title, n=6):
    fig, ax = plt.subplots(1, n, figsize=(2*n, 2.2))
    for i in range(n):
        im = X[i] * std[0] + mean[0]
        ax[i].imshow(im.permute(1, 2, 0).clamp(0, 1)); ax[i].axis('off')
    fig.suptitle(title); plt.show()
show(Xte, "Original test images"); show(Xte_shuf, "Patch-shuffled test images")
```

![Figure 1](lab13_figures/fig1.png)

![Figure 2](lab13_figures/fig2.png)

## 3. Model A: 3-layer CNN (Conv2D → ReLU → MaxPool) + linear head

```python
class CNN(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),  nn.ReLU(), nn.MaxPool2d(2),   # 32 -> 16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16 -> 8
            nn.Conv2d(64, 128, 3, padding=1),nn.ReLU(), nn.MaxPool2d(2),   # 8 -> 4
        )
        self.head = nn.Linear(128 * 4 * 4, n_classes)
    def forward(self, x):
        return self.head(self.features(x).flatten(1))
```

## 4. Model B: Mini-ViT
4×4 non-overlapping patches → 8×8 = 64 tokens, embedding dim **D = 32**, **2** Transformer encoder blocks, **2** attention heads, learnable [CLS] token and learnable positional embeddings.

```python
class MiniViT(nn.Module):
    def __init__(self, img=32, patch=4, D=32, depth=2, heads=2, n_classes=4, use_pos=True):
        super().__init__()
        self.n_patches = (img // patch) ** 2            # 64
        self.patch_embed = nn.Conv2d(3, D, patch, stride=patch)   # = flatten patch + linear projection E
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches + 1, D), requires_grad=use_pos)
        nn.init.trunc_normal_(self.pos, std=0.02); nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=D, nhead=heads, dim_feedforward=2*D,
                                           dropout=0.1, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, n_classes)
    def forward(self, x):
        z = self.patch_embed(x).flatten(2).transpose(1, 2)      # (B,64,D)
        z = torch.cat([self.cls.expand(len(z), -1, -1), z], 1) + self.pos
        z = self.encoder(z)
        return self.head(self.norm(z[:, 0]))                    # CLS token
```

## 5. Train both models (10 epochs) and evaluate

```python
def n_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

@torch.no_grad()
def accuracy(model, X, Y):
    model.eval(); correct = 0
    for i in range(0, len(X), 250):
        correct += (model(X[i:i+250].to(device)).argmax(1).cpu() == Y[i:i+250]).sum().item()
    return 100 * correct / len(X)

def train(model, epochs=10, lr=1e-3, wd=1e-4):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    t0 = time.time()
    for ep in range(epochs):
        model.train(); tot = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(xb)
        print(f"  epoch {ep+1:2d}  loss {tot/len(Xtr):.4f}  train-acc {accuracy(model, Xtr, Ytr):.1f}%")
    if device.type == "cuda": torch.cuda.synchronize()
    return time.time() - t0

results = {}
for name, ctor in [("Model A (CNN)", CNN), ("Model B (Mini-ViT)", MiniViT)]:
    torch.manual_seed(random_seed)
    m = ctor(); print(name, "params:", n_params(m))
    t = train(m)
    a1, a2 = accuracy(m, Xte, Yte), accuracy(m, Xte_shuf, Yte)
    results[name] = dict(params=n_params(m), time=t, orig=a1, shuf=a2, model=m)
```

**Output:**
```text
Model A (CNN) params: 101444
  epoch  1  loss 1.2176  train-acc 60.0%
  epoch  2  loss 0.9037  train-acc 65.8%
  epoch  3  loss 0.7376  train-acc 74.7%
  epoch  4  loss 0.6441  train-acc 75.2%
  epoch  5  loss 0.6280  train-acc 79.8%
  epoch  6  loss 0.5606  train-acc 77.8%
  epoch  7  loss 0.5256  train-acc 81.8%
  epoch  8  loss 0.4439  train-acc 79.7%
  epoch  9  loss 0.4049  train-acc 86.3%
  epoch 10  loss 0.3673  train-acc 90.7%
```

**Output:**
```text
Model B (Mini-ViT) params: 20964
  epoch  1  loss 1.2043  train-acc 52.2%
  epoch  2  loss 1.1005  train-acc 53.7%
  epoch  3  loss 1.0433  train-acc 62.4%
  epoch  4  loss 0.9543  train-acc 65.3%
  epoch  5  loss 0.8883  train-acc 66.3%
  epoch  6  loss 0.8649  train-acc 67.1%
  epoch  7  loss 0.8347  train-acc 71.0%
  epoch  8  loss 0.7953  train-acc 71.0%
  epoch  9  loss 0.7667  train-acc 72.0%
  epoch 10  loss 0.7717  train-acc 73.5%
```

## 6. Required results table

```python
rows = {
 "Total Trainable Parameters": [results[k]["params"] for k in results],
 "Training Time (10 Epochs, s)": [round(results[k]["time"], 1) for k in results],
 "Accuracy on Original Test Set (%)": [round(results[k]["orig"], 2) for k in results],
 "Accuracy on Patch-Shuffled Test Set (%)": [round(results[k]["shuf"], 2) for k in results],
 "Accuracy Drop (Δ%)": [round(results[k]["orig"] - results[k]["shuf"], 2) for k in results],
}
table = pd.DataFrame(rows, index=list(results)).T
display(table)

fig, ax = plt.subplots(figsize=(5, 3.5))
w = 0.35; x = np.arange(2)
ax.bar(x - w/2, [results[k]["orig"] for k in results], w, label="Original")
ax.bar(x + w/2, [results[k]["shuf"] for k in results], w, label="Patch-shuffled")
ax.set_xticks(x); ax.set_xticklabels(["CNN", "Mini-ViT"]); ax.set_ylabel("Accuracy (%)")
ax.axhline(25, ls="--", c="gray", lw=.8); ax.legend(); plt.show()
```

**Output:**
```text
                                         Model A (CNN)  Model B (Mini-ViT)
Total Trainable Parameters                    101444.0             20964.0
Training Time (10 Epochs, s)                      66.6                34.5
Accuracy on Original Test Set (%)                 74.0                64.4
Accuracy on Patch-Shuffled Test Set (%)           46.0                59.8
Accuracy Drop (Δ%)                                28.0                 4.6
```

![Figure 3](lab13_figures/fig3.png)

## 7. Extra: positional-embedding ablation & token scaling (supports Part 3, Q3 and Q4)

```python
# (a) Permutation invariance of a ViT with NO positional embedding
torch.manual_seed(random_seed)
vit0 = MiniViT(use_pos=False)
with torch.no_grad(): vit0.pos.zero_()
vit0.to(device); train(vit0)
print("ViT (Epos=0)  original: %.2f%%   shuffled: %.2f%%" % (accuracy(vit0, Xte, Yte), accuracy(vit0, Xte_shuf, Yte)))

# Exact check: shuffling *patches* (4x4 px, the ViT's own tokens) leaves the output unchanged
vit0.eval()
x = Xte[:8].to(device)
tok = x.reshape(8, 3, 8, 4, 8, 4).permute(0, 2, 4, 1, 3, 5).reshape(8, 64, 3, 4, 4)
perm = torch.randperm(64)
xp = tok[:, perm].reshape(8, 8, 8, 3, 4, 4).permute(0, 3, 1, 4, 2, 5).reshape(8, 3, 32, 32)
with torch.no_grad():
    print("max |logit diff| after permuting patches:", (vit0(x) - vit0(xp)).abs().max().item())

# (b) Quadratic growth of attention matrix
for res in (32, 64):
    n = (res // 4) ** 2
    print(f"{res}x{res}: {n} patch tokens -> attention matrix {n}x{n} = {n*n:,} entries")
```

**Output:**
```text
  epoch  1  loss 1.1964  train-acc 53.1%
  epoch  2  loss 1.0861  train-acc 56.7%
  epoch  3  loss 1.0241  train-acc 61.2%
  epoch  4  loss 0.9694  train-acc 61.2%
  epoch  5  loss 0.9431  train-acc 62.4%
  epoch  6  loss 0.9118  train-acc 63.5%
  epoch  7  loss 0.8849  train-acc 65.9%
  epoch  8  loss 0.8543  train-acc 66.4%
  epoch  9  loss 0.8659  train-acc 67.9%
  epoch 10  loss 0.8333  train-acc 69.7%
ViT (Epos=0)  original: 60.40%   shuffled: 60.40%
max |logit diff| after permuting patches: 5.066394805908203e-07
32x32: 64 patch tokens -> attention matrix 64x64 = 4,096 entries
64x64: 256 patch tokens -> attention matrix 256x256 = 65,536 entries
```


## 8. Discussion and Viva Answers

### 8.1 Summary of my results (seed 27, d1 = 2, d2 = 7)

| Metric | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Trainable parameters | 101,444 | 20,964 |
| Training time, 10 epochs (CPU) | 66.6 s | 34.5 s |
| Accuracy, original test set | 74.0 % | 64.4 % |
| Accuracy, patch-shuffled test set | 46.0 % | 59.8 % |
| Accuracy drop (Δ) | 28.0 % | 4.6 % |

Extra: a ViT with Epos = 0 scored 60.40 % on both the original and the shuffled test sets, and the largest logit difference after permuting patches was about 5 × 10⁻⁷ (numerical noise only).

### 8.2 Honest observation: my result differs from the textbook expectation
The lab text expects the ViT to drop more. In my run the **CNN dropped more** (−28.0 %) than the ViT (−4.6 %). I report this as measured and explain it below; the textbook idea is still the right way to reason about *large, well-trained* ViTs.

1. **Compare the accuracy drop.** The CNN fell from 74.0 % to 46.0 %, and the ViT from 64.4 % to 59.8 %. Reasons for this result:
   * **The CNN head is position-specific.** My CNN ends with `Flatten → Linear(128·4·4, 4)`, so every spatial position of the 4×4 feature map has its own weights. When blocks are moved, features land at positions where the head does not expect them. A CNN with global average pooling would be more robust.
   * **Shuffling creates false edges.** Block borders put unrelated content side by side, so the convolutions fire on artificial edges and corners that were never in the training images.
   * **My mini-ViT behaves close to a "bag of patches".** With only 2,000 images it learned weak positional information. The Epos = 0 ablation (60.4 %) is close to the full ViT (64.4 %), so positional embeddings added only about 4 points. The classifier mostly uses *what* the patches look like (colour, texture), not *where* they are.
   * **The shuffle blocks align with the patch grid.** Blocks are 8×8 pixels and patches are 4×4, so every 8×8 block contains exactly four whole patches. Shuffling therefore only reorders whole patch tokens and never cuts through a patch. For a ViT this is a pure token permutation, which hurts little when positions are barely used.
   * **Overfitting of the CNN.** CNN train accuracy was 90.7 % against 74.0 % test, so it fits layout details of the training images that no longer hold after shuffling.
2. **Parameters and time.** The CNN has about 4.8× more parameters (101,444 vs 20,964). Most are in the convolution layers (32→64→128 channels, 3×3) and the flattened linear head (2,048 × 4). It also took longer (66.6 s vs 34.5 s) because convolutions on 32×32 maps with many channels cost more compute on CPU than a small D = 32 transformer on 65 tokens. Larger ViTs are usually the heavier ones; this tiny one is not.
3. **Single run.** One seed and one shuffle were used, and a test set of 500 images gives about ±2 % noise, so the 4.6 % ViT drop is small but the 28 % CNN drop is clearly real.

### 8.3 Part 3 conceptual questions (answers)

**Q1. The inductive bias trap.**
Textbook explanation: a CNN uses small local receptive fields with shared weights, so it mostly reads local texture and colour, which survives block shuffling (texture bias). A ViT uses global self-attention plus positional embeddings, so it relies on global layout and shape (spatial/shape bias); shuffling breaks the layout, so a *well-trained* ViT drops sharply.
In my experiment the order was reversed (CNN −28.0 %, ViT −4.6 %). Reasons: the flattened linear head ties the CNN to positions, block borders create false edges, and my small ViT trained on 2,000 images learned little positional structure, so it acts like a bag of patches. The concept (local texture vs global layout) is correct; the strength of each effect depends on architecture details (pooling vs flatten) and on training data size.

**Q2. Small-data regime bottleneck.**
A ViT has very few built-in assumptions about images, so it must learn from data what "nearby" means and that a pattern can appear anywhere. With 2,000 images it cannot learn this well (my ViT reached 64.4 % vs 74.0 % for the CNN). Two spatial inductive biases built into a CNN that a ViT must learn from data: (1) **locality** – each neuron sees only a small neighbourhood, so nearby pixels are processed together; (2) **translation equivariance via weight sharing** – the same kernel is applied at every position, so a feature is detected wherever it appears.

**Q3. Ablating positional embeddings (Epos = 0).**
Without positional embeddings, a ViT treats its patches as a **set, not an ordered sequence**. Self-attention is permutation-equivariant and the CLS readout makes the output **permutation-invariant**: f(x_π(1), …, x_π(N)) = f(x_1, …, x_N) for any permutation π. My experiment confirms it: accuracy was identical (60.40 % and 60.40 %) on original and shuffled images, and the logit difference was about 5 × 10⁻⁷. Sets have no order; sequences do, and Epos is the only thing that injects order. That is why accuracy stays high on texture-dominated data.

**Q4. Quadratic memory scaling.**
* Tokens at 32×32 with 4×4 patches: (32/4)² = 64. At 64×64: (64/4)² = **256 patch tokens** (257 with the CLS token).
* The attention matrix QKᵀ is N × N: 64² = 4,096 entries before and 256² = 65,536 after.
* Factor = 65,536 / 4,096 = **16**. Derivation: doubling the side length gives 2² = 4 times more tokens, and attention memory grows as N², so 4² = 16 (with CLS: 257²/65² ≈ 15.6, about 16). This is why ViTs become expensive at high resolution.

### 8.4 Conclusion
The CNN reached the higher accuracy on clean images (74.0 % vs 64.4 %), which agrees with the small-data theory. On shuffled images the CNN lost 28.0 % and the ViT only 4.6 %, which is the opposite of the usual expectation. The causes are the position-specific linear head of my CNN, false edges at block borders and the weak positional learning of a tiny ViT. The Epos = 0 test proves that without positional embeddings a ViT is exactly permutation-invariant. Seed used: 27 (d1 = 2, d2 = 7).
