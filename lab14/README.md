# Multi-Scale Ulcer Localization and Detection Under Specular Reflections

Computer Vision — Final Lab Assessment · **Dua e Zainab** · Seed 27

Comparative evaluation of three detection paradigms on an ulcer dataset with three embedded failure modes (tiny lesions, specular glare, clustered/overlapping lesions):

1. **Classical ML** — multi-scale sliding window + HOG + LBP + colour histogram → SVM (+ one round of hard-negative mining)
2. **Deep CNN** — YOLOv8s (PAN-FPN neck)
3. **Vision Transformer** — RT-DETR-L (object queries, Hungarian matching, no NMS)

> **Note on data:** all numbers below come from a **synthetic** dataset generated inside the notebook (300 train / 60 val / 60 test images, ≈33 % tiny ulcers, glare spots, clustered lesions). They show the pipeline working, not clinical performance. Swap in a real YOLO-format dataset (`DATA_MODE = "real"`) to reproduce on real data.

## Results at a glance

| Detector paradigm | mAP@0.50 | mAP@0.50:0.95 | AP_small | AP_large | FP / image | FPS (T4) |
|---|---|---|---|---|---|---|
| Classical ML (Sliding Window + HOG/SVM) | 0.785 | 0.287 | 0.229 | 0.313 | 1.717 | 0.20 (1 CPU core) |
| Deep CNN (YOLOv8s) | **0.986** | **0.893** | **0.807** | 0.930 | **0.033** | **61.4** |
| Vision Transformer (RT-DETR-L) | 0.947 | 0.886 | 0.776 | **0.939** | 0.450 | 28.8 |

**Hard-negative mining (classical SVM):** precision 0.168 → 0.500, false positives/image 8.15 → 1.72, glare-induced false positives 26 → 19.

**Convergence:** YOLOv8 reached 90 % of its best val mAP@0.5 in 6 epochs, RT-DETR in 36.

**Clinical operating point (YOLOv8):** highest confidence threshold keeping ≥ 90 % sensitivity is 0.80 (sensitivity 0.902, small-lesion sensitivity 0.865, 0 FP/image on this synthetic test set).

## Repository contents

- `Ulcer_Detection_Final_Lab.ipynb` — full reproducible notebook (run on Colab with a T4 GPU)
- `README.md` — this write-up (generated from the executed notebook; long training logs shortened)
- `images/` — figures

## Full walkthrough (from the notebook)


# Computer Vision — Final Lab Assessment
## Multi-Scale Ulcer Localization and Detection Under Specular Reflections
**Name:** Dua e Zainab  |  **Reg. No.:** FA34-BAI-027  |  **Seed:** 27

Pipeline: **Stage 1** Sliding-window HOG+LBP+Colour → SVM (+ hard-negative mining) → **Stage 2** YOLOv8 (CNN, PAN-FPN) → **Stage 3** RT-DETR (Transformer, set prediction) → **Stage 4** hand-verified IoU / GIoU / NMS → benchmark table, failure analysis, written answers.

### How to run (Colab, GPU runtime: *Runtime → Change runtime type → T4 GPU*)
1. Run cells top to bottom.
2. `DATA_MODE = "synthetic"` generates a dataset that contains the **three traps** (≈25 % tiny ulcers, specular glare, clustered/overlapping lesions) so the whole notebook runs end to end.
3. For your **real dataset** set `DATA_MODE = "real"` and `REAL_ROOT`; it must be in YOLO format:
```
REAL_ROOT/images/{train,val,test}/*.jpg     REAL_ROOT/labels/{train,val,test}/*.txt   (class cx cy w h, normalised)
```
Everything else (metrics, glare-FP counting, tables, plots) works unchanged.

```python
!pip -q install ultralytics scikit-image scikit-learn opencv-python-headless joblib pandas matplotlib tqdm
```

```python
import os, random, time, math, warnings
from pathlib import Path
import numpy as np, cv2, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

SEED = 27
random.seed(SEED); np.random.seed(SEED)

# ---------------- configuration ----------------
DATA_MODE   = "synthetic"                 # "synthetic" | "real"
REAL_ROOT   = "/content/ulcer_dataset"    # used only if DATA_MODE == "real"
WORK        = Path(os.environ.get("WORK_DIR", "/content"))
ROOT        = (WORK / "ulcer_synth") if DATA_MODE == "synthetic" else Path(REAL_ROOT)
RUNS        = WORK / "runs"
IMG         = 256                         # synthetic image size
N_TRAIN, N_VAL, N_TEST = 300, 60, 60
N_MINE      = 80                          # train images scanned for hard-negative mining
SMALL_AREA  = 32 * 32                     # "tiny / small" = area < 32x32 px
YOLO_EPOCHS, RTDETR_EPOCHS = 60, 60
OP_CONF     = 0.25                        # operating confidence for CNN / transformer
NMS_IOU     = 0.50                        # CNN / hand-verification NMS threshold
CLS_NMS_IOU = 0.30                        # NMS threshold for the sliding-window SVM (many overlapping windows)
GLARE_V     = 238                         # a pixel is "specular" if min(B,G,R) >= this
GLARE_FRAC  = 0.02                        # a box is a "glare box" if >=2% of its pixels are specular
print("ROOT:", ROOT)
```

Output:
```text
ROOT: /content/ulcer_synth
```

## 0. Dataset (with the three embedded traps)
The generator below draws pink tissue with vignette + noise, then pale ulcers with a dark rim (**≈30 % tiny (<32×32)**), **bright saturated glare spots** (some placed on ulcer edges so they mimic pale boundaries), and **clusters of 2–3 overlapping ulcers**.

```python
def smooth_noise(rng, S, sig):
    n = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), sig)
    return n / (n.std() + 1e-6)

def tissue(rng, S):
    col = np.array([125, 115, 200], np.float32)                      # BGR pink-red
    t = (smooth_noise(rng, S, 14) * 14 + smooth_noise(rng, S, 3) * 5)[..., None] * np.array([0.7, 0.8, 1.0], np.float32)
    yy, xx = np.mgrid[:S, :S]; r = np.clip(np.hypot(yy - S / 2, xx - S / 2) / (S / 2), 0, 1)
    return (col + t) * (1 - 0.35 * r ** 2)[..., None]

def ellipse_bbox(cx, cy, w, h, ang):
    a = math.radians(ang)
    hx = math.hypot(w / 2 * math.cos(a), h / 2 * math.sin(a))
    hy = math.hypot(w / 2 * math.sin(a), h / 2 * math.cos(a))
    return [cx - hx, cy - hy, cx + hx, cy + hy]

def paint_ulcer(img, cx, cy, w, h, ang):
    S = img.shape[0]; m = np.zeros((S, S), np.float32)
    cv2.ellipse(m, (int(cx), int(cy)), (max(2, int(w / 2)), max(2, int(h / 2))), ang, 0, 360, 1.0, -1)
    soft = cv2.GaussianBlur(m, (0, 0), max(0.7, min(w, h) / 10))
    ring = cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)) - m, (0, 0), 1.0)
    col = np.array([188, 205, 215], np.float32)                      # pale, max 215 < glare threshold
    img[:] = img * (1 - 0.85 * soft[..., None]) + col * 0.85 * soft[..., None] - 35 * ring[..., None]

def paint_glare(img, cx, cy, r):
    S = img.shape[0]; m = np.zeros((S, S), np.float32)
    cv2.circle(m, (int(cx), int(cy)), int(r), 1.0, -1)
    g = np.clip(cv2.GaussianBlur(m, (0, 0), 0.8) * 1.3, 0, 1)
    img[:] = img * (1 - g[..., None]) + 255 * g[..., None]

def make_sample(rng):
    S = IMG; img = tissue(rng, S); boxes = []
    kind = rng.choice(["single", "cluster", "multi", "glare_only"], p=[.35, .30, .25, .10])
    def size():
        if rng.random() < 0.30: return rng.uniform(10, 27), rng.uniform(10, 27)      # tiny
        return rng.uniform(38, 90), rng.uniform(34, 80)                              # large
    def place(cx, cy, w, h):
        ang = rng.uniform(0, 180); b = ellipse_bbox(cx, cy, w, h, ang)
        if b[0] < 2 or b[1] < 2 or b[2] > S - 2 or b[3] > S - 2: return False
        paint_ulcer(img, cx, cy, w, h, ang); boxes.append(b); return True
    def free_place():
        for _ in range(50):
            w, h = size()
            if place(rng.uniform(w, S - w), rng.uniform(h, S - h), w, h): return (boxes[-1], w, h)
        return None
    if kind == "single": free_place()
    elif kind == "multi":
        for _ in range(rng.integers(2, 5)): free_place()
    elif kind == "cluster":
        a = free_place()
        if a:
            b0, w0, h0 = a; cx0, cy0 = (b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2
            for _ in range(rng.integers(1, 3)):                                      # 1-2 touching/overlapping neighbours
                for _ in range(30):
                    w, h = size(); th = rng.uniform(0, 2 * math.pi)
                    d = rng.uniform(0.55, 0.85) * (max(w0, h0) / 2 + max(w, h) / 2)
                    if place(cx0 + d * math.cos(th), cy0 + d * math.sin(th), w, h): break
    # specular glare: random + some on ulcer edges (mimic pale boundary)
    for _ in range(rng.integers(1, 5)):
        if boxes and rng.random() < 0.5:
            b = boxes[rng.integers(len(boxes))]; cx = rng.choice([b[0], b[2]]); cy = rng.uniform(b[1], b[3])
        else: cx, cy = rng.uniform(8, S - 8), rng.uniform(8, S - 8)
        paint_glare(img, cx, cy, rng.uniform(2, 6))
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img, [[max(0, b[0]), max(0, b[1]), min(S, b[2]), min(S, b[3])] for b in boxes]

def write_split(name, n, rng):
    (ROOT / "images" / name).mkdir(parents=True, exist_ok=True); (ROOT / "labels" / name).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img, boxes = make_sample(rng); S = IMG
        cv2.imwrite(str(ROOT / "images" / name / f"{name}_{i:04d}.png"), img)
        lines = [f"0 {(b[0]+b[2])/2/S:.6f} {(b[1]+b[3])/2/S:.6f} {(b[2]-b[0])/S:.6f} {(b[3]-b[1])/S:.6f}" for b in boxes]
        (ROOT / "labels" / name / f"{name}_{i:04d}.txt").write_text("\n".join(lines))

if DATA_MODE == "synthetic" and not (ROOT / "images" / "test").exists():
    rng = np.random.default_rng(SEED)
    for nm, n in [("train", N_TRAIN), ("val", N_VAL), ("test", N_TEST)]: write_split(nm, n, rng)

# ultralytics YAML (works for both modes)
has_test = (ROOT / "images" / "test").exists()
(ROOT / "ulcer.yaml").write_text(
    f"path: {ROOT}\ntrain: images/train\nval: images/val\ntest: images/{'test' if has_test else 'val'}\nnames:\n  0: ulcer\n")
YAML = ROOT / "ulcer.yaml"

def load_split(split):
    paths = sorted(p for p in (ROOT / "images" / split).glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    items = []
    for p in paths:
        H, W = cv2.imread(str(p)).shape[:2]; g = []
        lf = ROOT / "labels" / split / (p.stem + ".txt")
        if lf.exists():
            for line in lf.read_text().strip().splitlines():
                v = line.split()
                if len(v) < 5: continue
                _, cx, cy, w, h = map(float, v[:5]); g.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
        items.append((p, np.array(g, np.float32).reshape(-1, 4)))
    return items

train, val, test = load_split("train"), load_split("val"), load_split("test" if has_test else "val")
allg = np.vstack([g for _, g in train if len(g)])
area = (allg[:, 2] - allg[:, 0]) * (allg[:, 3] - allg[:, 1])
print(f"train/val/test images: {len(train)}/{len(val)}/{len(test)}")
print(f"train ulcers: {len(allg)} | tiny (<32x32 px): {100*(area<SMALL_AREA).mean():.1f}% | median area {np.median(area):.0f} px^2")
```

Output:
```text
train/val/test images: 300/60/60
train ulcers: 569 | tiny (<32x32 px): 33.2% | median area 2780 px^2
```

## 1. Shared utilities: IoU, NMS, glare detector, COCO-style AP
One evaluator is used for **all three detectors**, so the comparison table is apples-to-apples. `AP_small` = GT area < 32², `AP_large` = GT area ≥ 32² (AP averaged over IoU 0.50:0.95; predictions matching ignored GT are ignored, as in COCO).

**Glare false positive** = a false positive (IoU < 0.3 with every GT) whose box contains ≥ 2 % saturated pixels (min(B,G,R) ≥ 238).

```python
def box_area(b):
    b = np.asarray(b, float); return np.maximum(0, b[..., 2] - b[..., 0]) * np.maximum(0, b[..., 3] - b[..., 1])

def iou_mat(A, B):
    A = np.asarray(A, float).reshape(-1, 4); B = np.asarray(B, float).reshape(-1, 4)
    x1 = np.maximum(A[:, None, 0], B[None, :, 0]); y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2]); y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    union = box_area(A)[:, None] + box_area(B)[None, :] - inter
    return inter / np.maximum(union, 1e-9)

def iou_one(a, b): return float(iou_mat(np.array(a)[None], np.array(b)[None])[0, 0])

def nms_np(boxes, scores, thr):
    """Greedy NMS: suppress boxes whose IoU with a higher-scoring kept box is > thr."""
    order = np.argsort(-scores); keep = []
    while len(order):
        i = order[0]; keep.append(i)
        if len(order) == 1: break
        ious = iou_mat(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= thr]
    return keep

def glare_fraction(img, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(img.shape[1], max(x2, x1 + 1)), min(img.shape[0], max(y2, y1 + 1))
    crop = img[y1:y2, x1:x2]
    return float((crop.min(axis=2) >= GLARE_V).mean()) if crop.size else 0.0

def ap_single(preds, gts, thr, rng=(0, np.inf)):
    lo, hi = rng; infos = []; n_pos = 0
    for g in gts:
        a = box_area(g) if len(g) else np.zeros(0)
        ign = ~((a >= lo) & (a < hi)); infos.append((ign, np.zeros(len(g), bool))); n_pos += int((~ign).sum())
    if n_pos == 0: return float("nan")
    recs = sorted(((float(r[4]), i, r[:4]) for i, p in enumerate(preds) for r in p), key=lambda t: -t[0])
    tps, fps = [], []
    for s, i, b in recs:
        g = gts[i]; ign, used = infos[i]
        if len(g):
            ious = np.where(used, -1, iou_mat(b[None], g)[0]); cand = np.where(ious >= thr)[0]
            if len(cand):
                non = [j for j in cand if not ign[j]]
                if non:
                    j = max(non, key=lambda k: ious[k]); used[j] = True; tps.append(1); fps.append(0); continue
                j = max(cand, key=lambda k: ious[k]); used[j] = True; continue          # matched an ignored GT
        if lo <= float(box_area(b)) < hi: tps.append(0); fps.append(1)
    if not tps: return 0.0
    tp, fp = np.cumsum(tps), np.cumsum(fps); rec = tp / n_pos; prec = tp / np.maximum(tp + fp, 1e-9)
    env = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.mean([env[k] if k < len(env) else 0 for k in idx]))

THRS = np.arange(0.5, 0.96, 0.05)
def ap_range(preds, gts, rng=(0, np.inf), thrs=THRS):
    v = [ap_single(preds, gts, t, rng) for t in thrs]; return float(np.nanmean(v))

def summarize(preds, gts):
    return dict(mAP50=ap_single(preds, gts, 0.5), mAP50_95=ap_range(preds, gts),
                AP_small=ap_range(preds, gts, (0, SMALL_AREA)), AP_large=ap_range(preds, gts, (SMALL_AREA, np.inf)))

def match_gt(p, g, conf, iou_thr=0.5):
    """Greedy match at a confidence threshold -> (matched_gt_mask, tp_flags_per_kept_pred, kept_preds)."""
    p = p[p[:, 4] >= conf] if len(p) else p.reshape(0, 5)
    p = p[np.argsort(-p[:, 4])] if len(p) else p
    matched = np.zeros(len(g), bool); flags = []
    for r in p:
        if len(g):
            ious = np.where(matched, -1, iou_mat(r[None, :4], g)[0])
            if ious.max() >= iou_thr: matched[ious.argmax()] = True; flags.append(True); continue
        flags.append(False)
    return matched, np.array(flags, bool), p

def op_stats(preds, items, conf, iou_thr=0.5):
    TP = FP = FN = GFP = 0; sm_tot = sm_hit = 0
    for p, (path, g) in zip(preds, items):
        matched, flags, kept = match_gt(p, g, conf, iou_thr); TP += int(flags.sum()); FN += int((~matched).sum())
        if len(g):
            sm = box_area(g) < SMALL_AREA; sm_tot += int(sm.sum()); sm_hit += int((matched & sm).sum())
        img = None
        for r, f in zip(kept, flags):
            if f: continue
            FP += 1
            if (iou_mat(r[None, :4], g).max() if len(g) else 0) < 0.3:
                img = cv2.imread(str(path)) if img is None else img
                if glare_fraction(img, r[:4]) >= GLARE_FRAC: GFP += 1
    return dict(TP=TP, FP=FP, FN=FN, glare_FP=GFP, precision=TP / max(TP + FP, 1), recall=TP / max(TP + FN, 1),
                small_recall=sm_hit / max(sm_tot, 1), FP_per_img=FP / len(items))

test_paths = [p for p, _ in test]; test_gts = [g for _, g in test]
print("utilities ready")
```

Output:
```text
utilities ready
```

## Stage 1 — Classical detector: multi-scale sliding window + HOG + LBP + colour histogram → SVM
* Positives = ground-truth ulcer crops (+ horizontal flips). Negatives = healthy tissue **and glare regions**.
* Descriptor = HOG (9 orient., 8×8 cells) ⊕ uniform-LBP histogram (10 bins) ⊕ HSV colour histogram (3×8 bins).
* Detector = 32×32 window slid over an **image pyramid** (scales 1.5 → 0.25), greedy NMS.
* Then **one round of hard-negative mining**: run the detector on training images, add every false positive as a negative, retrain, re-evaluate.

```python
from skimage.feature import hog, local_binary_pattern
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed

WIN = 32
SCALES = (1.5, 1.0, 0.7, 0.5, 0.35, 0.25)

def describe(patch):
    p = patch if patch.shape[:2] == (WIN, WIN) else cv2.resize(patch, (WIN, WIN), interpolation=cv2.INTER_AREA if patch.shape[0] > WIN else cv2.INTER_LINEAR)
    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    h = hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
    lbp = local_binary_pattern(g, 8, 1, "uniform"); lh = np.histogram(lbp, bins=10, range=(0, 10))[0].astype(float); lh /= lh.sum()
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    ch = np.concatenate([np.histogram(hsv[..., k], bins=8, range=(0, 180 if k == 0 else 256))[0] for k in range(3)]).astype(float); ch /= ch.sum()
    return np.concatenate([h, lh, ch])

def crop(img, b):
    x1, y1, x2, y2 = [int(round(v)) for v in b]; x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], max(x2, x1 + 4)), min(img.shape[0], max(y2, y1 + 4)); return img[y1:y2, x1:x2]

def specular_boxes(img, min_px=4):
    m = (img.min(axis=2) >= GLARE_V).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    return [c for c, s in zip(cent[1:], stats[1:]) if s[4] >= min_px]

def collect(items, rng, n_rand=6):
    pos, neg_h, neg_g = [], [], []
    for path, g in items:
        img = cv2.imread(str(path)); H, W = img.shape[:2]
        for b in g:
            c = crop(img, b); pos += [describe(c), describe(cv2.flip(c, 1))]
        n_ok = tries = 0
        while n_ok < n_rand and tries < n_rand * 8:
            tries += 1
            s = rng.uniform(16, 90); x, y = rng.uniform(0, W - s), rng.uniform(0, H - s); b = [x, y, x + s, y + s]
            if len(g) and iou_mat(np.array(b)[None], g).max() >= 0.1: continue
            if glare_fraction(img, b) >= GLARE_FRAC: continue
            neg_h.append(describe(crop(img, b))); n_ok += 1
        for cx, cy in specular_boxes(img):                                  # glare negatives
            s = rng.choice([20, 28, 36, 48]); b = [cx - s / 2 + rng.uniform(-6, 6), cy - s / 2 + rng.uniform(-6, 6)]; b = b + [b[0] + s, b[1] + s]
            if len(g) and iou_mat(np.array(b)[None], g).max() >= 0.1: continue
            neg_g.append(describe(crop(img, b)))
    return pos, neg_h, neg_g

def fit_svm(Xp, Xn):
    X = np.vstack([Xp, Xn]); y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
    sc = StandardScaler().fit(X)
    clf = LinearSVC(C=0.05, class_weight="balanced", max_iter=5000, random_state=SEED).fit(sc.transform(X), y)
    return sc, clf

rs = np.random.default_rng(SEED)
t0 = time.time()
pos_f, negh_f, negg_f = collect(train, rs)
print(f"positives {len(pos_f)} | healthy negatives {len(negh_f)} | glare negatives {len(negg_f)} | feature dim {len(pos_f[0])} | {time.time()-t0:.1f}s")
sc0, clf0 = fit_svm(np.array(pos_f), np.array(negh_f + negg_f))
vp, vh, vg = collect(val, np.random.default_rng(SEED + 1))
Xv = np.vstack([vp, vh, vg]); yv = np.r_[np.ones(len(vp)), np.zeros(len(vh) + len(vg))]
print(f"held-out PATCH accuracy: {(clf0.predict(sc0.transform(Xv)) == yv).mean():.3f}")
```

Output:
```text
positives 1138 | healthy negatives 1800 | glare negatives 507 | feature dim 358 | 7.1s
held-out PATCH accuracy: 0.997
```

```python
def detect_one(path, sc, clf, thr=-0.5, stride=8):
    img = cv2.imread(str(path)); B, S = [], []
    for s in SCALES:
        im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
        H, W = im.shape[:2]
        if min(H, W) < WIN: continue
        pos = [(x, y) for y in range(0, H - WIN + 1, stride) for x in range(0, W - WIN + 1, stride)]
        F = np.array([describe(im[y:y + WIN, x:x + WIN]) for x, y in pos])
        d = clf.decision_function(sc.transform(F))
        for (x, y), v in zip(pos, d):
            if v > thr: B.append([x / s, y / s, (x + WIN) / s, (y + WIN) / s]); S.append(v)
    if not B: return np.zeros((0, 5))
    B, S = np.array(B), np.array(S); keep = nms_np(B, S, CLS_NMS_IOU)
    return np.hstack([B[keep], S[keep, None]])

def detect_many(items, sc, clf, **kw):
    return Parallel(n_jobs=-1)(delayed(detect_one)(p, sc, clf, **kw) for p, _ in items)

t0 = time.time(); preds_c0 = detect_many(test, sc0, clf0); print(f"detection on {len(test)} test images: {time.time()-t0:.0f}s")
CLS_OP = 0.0   # SVM decision threshold used for the operating point
before = op_stats(preds_c0, test, CLS_OP); before.update(summarize(preds_c0, test_gts))
print("BEFORE hard-negative mining:", {k: round(v, 3) for k, v in before.items()})
```

Output:
```text
detection on 60 test images: 284s
BEFORE hard-negative mining: {'TP': 99, 'FP': 489, 'FN': 23, 'glare_FP': 26, 'precision': 0.168, 'recall': 0.811, 'small_recall': 0.703, 'FP_per_img': 8.15, 'mAP50': 0.748, 'mAP50_95': 0.302, 'AP_small': 0.26, 'AP_large': 0.328}
```

```python
# ---------------- one round of HARD NEGATIVE MINING ----------------
mine = train[:N_MINE]
mine_preds = detect_many(mine, sc0, clf0, thr=CLS_OP)
hard, n_glare_mined = [], 0
for (path, g), p in zip(mine, mine_preds):
    img = cv2.imread(str(path))
    for r in p:
        if len(g) and iou_mat(r[None, :4], g).max() >= 0.3: continue           # not a pure false positive
        hard.append(describe(crop(img, r[:4])))
        n_glare_mined += glare_fraction(img, r[:4]) >= GLARE_FRAC
print(f"mined {len(hard)} hard negatives from {len(mine)} train images ({n_glare_mined} contain specular glare)")

sc1, clf1 = fit_svm(np.array(pos_f), np.array(negh_f + negg_f + hard))
preds_c1 = detect_many(test, sc1, clf1)
after = op_stats(preds_c1, test, CLS_OP); after.update(summarize(preds_c1, test_gts))

hnm = pd.DataFrame({"before HNM": before, "after HNM": after}).T[["TP", "FP", "glare_FP", "FN", "precision", "recall", "FP_per_img", "mAP50", "mAP50_95", "AP_small"]]
display(hnm.round(3))
print(f"\nGlare-induced false positives: {before['glare_FP']} -> {after['glare_FP']}   |   precision {before['precision']:.3f} -> {after['precision']:.3f}")

# classical speed (single process, 5 images)
t0 = time.time(); [detect_one(p, sc1, clf1) for p, _ in test[:5]]; FPS_CLASSICAL = 5 / (time.time() - t0)
preds_classical = preds_c1
print(f"classical FPS (1 core): {FPS_CLASSICAL:.2f}")
```

Output:
```text
mined 510 hard negatives from 80 train images (38 contain specular glare)
```

```text
               TP     FP  glare_FP    FN  precision  recall  FP_per_img  \
before HNM   99.0  489.0      26.0  23.0      0.168   0.811       8.150   
after HNM   103.0  103.0      19.0  19.0      0.500   0.844       1.717   

            mAP50  mAP50_95  AP_small  
before HNM  0.748     0.302     0.260  
after HNM   0.785     0.287     0.229  
```

Output:
```text
Glare-induced false positives: 26 -> 19   |   precision 0.168 -> 0.500
classical FPS (1 core): 0.20
```

## Stage 2 — Deep CNN detector: YOLOv8 (CSP backbone + PAN-FPN neck, anchor-free)
Multi-scale handling: the **multi-level FPN/PAN neck (P3/P4/P5)** gives high-resolution maps for tiny lesions; training uses **Mosaic** (4 images/tile → small objects appear at many scales), random **scale** jitter, flips and HSV jitter. Training images are up-scaled to `imgsz=512` so a 20 px lesion is ~40 px.
> Ultralytics' `copy_paste` only acts when segmentation masks exist; with box-only labels Mosaic + scale jitter provide the multi-scale effect.

```python
import torch
from ultralytics import YOLO, RTDETR
DEV = 0 if torch.cuda.is_available() else "cpu"
print("device:", DEV)

yolo = YOLO("yolov8s.pt")
yolo.train(data=str(YAML), epochs=YOLO_EPOCHS, imgsz=512, batch=16, seed=SEED, deterministic=True, workers=2,
           mosaic=1.0, close_mosaic=10, scale=0.5, copy_paste=0.3, fliplr=0.5, hsv_v=0.4,
           project=str(RUNS), name="yolov8s_ulcer", exist_ok=True, plots=True, patience=YOLO_EPOCHS, device=DEV)
YOLO_DIR = Path(yolo.trainer.save_dir); print(YOLO_DIR)
```

Output:
```text
Creating new Ultralytics Settings v0.0.8 file ✅ 
View Ultralytics Settings with 'yolo settings' or at '/root/.config/Ultralytics/settings.json'
... (training log truncated; see notebook) ...
Optimizer stripped from /content/runs/yolov8s_ulcer/weights/best.pt, 22.5MB
Validating /content/runs/yolov8s_ulcer/weights/best.pt...
Ultralytics 8.4.231 🚀 Python-3.13.18 torch-2.14.1+cu130 CUDA:0 (Tesla T4, 14913MiB)
Model summary (fused): 72 layers, 11,125,971 parameters, 0 gradients, 28.4 GFLOPs
                   all         60        107      0.991      0.999          1      0.961
Speed: 0.2ms preprocess, 7.1ms inference, 0.0ms loss, 0.4ms postprocess per image
Results saved to /content/runs/yolov8s_ulcer
/content/runs/yolov8s_ulcer
```

```python
def predict_ultra(model, paths, conf=0.001, iou=0.5, imgsz=512):
    model.predict(str(paths[0]), imgsz=imgsz, verbose=False, device=DEV)            # warm-up
    out, t0 = [], time.time()
    for p in paths:
        r = model.predict(str(p), conf=conf, iou=iou, imgsz=imgsz, verbose=False, max_det=100, device=DEV)[0]
        b = r.boxes
        out.append(np.hstack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]]) if len(b) else np.zeros((0, 5)))
    return out, len(paths) / (time.time() - t0)

yolo_best = YOLO(YOLO_DIR / "weights" / "best.pt")
preds_yolo, FPS_YOLO = predict_ultra(yolo_best, test_paths, iou=NMS_IOU)
m = summarize(preds_yolo, test_gts); o = op_stats(preds_yolo, test, OP_CONF)
print({k: round(v, 3) for k, v in {**m, **o}.items()}, f"FPS={FPS_YOLO:.1f}")
print(f"\nYOLOv8  mAP50={m['mAP50']:.3f} | AP_small={m['AP_small']:.3f} vs AP_large={m['AP_large']:.3f}  (gap {m['AP_large']-m['AP_small']:.3f})")
```

Output:
```text
{'mAP50': 0.986, 'mAP50_95': 0.893, 'AP_small': 0.807, 'AP_large': 0.93, 'TP': 117, 'FP': 2, 'FN': 5, 'glare_FP': 0, 'precision': 0.983, 'recall': 0.959, 'small_recall': 0.973, 'FP_per_img': 0.033} FPS=61.4
YOLOv8  mAP50=0.986 | AP_small=0.807 vs AP_large=0.930  (gap 0.123)
```

## Stage 3 — Vision-Transformer detector: RT-DETR (set prediction with object queries, no anchors, no NMS)
Same data, same image size. DETR-style models are slower to converge, so AdamW with a small LR is used. Predictions are taken **without NMS** (one-to-one Hungarian-trained queries).

```python
rtdetr = RTDETR("rtdetr-l.pt")
rtdetr.train(data=str(YAML), epochs=RTDETR_EPOCHS, imgsz=512, batch=8, seed=SEED, deterministic=True, workers=2,
             optimizer="AdamW", lr0=1e-4, mosaic=1.0, close_mosaic=10, scale=0.5, fliplr=0.5, hsv_v=0.4,
             project=str(RUNS), name="rtdetr_ulcer", exist_ok=True, plots=True, patience=RTDETR_EPOCHS, device=DEV)
RT_DIR = Path(rtdetr.trainer.save_dir); print(RT_DIR)
```

Output:
```text
Ultralytics 8.4.231 🚀 Python-3.13.18 torch-2.14.1+cu130 CUDA:0 (Tesla T4, 14913MiB)
engine/trainer: agnostic_nms=False, amp=True, angle=1.0, augment=False, auto_augment=randaugment, batch=8, bgr=0.0, box=7.5, cache=False, cfg=None, channels_last=None, classes=None, close_mosaic=10, cls=0.5, cls_pw=0.0, cls_remap=True, compile=False, conf=None, copy_paste=0.0, copy_paste_mode=flip, cos_lr=False, cutmix=0.0, data=/content/ulcer_synth/ulcer.yaml, degrees=0.0, deterministic=True, dev
... (training log truncated; see notebook) ...
Optimizer stripped from /content/runs/rtdetr_ulcer/weights/best.pt, 66.2MB
Validating /content/runs/rtdetr_ulcer/weights/best.pt...
Ultralytics 8.4.231 🚀 Python-3.13.18 torch-2.14.1+cu130 CUDA:0 (Tesla T4, 14913MiB)
rt-detr-l summary (fused): 315 layers, 31,985,795 parameters, 0 gradients, 105.3 GFLOPs
                   all         60        107      0.988          1      0.994      0.945
Speed: 0.8ms preprocess, 13.1ms inference, 0.0ms loss, 0.8ms postprocess per image
Results saved to /content/runs/rtdetr_ulcer
/content/runs/rtdetr_ulcer
```

```python
rt_best = RTDETR(RT_DIR / "weights" / "best.pt")
preds_rt, FPS_RT = predict_ultra(rt_best, test_paths)
m = summarize(preds_rt, test_gts); o = op_stats(preds_rt, test, OP_CONF)
print({k: round(v, 3) for k, v in {**m, **o}.items()}, f"FPS={FPS_RT:.1f}")
```

Output:
```text
{'mAP50': 0.947, 'mAP50_95': 0.886, 'AP_small': 0.776, 'AP_large': 0.939, 'TP': 117, 'FP': 27, 'FN': 5, 'glare_FP': 0, 'precision': 0.812, 'recall': 0.959, 'small_recall': 0.892, 'FP_per_img': 0.45} FPS=28.8
```

### Training curves and convergence comparison (box-regression loss, classification loss, validation mAP)

```python
def load_res(d):
    df = pd.read_csv(Path(d) / "results.csv"); df.columns = [c.strip() for c in df.columns]; return df

def plot_curves(df, title):
    reg = [c for c in df.columns if ("box" in c or "giou" in c or "l1" in c) and "loss" in c]
    cls = [c for c in df.columns if "cls" in c and "loss" in c]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    for c in reg: ax[0].plot(df["epoch"], df[c], label=c)
    for c in cls: ax[1].plot(df["epoch"], df[c], label=c)
    ax[2].plot(df["epoch"], df["metrics/mAP50(B)"], label="mAP@0.5"); ax[2].plot(df["epoch"], df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95")
    for a, t in zip(ax, ["Bounding-box regression loss", "Classification loss", "Validation mAP"]): a.set_title(f"{title}: {t}"); a.set_xlabel("epoch"); a.legend(fontsize=7)
    plt.tight_layout(); plt.show()

df_y, df_r = load_res(YOLO_DIR), load_res(RT_DIR)
plot_curves(df_y, "YOLOv8"); plot_curves(df_r, "RT-DETR")

# convergence head-to-head
plt.figure(figsize=(7, 4))
plt.plot(df_y["epoch"], df_y["metrics/mAP50(B)"], label="YOLOv8s"); plt.plot(df_r["epoch"], df_r["metrics/mAP50(B)"], label="RT-DETR-L")
plt.xlabel("epoch"); plt.ylabel("val mAP@0.5"); plt.title("Convergence: CNN vs Transformer"); plt.legend(); plt.grid(alpha=.3); plt.show()
def epochs_to(df, frac=0.9):
    s = df["metrics/mAP50(B)"]; return int(df["epoch"][s >= frac * s.max()].iloc[0])
def reg_std(df):   # stability: std of epoch-to-epoch change of the validation regression loss (second half of training)
    c = [c for c in df.columns if c.startswith("val/") and ("box" in c or "giou" in c)][0]; return float(df[c].diff().iloc[len(df)//2:].std()), c
print(f"epochs to reach 90% of best val mAP50 -> YOLOv8: {epochs_to(df_y)} | RT-DETR: {epochs_to(df_r)}")
print(f"val box-regression loss jitter (std of epoch-to-epoch change, 2nd half) -> YOLOv8: {reg_std(df_y)[0]:.4f} | RT-DETR: {reg_std(df_r)[0]:.4f}  (lower = more stable)")
```

![training_curves_yolov8](images/training_curves_yolov8.png)

![training_curves_rtdetr](images/training_curves_rtdetr.png)

![convergence_cnn_vs_transformer](images/convergence_cnn_vs_transformer.png)

Output:
```text
epochs to reach 90% of best val mAP50 -> YOLOv8: 6 | RT-DETR: 36
val box-regression loss jitter (std of epoch-to-epoch change, 2nd half) -> YOLOv8: 0.0099 | RT-DETR: 0.0080  (lower = more stable)
```

### Side-by-side qualitative comparison on ≥3 hard test images (clustered/overlapping ulcers and/or heavy specular glare)
Green = ground truth, red = classical SVM, orange = YOLOv8, magenta = RT-DETR (conf ≥ 0.25).

```python
def hardness(path, g):
    img = cv2.imread(str(path)); gl = int((img.min(axis=2) >= GLARE_V).sum())
    close = sum(iou_one(g[i], g[j]) > 0 for i in range(len(g)) for j in range(i + 1, len(g)))
    return 2 * (close > 0) + (gl >= 20) + 0.01 * close + gl / 1e5, close, gl

scored = sorted([(hardness(p, g), i) for i, (p, g) in enumerate(test) if len(g) >= 2], reverse=True)
sel = [i for _, i in scored[:4]]; print("selected test images:", [test[i][0].name for i in sel])

def draw(img, boxes, color, th=1):
    out = img.copy()
    for b in boxes: cv2.rectangle(out, tuple(int(v) for v in b[:2]), tuple(int(v) for v in b[2:4]), color, th)
    return out

def keep(p, conf): return p[p[:, 4] >= conf] if len(p) else p
cols = [("Ground truth", (0, 200, 0)), ("Classical HOG+SVM", (0, 0, 255)), ("YOLOv8 (CNN)", (0, 140, 255)), ("RT-DETR", (255, 0, 255))]
fig, ax = plt.subplots(len(sel), 4, figsize=(16, 4 * len(sel)))
for r, i in enumerate(sel):
    img = cv2.imread(str(test[i][0])); img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    sets = [test_gts[i], keep(preds_classical[i], CLS_OP), keep(preds_yolo[i], OP_CONF), keep(preds_rt[i], OP_CONF)]
    for c, ((name, col), bx) in enumerate(zip(cols, sets)):
        ax[r, c].imshow(cv2.cvtColor(draw(img, np.asarray(bx).reshape(-1, 5 if c else 4)[:, :4] * 2, col, 2), cv2.COLOR_BGR2RGB))
        ax[r, c].set_title(f"{name}  ({len(bx)} boxes)", fontsize=9); ax[r, c].axis("off")
plt.tight_layout(); plt.show()
```

Output:
```text
selected test images: ['test_0058.png', 'test_0006.png', 'test_0043.png', 'test_0046.png']
```

![qualitative_comparison](images/qualitative_comparison.png)

```python
# ---------------- Quantitative failure analysis ----------------
rows = []
for name, pr, conf in [("Classical SVM", preds_classical, CLS_OP), ("YOLOv8", preds_yolo, OP_CONF), ("RT-DETR", preds_rt, OP_CONF)]:
    o = op_stats(pr, test, conf)
    cl_tot = cl_hit = 0
    for p, (path, g) in zip(pr, test):                       # recall inside clustered images
        if len(g) >= 2 and sum(iou_one(g[i], g[j]) > 0 for i in range(len(g)) for j in range(i + 1, len(g))) > 0:
            matched, _, _ = match_gt(p, g, conf); cl_tot += len(g); cl_hit += int(matched.sum())
    rows.append(dict(detector=name, glare_FP=o["glare_FP"], total_FP=o["FP"], FN=o["FN"], recall_small=round(o["small_recall"], 3),
                     recall_clustered=round(cl_hit / max(cl_tot, 1), 3)))
failure_df = pd.DataFrame(rows).set_index("detector"); display(failure_df)
```

```text
               glare_FP  total_FP  FN  recall_small  recall_clustered
detector                                                             
Classical SVM        19       103  19         0.676             0.824
YOLOv8                0         2   5         0.973             0.945
RT-DETR               0        27   5         0.892             0.945
```

## Quantitative benchmark summary (test set, single evaluator for all three detectors)

```python
def row(name, preds, conf, fps):
    m = summarize(preds, test_gts); o = op_stats(preds, test, conf)
    return {"Detector Paradigm": name, "mAP@0.50": m["mAP50"], "mAP@0.50:0.95": m["mAP50_95"], "AP_small": m["AP_small"],
            "AP_large": m["AP_large"], "False Positives / Image": o["FP_per_img"], "Inference Speed (FPS)": fps}
bench = pd.DataFrame([row("Classical ML (Sliding Window + HOG/SVM)", preds_classical, CLS_OP, FPS_CLASSICAL),
                      row("Deep CNN Detector (YOLOv8s)", preds_yolo, OP_CONF, FPS_YOLO),
                      row("Vision Transformer Detector (RT-DETR-L)", preds_rt, OP_CONF, FPS_RT)]).set_index("Detector Paradigm")
display(bench.round(3)); bench.round(4).to_csv(WORK / "benchmark_summary.csv"); hnm.round(4).to_csv(WORK / "hard_negative_mining.csv")
```

```text
                                         mAP@0.50  mAP@0.50:0.95  AP_small  \
Detector Paradigm                                                            
Classical ML (Sliding Window + HOG/SVM)     0.785          0.287     0.229   
Deep CNN Detector (YOLOv8s)                 0.986          0.893     0.807   
Vision Transformer Detector (RT-DETR-L)     0.947          0.886     0.776   

                                         AP_large  False Positives / Image  \
Detector Paradigm                                                            
Classical ML (Sliding Window + HOG/SVM)     0.313                    1.717   
Deep CNN Detector (YOLOv8s)                 0.930                    0.033   
Vision Transformer Detector (RT-DETR-L)     0.939                    0.450   

                                         Inference Speed (FPS)  
Detector Paradigm                                               
Classical ML (Sliding Window + HOG/SVM)                  0.204  
Deep CNN Detector (YOLOv8s)                             61.363  
Vision Transformer Detector (RT-DETR-L)                 28.838  
```

## Stage 4 — Handwritten localization & NMS verification
### 4.1 Hand calculation (documented working)
Boxes are `(x1, y1, x2, y2)` in pixels.  **B_gt = (100, 100, 200, 200)**, **B1 = (120, 110, 220, 210)** (score 0.85), **B2 = (105, 95, 205, 195)** (score 0.92).

**IoU(B1, B_gt)**
* Intersection: x-overlap = min(220,200) − max(120,100) = 200 − 120 = **80**; y-overlap = min(210,200) − max(110,100) = 200 − 110 = **90** → I = 80 × 90 = **7200**
* Areas: A(B1) = 100 × 100 = 10 000; A(B_gt) = 100 × 100 = 10 000
* Union = 10 000 + 10 000 − 7200 = **12 800**
* **IoU = 7200 / 12 800 = 0.5625**

**GIoU(B1, B_gt)** = IoU − (|C| − |Union|) / |C|, where C is the smallest enclosing box
* C = (min(120,100), min(110,100), max(220,200), max(210,200)) = (100, 100, 220, 210) → |C| = 120 × 110 = **13 200**
* **GIoU = 0.5625 − (13 200 − 12 800)/13 200 = 0.5625 − 0.0303 = 0.5322**

**NMS (IoU threshold 0.50)**
1. Sort by score: B2 (0.92) > B1 (0.85). Keep **B2**.
2. IoU(B2, B1): I = (205−120) × (195−110) = 85 × 85 = 7225; U = 10 000 + 10 000 − 7225 = 12 775 → IoU = **0.5656 > 0.50** → **B1 is suppressed**.
3. Result: **B2 survives, B1 is suppressed.** (IoU(B2, B_gt) = 9025/10 975 = 0.8223, so the survivor is also the better localised box.)

### 4.2 Verification with code

```python
def giou_steps(b, g, name="B", verbose=True):
    ix1, iy1, ix2, iy2 = max(b[0], g[0]), max(b[1], g[1]), min(b[2], g[2]), min(b[3], g[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1); inter = iw * ih
    ab, ag = (b[2] - b[0]) * (b[3] - b[1]), (g[2] - g[0]) * (g[3] - g[1]); union = ab + ag - inter; iou = inter / union
    cx1, cy1, cx2, cy2 = min(b[0], g[0]), min(b[1], g[1]), max(b[2], g[2]), max(b[3], g[3]); C = (cx2 - cx1) * (cy2 - cy1)
    giou = iou - (C - union) / C
    if verbose:
        print(f"[{name} vs GT] overlap w={iw:.1f}, h={ih:.1f} -> inter={inter:.1f} | areas {ab:.1f}, {ag:.1f} | union={union:.1f}")
        print(f"   IoU = {inter:.1f}/{union:.1f} = {iou:.4f} | enclosing C = {C:.1f} | GIoU = {iou:.4f} - ({C:.1f}-{union:.1f})/{C:.1f} = {giou:.4f}")
    return iou, giou

def nms_steps(boxes, scores, thr=0.5):
    order = list(np.argsort(-np.array(scores))); kept, supp = [], []
    while order:
        i = order.pop(0); kept.append(i); rest = []
        for j in order:
            v = iou_one(boxes[i], boxes[j]); print(f"   IoU(B{i+1}, B{j+1}) = {v:.4f} {'> ' if v > thr else '<='} {thr} -> {'SUPPRESS' if v > thr else 'keep'} B{j+1}")
            (supp if v > thr else rest).append(j)
        order = rest
    return kept, supp

def verify(B1, B2, Bgt, s1, s2):
    giou_steps(B1, Bgt, "B1"); giou_steps(B2, Bgt, "B2")
    kept, supp = nms_steps([B1, B2], [s1, s2], NMS_IOU)
    print("   hand-coded NMS -> survives:", [f"B{k+1}" for k in kept], "| suppressed:", [f"B{k+1}" for k in supp])
    try:                                                   # cross-check with PyTorch / torchvision
        import torch, torchvision.ops as ops
        t = lambda b: torch.tensor([b], dtype=torch.float32)
        tv_iou = ops.box_iou(t(B1), t(Bgt)).item(); tv_giou = ops.generalized_box_iou(t(B1), t(Bgt)).item()
        tv_keep = ops.nms(torch.tensor([B1, B2], dtype=torch.float32), torch.tensor([s1, s2]), NMS_IOU).tolist()
        my_iou, my_giou = giou_steps(B1, Bgt, verbose=False)
        print(f"   torchvision: IoU={tv_iou:.4f} GIoU={tv_giou:.4f} NMS keeps idx {tv_keep}")
        assert abs(tv_iou - my_iou) < 1e-4 and abs(tv_giou - my_giou) < 1e-4 and sorted(tv_keep) == sorted(kept), "MISMATCH"
        print("   ✔ hand calculation == library output")
    except ImportError: print("   (torch not installed; skipped library cross-check)")

print("=== 4.2a Worked example from the written solution ===")
verify([120, 110, 220, 210], [105, 95, 205, 195], [100, 100, 200, 200], 0.85, 0.92)
```

Output:
```text
=== 4.2a Worked example from the written solution ===
[B1 vs GT] overlap w=80.0, h=90.0 -> inter=7200.0 | areas 10000.0, 10000.0 | union=12800.0
   IoU = 7200.0/12800.0 = 0.5625 | enclosing C = 13200.0 | GIoU = 0.5625 - (13200.0-12800.0)/13200.0 = 0.5322
[B2 vs GT] overlap w=95.0, h=95.0 -> inter=9025.0 | areas 10000.0, 10000.0 | union=10975.0
   IoU = 9025.0/10975.0 = 0.8223 | enclosing C = 11025.0 | GIoU = 0.8223 - (11025.0-10975.0)/11025.0 = 0.8178
   IoU(B2, B1) = 0.5656 >  0.5 -> SUPPRESS B1
   hand-coded NMS -> survives: ['B2'] | suppressed: ['B1']
   torchvision: IoU=0.5625 GIoU=0.5322 NMS keeps idx [1]
   ✔ hand calculation == library output
```

```python
# 4.2b Same procedure on REAL boxes from your test set (two YOLOv8 predictions + one ground-truth box)
done = False
for (path, g), p in zip(test, preds_yolo):
    p = keep(p, 0.05); p = p[np.argsort(-p[:, 4])] if len(p) else p
    for gt in g:
        near = [r for r in p if iou_one(r[:4], gt) > 0.3]
        if len(near) >= 2:
            print(f"=== 4.2b image {path.name} ===  B_gt = {np.round(gt,1).tolist()}")
            print("B1 =", np.round(near[0][:4], 1).tolist(), "score", round(float(near[0][4]), 3), "| B2 =", np.round(near[1][:4], 1).tolist(), "score", round(float(near[1][4]), 3))
            verify([float(v) for v in near[0][:4]], [float(v) for v in near[1][:4]], [float(v) for v in gt], float(near[0][4]), float(near[1][4]))
            done = True; break
    if done: break
if not done: print("No image with two overlapping YOLO predictions at conf>=0.05 – lower the threshold.")
```

Output:
```text
=== 4.2b image test_0002.png ===  B_gt = [140.39999389648438, 98.80000305175781, 158.0, 120.5]
B1 = [140.8000030517578, 100.0999984741211, 158.1999969482422, 119.69999694824219] score 0.866 | B2 = [140.6999969482422, 99.9000015258789, 173.10000610351562, 121.4000015258789] score 0.33
[B1 vs GT] overlap w=17.2, h=19.6 -> inter=336.9 | areas 341.2, 381.1 | union=385.4
   IoU = 336.9/385.4 = 0.8743 | enclosing C = 385.8 | GIoU = 0.8743 - (385.8-385.4)/385.8 = 0.8731
[B2 vs GT] overlap w=17.3, h=20.6 -> inter=355.5 | areas 695.1, 381.1 | union=720.7
   IoU = 355.5/720.7 = 0.4932 | enclosing C = 737.5 | GIoU = 0.4932 - (737.5-720.7)/737.5 = 0.4704
   IoU(B1, B2) = 0.4909 <= 0.5 -> keep B2
   hand-coded NMS -> survives: ['B1', 'B2'] | suppressed: []
   torchvision: IoU=0.8743 GIoU=0.8731 NMS keeps idx [0, 1]
   ✔ hand calculation == library output
```

## Clinical threshold study (supports Question 3)
Sweep the confidence threshold of the CNN detector: pick the **highest** threshold that still reaches a target lesion-level sensitivity (≥ 90 % overall, report small-lesion recall too), i.e. minimum false alarms *subject to* not missing lesions.

```python
sweep = []
for c in np.linspace(0.05, 0.90, 18):
    o = op_stats(preds_yolo, test, c); sweep.append(dict(conf=round(c, 2), sensitivity=o["recall"], small_sensitivity=o["small_recall"], FP_per_img=o["FP_per_img"], glare_FP=o["glare_FP"]))
sw = pd.DataFrame(sweep); display(sw.round(3))
ok = sw[sw.sensitivity >= 0.90]; chosen = ok.iloc[-1] if len(ok) else sw.iloc[0]
print(f"\nChosen operating threshold: conf={chosen.conf}  sensitivity={chosen.sensitivity:.3f}  small-lesion sensitivity={chosen.small_sensitivity:.3f}  FP/img={chosen.FP_per_img:.2f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(sw.FP_per_img, sw.sensitivity, "o-", label="all lesions"); ax[0].plot(sw.FP_per_img, sw.small_sensitivity, "s-", label="small lesions")
ax[0].set_xlabel("false positives / image"); ax[0].set_ylabel("sensitivity (recall)"); ax[0].set_title("FROC-style curve"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(sw.conf, sw.FP_per_img, "o-", label="FP/img"); ax[1].plot(sw.conf, sw.glare_FP / len(test), "s-", label="glare FP/img")
ax[1].set_xlabel("confidence threshold"); ax[1].set_title("False alarms vs threshold"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()
```

```text
    conf  sensitivity  small_sensitivity  FP_per_img  glare_FP
0   0.05        0.967              0.973       0.050         0
1   0.10        0.967              0.973       0.033         0
2   0.15        0.967              0.973       0.033         0
3   0.20        0.967              0.973       0.033         0
4   0.25        0.959              0.973       0.033         0
5   0.30        0.959              0.973       0.033         0
6   0.35        0.959              0.973       0.017         0
7   0.40        0.959              0.973       0.017         0
8   0.45        0.959              0.973       0.017         0
9   0.50        0.959              0.973       0.000         0
10  0.55        0.959              0.973       0.000         0
11  0.60        0.959              0.973       0.000         0
12  0.65        0.951              0.946       0.000         0
13  0.70        0.934              0.919       0.000         0
14  0.75        0.918              0.892       0.000         0
15  0.80        0.902              0.865       0.000         0
16  0.85        0.869              0.784       0.000         0
17  0.90        0.689              0.324       0.000         0
```

Output:
```text
Chosen operating threshold: conf=0.8  sensitivity=0.902  small-lesion sensitivity=0.865  FP/img=0.00
```

![froc_threshold_sweep](images/froc_threshold_sweep.png)

```python
# Loss-formulation demo: why focal loss + CIoU help for tiny lesions / glare
try:
    import torch, torch.nn.functional as F
    from torchvision.ops import sigmoid_focal_loss, complete_box_iou_loss
    logits = torch.tensor([4.0, -4.0, 0.2, -0.2]); tgt = torch.tensor([1., 0., 1., 0.])          # easy pos, easy neg, hard pos, hard neg(e.g. glare)
    bce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
    fl  = sigmoid_focal_loss(logits, tgt, alpha=0.75, gamma=2.0, reduction="none")                 # alpha>0.5 favours recall of the lesion class
    print(pd.DataFrame({"case": ["easy pos", "easy neg", "hard pos", "hard neg (glare-like)"], "BCE": bce.numpy().round(4), "Focal(a=.75,g=2)": fl.numpy().round(4)}))
    pb = torch.tensor([[10., 10., 20., 20.]]); gb = torch.tensor([[14., 12., 26., 24.]])            # tiny, shifted box
    print("CIoU loss (tiny box):", complete_box_iou_loss(pb, gb).item())
except ImportError: print("torch not available")
```

Output:
```text
                    case     BCE  Focal(a=.75,g=2)
0               easy pos  0.0181            0.0000
1               easy neg  0.0181            0.0000
2               hard pos  0.5981            0.0909
3  hard neg (glare-like)  0.5981            0.0303
CIoU loss (tiny box): 0.8303232789039612
```

## 4. Analytical Assessment — written answers

### Q1. The NMS dilemma in clustered ulcers, and how Hungarian matching removes it
**Why fixed NMS drops true lesions.** Greedy NMS is purely geometric: it keeps the highest-scoring box and deletes every other box whose IoU with it exceeds τ (e.g. 0.50). It cannot tell *"two boxes on the same ulcer"* (a duplicate) from *"one box on each of two neighbouring ulcers"* (two true positives) – both look like "two high-overlap boxes". When two small ulcers touch or overlap, (i) their ground-truth boxes already overlap, and (ii) detectors predict slightly oversized boxes, so the IoU between the two correct predictions can exceed τ. The lower-scoring one is deleted → a **false negative**, exactly the lesion the clinician needs. Tiny objects make this worse: a 1–2 px shift changes IoU of a 12×12 box dramatically, so the overlap statistic is noisy. τ is a trade-off: raising it keeps neighbours but lets duplicates through (more FP); lowering it removes duplicates but kills neighbours (more FN). Soft-NMS / DIoU-NMS only soften this.

**How DETR / RT-DETR removes the bottleneck.** The detector emits a fixed set of N object queries; training uses **Hungarian bipartite matching** to assign each ground-truth box to *exactly one* query by minimising the cost  λ_cls·(−p̂) + λ_L1·‖b − b̂‖₁ + λ_giou·(−GIoU). Every unmatched query is trained to predict "no object" (∅). Because the assignment is **one-to-one**, a duplicate query for an already-matched lesion is explicitly penalised as background, so the network *learns* to suppress duplicates itself (the self-attention between queries lets them "see" each other). Two adjacent ulcers simply own two different queries. At inference we only threshold the confidence – **no NMS, no IoU threshold** – so neighbouring true lesions survive. (Caveats: slower convergence and weaker tiny-object accuracy than YOLO unless multi-scale features/denoising queries are used – visible in the convergence plot above.)

### Q2. Image pyramid vs Feature Pyramid Network
| | Image pyramid (sliding window) | FPN (CNN detector) |
|---|---|---|
| **How** | Resize the image to L scales, run the whole detector / feature extractor on every scale and every window position | One forward pass; backbone gives strides 4/8/16/32, a **top-down path + lateral 1×1 connections** fuse deep semantics into high-resolution maps |
| **Compute** | Cost ≈ Σₗ (sₗ²·H·W)·(per-window cost). Without feature sharing every window is recomputed (overlap ≈ 90 %); up-sampling ×1.5–2 to find tiny lesions multiplies cost by 2–4×. L scales ⇒ ≈ L× the single-scale cost. | ≈ 1 backbone pass + a small neck (~10–20 % overhead); detection heads share weights across levels. Cost is nearly independent of the number of object scales. |
| **Tiny-ulcer detail** | Raw pixels are available at every scale (up-sampling gives the window a usable size) but **only shallow hand-crafted features** (HOG/LBP) with no semantics – glare looks like a pale ulcer; interpolation adds no real information | High-res levels (P2/P3, stride 4–8) keep fine spatial detail **and** receive semantics from deeper layers, so a <32 px lesion is still ≥ 1–4 cells wide. Without the pyramid a stride-32 map would have < 1 cell per tiny lesion and the lesion "vanishes". Weakness: top-down up-sampling is blurry, and tiny lesions must be assigned to the high-res levels. |
Hence FPN gives better **accuracy per FLOP** and learned semantics; the image pyramid keeps true pixel resolution but is expensive and semantically weak. Our measured FPS gap (benchmark table) reflects this.

### Q3. Clinical risk trade-off (FP vs FN)
In screening a **false negative (missed early/malignant ulcer) is far costlier** than a false positive (an extra look at a glare spot), so the detector should be tuned for **high sensitivity at an acceptable false-alarm rate**, not for the default F1/mAP-optimal threshold.
* **Threshold:** pick the operating point on the *validation* set from a FROC/PR curve – fix a sensitivity target (e.g. ≥ 95 % for lesions, with a separate target for small lesions) and take the highest confidence threshold that achieves it (done in the sweep above). Use a **two-tier output**: high-confidence boxes = "alert", low-confidence boxes = "for review" (shown less prominently) so clinicians are not overwhelmed; a lower threshold for small objects is justified because their scores are systematically lower. Calibrate scores (temperature scaling) so the threshold means the same thing across sites.
* **Focal loss** FL = −α(1−p_t)^γ log p_t down-weights the huge number of easy background pixels so training concentrates on hard cases (glare lookalikes, faint tiny ulcers). Use **α > 0.5 for the ulcer class** (e.g. 0.75) to bias towards recall, γ ≈ 2; hard-negative mining / synthetic-glare augmentation specifically teaches the model that saturated spots are background (this is what the Stage-1 mining step showed).
* **CIoU loss** (IoU + normalised centre distance + aspect-ratio term) still gives a gradient when a predicted tiny box does not overlap the target (plain IoU loss gives zero), so tiny lesions localise better and converge faster; additionally up-weight the box loss for small targets (e.g. weight ∝ 2 − w·h/(W·H)).
* **Input side:** detect saturated pixels and inpaint/mask them, and validate with FROC (sensitivity vs FP/image) and per-size recall, not only mAP; keep the clinician in the loop for the final decision.

```python
print(bench.round(3).to_string())
print("\nFiles written to", WORK, ": benchmark_summary.csv, hard_negative_mining.csv | training curves & weights in", RUNS)
```

Output:
```text
                                         mAP@0.50  mAP@0.50:0.95  AP_small  AP_large  False Positives / Image  Inference Speed (FPS)
Detector Paradigm                                                                                                                   
Classical ML (Sliding Window + HOG/SVM)     0.785          0.287     0.229     0.313                    1.717                  0.204
Deep CNN Detector (YOLOv8s)                 0.986          0.893     0.807     0.930                    0.033                 61.363
Vision Transformer Detector (RT-DETR-L)     0.947          0.886     0.776     0.939                    0.450                 28.838
Files written to /content : benchmark_summary.csv, hard_negative_mining.csv | training curves & weights in /content/runs
```
