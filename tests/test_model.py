import json, random, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from sklearn.metrics import accuracy_score, roc_curve, roc_auc_score
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from model import EmbeddingNet
MODEL_DIR = ROOT / "models"
ARTIFACTS = ROOT / "results"
ARTIFACTS.mkdir(exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = json.loads((MODEL_DIR / "config.json").read_text())
split = json.loads((MODEL_DIR / "identity_split.json").read_text())
lfw = fetch_lfw_people(min_faces_per_person=5, resize=0.5, color=False)
images, labels = lfw.images.astype("float32"), lfw.target.astype("int64")
test_ids = split["test_ids"]
test_idx = np.where(np.isin(labels, test_ids))[0]

model = EmbeddingNet(config["embedding_dim"]).to(DEVICE)
model.load_state_dict(torch.load(MODEL_DIR / "model_weights.pth", map_location=DEVICE, weights_only=True))
model.eval()

def tensorize(arr):
    x = np.asarray(arr, dtype=np.float32)
    if x.max() > 1: x = x / 255.0
    t = torch.from_numpy(x).unsqueeze(0)
    t = F.interpolate(t.unsqueeze(0), size=tuple(config["image_size"]), mode="bilinear", align_corners=False)
    return (t - 0.5) / 0.5

vectors=[]
with torch.inference_mode():
    for i in test_idx:
        vectors.append(model(tensorize(images[i]).to(DEVICE)).cpu().numpy()[0])
vectors=np.asarray(vectors)
lookup={int(idx):vectors[pos] for pos,idx in enumerate(test_idx)}

by_id={}
for i in test_idx: by_id.setdefault(int(labels[i]),[]).append(int(i))
valid=[k for k,v in by_id.items() if len(v)>=2]
random.seed(42)
pairs=[]; y=[]
for _ in range(500):
    p=random.choice(valid); a,b=random.sample(by_id[p],2)
    pairs.append((a,b)); y.append(1)
    p1,p2=random.sample(valid,2)
    pairs.append((random.choice(by_id[p1]),random.choice(by_id[p2]))); y.append(0)
dist=np.asarray([np.linalg.norm(lookup[a]-lookup[b]) for a,b in pairs])
y=np.asarray(y)
threshold=float(config["distance_threshold"])
pred=(dist<=threshold).astype(int)
acc=accuracy_score(y,pred)
auc=roc_auc_score(y,-dist)
fpr,tpr,_=roc_curve(y,-dist)
print("Held-out test verification accuracy:",round(acc,4))
print("Held-out test ROC AUC:",round(auc,4))
print("Validation-selected distance threshold:",threshold)
plt.plot(fpr,tpr,label=f"AUC={auc:.3f}"); plt.plot([0,1],[0,1],"--")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend()
plt.savefig(ARTIFACTS/"test_roc.png",dpi=150); plt.show()
plt.hist(dist[y==1],alpha=.6,label="Same"); plt.hist(dist[y==0],alpha=.6,label="Different")
plt.axvline(threshold,linestyle="--",label="Threshold"); plt.legend()
plt.savefig(ARTIFACTS/"test_distance_histogram.png",dpi=150); plt.show()
print("Plots saved in",ARTIFACTS)

# Identification: 65% of test identities are enrolled, the rest must be "Unknown".
from sklearn.decomposition import PCA
ids = sorted(valid); random.shuffle(ids)
cut = int(0.65 * len(ids))
gallery, queries = {}, []
for p in ids[:cut]:  # enrol 2 images per known person as a normalised centroid
    c = np.mean([lookup[i] for i in by_id[p][:2]], axis=0)
    gallery[p] = c / np.linalg.norm(c)
    queries += [(i, p) for i in by_id[p][2:]]
for p in ids[cut:]:
    queries += [(i, -1) for i in by_id[p]]  # -1 means Unknown

results = []
for i, truth in queries:
    best = min(gallery, key=lambda p: np.linalg.norm(lookup[i] - gallery[p]))
    d = np.linalg.norm(lookup[i] - gallery[best])
    results.append((i, truth, best if d <= threshold else -1))
known = [r for r in results if r[1] != -1]
unknown = [r for r in results if r[1] == -1]
print("Known identification accuracy:", round(np.mean([t == g for _, t, g in known]), 4))
print("Unknown rejection rate:", round(np.mean([g == -1 for _, _, g in unknown]), 4))

# Embedding plot (PCA) of the 8 test people with the most images
plt.figure()
pca = PCA(n_components=2).fit(vectors)
for p in sorted(valid, key=lambda k: -len(by_id[k]))[:8]:
    xy = pca.transform(np.asarray([lookup[i] for i in by_id[p]]))
    plt.scatter(xy[:, 0], xy[:, 1], s=12, label=lfw.target_names[p])
plt.legend(fontsize=7); plt.title("PCA of test embeddings")
plt.savefig(ARTIFACTS / "test_pca.png", dpi=150); plt.show()

# Correct and wrong examples
name = lambda p: "Unknown" if p == -1 else lfw.target_names[p].split()[-1]
examples = [r for r in results if r[1] == r[2]][:4] + [r for r in results if r[1] != r[2]][:4]
plt.figure(figsize=(10, 6))
for k, (i, truth, guess) in enumerate(examples):
    plt.subplot(2, 4, k + 1); plt.imshow(images[i], cmap="gray"); plt.axis("off")
    plt.title(f"true {name(truth)}\npred {name(guess)}", fontsize=8,
              color="green" if truth == guess else "red")
plt.savefig(ARTIFACTS / "test_examples.png", dpi=150); plt.show()

