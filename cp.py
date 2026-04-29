import random
import copy
import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import warnings
warnings.filterwarnings("ignore")

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ─── Device ───────────────────────────────────────────────────────────────────
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"
print("Device:", DEVICE)

# ─── Paths & Classes ──────────────────────────────────────────────────────────
TRAIN_ROOT = Path(r"C:\Users\hp\OneDrive\Documents\MLDL\CP\CP-20260426T175705Z-3-001 - Copy\CP\Training")
TEST_ROOT  = Path(r"C:\Users\hp\OneDrive\Documents\MLDL\CP\CP-20260426T175705Z-3-001 - Copy\CP\Testing")

CLASS_NAMES  = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IMG_EXTS     = {".jpg", ".jpeg", ".png"}

# ─── Collect Paths ────────────────────────────────────────────────────────────
def collect_paths(*roots):
    paths, labels = [], []
    for root in roots:
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(f"Folder not found: {root}")
        for cls in CLASS_NAMES:
            cls_dir = root / cls
            if not cls_dir.exists():
                raise FileNotFoundError(f"Missing class folder: {cls_dir}")
            for p in cls_dir.rglob("*"):
                if p.suffix.lower() in IMG_EXTS:
                    paths.append(str(p))
                    labels.append(CLASS_TO_IDX[cls])
    return np.array(paths), np.array(labels)

all_paths, all_labels = collect_paths(TRAIN_ROOT, TEST_ROOT)
print("Total images  :", len(all_paths))

class_counts = {c: 0 for c in CLASS_NAMES}
for y in all_labels:
    class_counts[CLASS_NAMES[int(y)]] += 1
print("Class counts  :", class_counts)

# ─── 70-30 Stratified Split ───────────────────────────────────────────────────
train_paths, test_paths, train_y, test_y = train_test_split(
    all_paths, all_labels,
    test_size=0.30,
    random_state=SEED,
    stratify=all_labels
)
print(f"Train: {len(train_paths)} | Test: {len(test_paths)}")

# ─── Dataset ──────────────────────────────────────────────────────────────────
class BrainTumorDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths     = list(paths)
        self.labels    = list(labels)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        label = int(self.labels[idx])
        if self.transform:
            image = self.transform(image)
        return image, label

# ─── Transforms ───────────────────────────────────────────────────────────────
IMG_SIZE = 112

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(20),
    transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
]) 

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ─── Class Weights ────────────────────────────────────────────────────────────
class_weights_np = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_y),
    y=train_y
)
class_weights = torch.tensor(class_weights_np, dtype=torch.float32).to(DEVICE)

# ─── Model Definitions ────────────────────────────────────────────────────────
# Each entry: (name, epochs, build_fn)
# build_fn returns a ready-to-train model (frozen backbone, custom head)

def build_resnet50():
    """ResNet50 – unfreeze layer4 + custom head."""
    m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    for p in m.parameters():
        p.requires_grad = False
    m.fc = nn.Sequential(
        nn.Linear(m.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, len(CLASS_NAMES))
    )
    for p in m.layer4.parameters():
        p.requires_grad = True
    for p in m.fc.parameters():
        p.requires_grad = True
    return m


def build_resnet18():
    """ResNet18 – lightweight, fast. Unfreeze layer4 + custom head."""
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in m.parameters():
        p.requires_grad = False
    m.fc = nn.Sequential(
        nn.Linear(m.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, len(CLASS_NAMES))
    )
    for p in m.layer4.parameters():
        p.requires_grad = True
    for p in m.fc.parameters():
        p.requires_grad = True
    return m


def build_efficientnet_b0():
    """EfficientNet-B0 – strong accuracy / size trade-off."""
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    for p in m.parameters():
        p.requires_grad = False
    # Unfreeze last two feature blocks
    for p in m.features[-2:].parameters():
        p.requires_grad = True
    in_features = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, len(CLASS_NAMES))
    )
    for p in m.classifier.parameters():
        p.requires_grad = True
    return m


def build_mobilenet_v3():
    """MobileNetV3-Small – very fast, good for CPU/edge."""
    m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    for p in m.parameters():
        p.requires_grad = False
    # Unfreeze last feature block
    for p in m.features[-1].parameters():
        p.requires_grad = True
    in_features = m.classifier[0].in_features
    m.classifier = nn.Sequential(
        nn.Linear(in_features, 128),
        nn.Hardswish(),
        nn.Dropout(0.3),
        nn.Linear(128, len(CLASS_NAMES))
    )
    for p in m.classifier.parameters():
        p.requires_grad = True
    return m


def build_densenet121():
    """DenseNet121 – dense connections, great feature reuse."""
    m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    for p in m.parameters():
        p.requires_grad = False
    # Unfreeze denseblock4
    for p in m.features.denseblock4.parameters():
        p.requires_grad = True
    for p in m.features.norm5.parameters():
        p.requires_grad = True
    m.classifier = nn.Sequential(
        nn.Linear(m.classifier.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, len(CLASS_NAMES))
    )
    for p in m.classifier.parameters():
        p.requires_grad = True
    return m


# (name, epochs, build_fn)
MODEL_CONFIGS = [
    ("ResNet50",          8,  build_resnet50),
    ("ResNet18",          8,  build_resnet18),
    ("EfficientNet-B0",   8,  build_efficientnet_b0),
    ("MobileNetV3-Small", 8,  build_mobilenet_v3),
    ("DenseNet121",       8,  build_densenet121),
]

# ─── Epoch Runner ─────────────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer=None, train=True):
    model.train() if train else model.eval()

    total_loss = 0.0
    correct    = 0
    total      = 0
    all_true, all_preds = [], []

    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if train:
                optimizer.zero_grad()
            outputs = model(x)
            loss    = criterion(outputs, y)
            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            preds       = outputs.argmax(dim=1)
            correct    += (preds == y).sum().item()
            total      += x.size(0)
            all_true.extend(y.detach().cpu().numpy())
            all_preds.extend(preds.detach().cpu().numpy())

    return total_loss / total, correct / total, np.array(all_true), np.array(all_preds)


# ─── Train One Model ─────────────────────────────────────────────────────────
def train_model(name, epochs, build_fn, train_loader, test_loader):
    print(f"\n{'='*70}")
    print(f"  Training : {name}  ({epochs} epochs)")
    print(f"{'='*70}")

    model     = build_fn().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_acc   = 0.0
    best_state = None

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p   = sum(p.numel() for p in model.parameters())
    print(f"  Params    : {trainable:,} trainable / {total_p:,} total")
    print(f"\n  {'Ep':<5} {'TrLoss':<12} {'TrAcc':<12} {'TeLoss':<12} {'TeAcc':<10} {'LR'}")
    print(f"  {'-'*60}")

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, optimizer, train=True)
        te_loss, te_acc, _, _ = run_epoch(model, test_loader,  criterion, train=False)
        scheduler.step(te_acc)
        lr = optimizer.param_groups[0]["lr"]

        mark = " ✅" if te_acc > best_acc else ""
        print(
            f"  {epoch:02d}    "
            f"{tr_loss:.4f}       "
            f"{tr_acc*100:6.2f}%     "
            f"{te_loss:.4f}       "
            f"{te_acc*100:6.2f}%  "
            f"{lr:.6f}{mark}"
        )

        if te_acc > best_acc:
            best_acc   = te_acc
            best_state = copy.deepcopy(model.state_dict())

    print(f"\n  ★ Best Acc [{name}] : {best_acc*100:.2f}%")
    return best_acc, best_state, model


# ─── Main: Compare All 5 Models ───────────────────────────────────────────────
def main():
    train_dataset = BrainTumorDataset(train_paths, train_y, transform=train_transform)
    test_dataset  = BrainTumorDataset(test_paths,  test_y,  transform=eval_transform)
    train_loader  = DataLoader(train_dataset, batch_size=32, shuffle=True,  num_workers=0)
    test_loader   = DataLoader(test_dataset,  batch_size=32, shuffle=False, num_workers=0)

    results = []  # (name, acc, state, model_obj)

    for name, epochs, build_fn in MODEL_CONFIGS:
        acc, state, model_obj = train_model(name, epochs, build_fn, train_loader, test_loader)
        results.append((name, acc, state, model_obj))

    # ─── Leaderboard ──────────────────────────────────────────────────────────
    results.sort(key=lambda x: x[1], reverse=True)

    print("\n\n" + "=" * 70)
    print("  MODEL LEADERBOARD")
    print("=" * 70)
    print(f"  {'Rank':<6} {'Model':<25} {'Test Accuracy'}")
    print(f"  {'-'*50}")
    for rank, (name, acc, _, _) in enumerate(results, 1):
        crown = "  WINNER" if rank == 1 else ""
        print(f"  #{rank:<5} {name:<25} {acc*100:.2f}%{crown}")
    print("=" * 70)

    # ─── Save Best Model ──────────────────────────────────────────────────────
    best_name, best_acc, best_state, best_model = results[0]

    # Reload best weights into best model object for final eval
    best_model.load_state_dict(best_state)

    save_path = "brain_tumor_model.pth"
    torch.save(best_state, save_path)
    print(f"\n  Best model [{best_name}] saved → {save_path}")

    # ─── Final Evaluation (Best Model) ────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    _, test_acc, all_true, all_preds = run_epoch(
        best_model, test_loader, criterion, train=False
    )

    print(f"\n  Final Test Accuracy [{best_name}] : {test_acc*100:.2f}%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(all_true, all_preds))
    print("\nClassification Report:")
    print(classification_report(all_true, all_preds, target_names=CLASS_NAMES, digits=4))

    # ─── Also save metadata for app.py ────────────────────────────────────────
    meta = {
        "model_name"  : best_name,
        "class_names" : CLASS_NAMES,
        "img_size"    : IMG_SIZE,
        "test_accuracy": round(best_acc * 100, 2),
    }
    torch.save({"state_dict": best_state, "meta": meta}, "brain_tumor_model_full.pth")
    print(f"\n  ✅ Full checkpoint (with metadata) saved → brain_tumor_model_full.pth")
    print(f"\n  Winning model : {best_name}  |  Accuracy : {best_acc*100:.2f}%")


if __name__ == "__main__":
    main()