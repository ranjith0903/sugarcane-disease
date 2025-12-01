import os
import json
import random
import shutil
import argparse
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def find_class_dirs(root: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    candidates = []
    for p in root.rglob("*"):
        if p.is_dir():
            has_image = any((p / f).suffix.lower() in exts for f in os.listdir(p) if (p / f).is_file())
            if has_image:
                candidates.append(p)
    # Keep only leaf dirs (whose children are not also class dirs)
    leaves = []
    candidate_set = set(candidates)
    for d in candidates:
        if not any((child in candidate_set) for child in d.rglob("*")):
            leaves.append(d)
    # Heuristic: require at least 2 class folders under a common parent
    by_parent = {}
    for d in leaves:
        by_parent.setdefault(d.parent, []).append(d)
    for parent, dirs in by_parent.items():
        if len(dirs) >= 2:
            return sorted(dirs)
    return []


def stratified_split(class_dirs: List[Path], train_ratio: float = 0.8) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    pairs_train, pairs_val = [], []
    for cdir in class_dirs:
        images = [p for p in cdir.iterdir() if p.is_file()]
        random.shuffle(images)
        n_train = int(len(images) * train_ratio)
        train_imgs = images[:n_train]
        val_imgs = images[n_train:]
        for p in train_imgs:
            pairs_train.append((p, cdir.name))
        for p in val_imgs:
            pairs_val.append((p, cdir.name))
    return pairs_train, pairs_val


def materialize_split(pairs: List[Tuple[Path, str]], out_root: Path):
    for src, cls in pairs:
        dst_dir = out_root / cls
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)


def build_dataloaders(proc_root: Path, img_size: int, batch_size: int) -> Tuple[DataLoader, DataLoader, List[str]]:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    tf_train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tf_val = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_ds = datasets.ImageFolder(proc_root / "train", transform=tf_train)
    val_ds = datasets.ImageFolder(proc_root / "val", transform=tf_val)
    classes = train_ds.classes
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, classes


def train(args):
    random.seed(42)
    torch.manual_seed(42)

    # Discover or use provided dataset path
    data_root = Path(args.data_root).resolve() if args.data_root else RAW_DIR
    class_dirs = find_class_dirs(data_root)
    if not class_dirs:
        raise SystemExit(f"Could not find class folders with images under: {data_root}. Ensure structure like data/raw/<dataset>/<class>/*.jpg")

    # Prepare processed split
    if PROC_DIR.exists():
        shutil.rmtree(PROC_DIR)
    (PROC_DIR / "train").mkdir(parents=True, exist_ok=True)
    (PROC_DIR / "val").mkdir(parents=True, exist_ok=True)
    pairs_train, pairs_val = stratified_split(class_dirs, train_ratio=args.train_ratio)
    materialize_split(pairs_train, PROC_DIR / "train")
    materialize_split(pairs_val, PROC_DIR / "val")

    # Dataloaders
    train_loader, val_loader, classes = build_dataloaders(PROC_DIR, args.img_size, args.batch_size)

    # Save classes mapping
    with open(MODELS_DIR / "classes.json", "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)

    # Model
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if args.pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(classes))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct, running_loss = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
            pred = logits.argmax(1)
            correct += int((pred == y).sum().item())
            total += int(x.size(0))
        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        # Validation
        model.eval()
        vtotal, vcorrect = 0, 0
        all_true, all_pred = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                pred = logits.argmax(1)
                vcorrect += int((pred == y).sum().item())
                vtotal += int(x.size(0))
                all_true.extend(y.cpu().tolist())
                all_pred.extend(pred.cpu().tolist())
        val_acc = vcorrect / max(1, vtotal)
        print(f"Epoch {epoch}/{args.epochs} - train_loss {train_loss:.4f} acc {train_acc:.3f} | val_acc {val_acc:.3f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {
                "state_dict": model.state_dict(),
                "class_count": len(classes),
            }
        scheduler.step()

    if best_state is None:
        best_state = {
            "state_dict": model.state_dict(),
            "class_count": len(classes),
        }
    torch.save(best_state, MODELS_DIR / "best.pt")

    # Final report
    print("Best val acc:", round(best_acc, 4))
    print("Saved:", MODELS_DIR / "best.pt")
    print("Classes:", classes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=str(RAW_DIR), help="Path under which class folders exist")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights")
    args = ap.parse_args()
    train(args)
