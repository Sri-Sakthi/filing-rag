"""Fine-tune the table structure DETR on FinTabNet.c (or any data in the same format).

    python scripts/train_structure.py --data FinTabNet.c-Structure --epochs 5 --out models/structure

The best checkpoint is saved to --out. Use it with
FILINGRAG_STRUCTURE_MODEL=models/structure. A GPU is strongly recommended.
"""

import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from filingrag.config import settings

SIZE = {"shortest_edge": 1000, "longest_edge": 1000}


class TableStructure(Dataset):
    """Images with Pascal VOC boxes, returned as COCO annotations."""

    def __init__(self, root, split, label2id, limit=0, augment=False, seed=0):
        self.root, self.label2id, self.augment = Path(root), label2id, augment
        self.files = sorted((self.root / split).glob("*.xml"))
        if limit and limit < len(self.files):
            self.files = random.Random(seed).sample(self.files, limit)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        path = self.files[i]
        image = Image.open(self.root / "images" / f"{path.stem}.jpg").convert("RGB")
        boxes = []
        for obj in ET.parse(path).getroot().iter("object"):
            box = obj.find("bndbox")
            coords = [float(box.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
            boxes.append((self.label2id[obj.find("name").text], coords))
        if self.augment:
            image, boxes = pad(image, boxes)
        annotations = [
            {
                "category_id": label,
                "bbox": [x0, y0, x1 - x0, y1 - y0],
                "area": (x1 - x0) * (y1 - y0),
                "iscrowd": 0,
            }
            for label, (x0, y0, x1, y1) in boxes
            if x1 > x0 and y1 > y0
        ]
        return image, {"image_id": i, "annotations": annotations}


def pad(image, boxes, most=30):
    """Random white margin, so the model tolerates loose crops from the page detector."""
    left, top, right, bottom = (random.randint(0, most) for _ in range(4))
    canvas = Image.new("RGB", (image.width + left + right, image.height + top + bottom), "white")
    canvas.paste(image, (left, top))
    shifted = [(n, [x0 + left, y0 + top, x1 + left, y1 + top]) for n, (x0, y0, x1, y1) in boxes]
    return canvas, shifted


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=settings.structure_model, help="starting checkpoint")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=4, help="batches per optimizer step")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--backbone-lr", type=float, default=2e-6)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForObjectDetection.from_pretrained(args.model).to(device)

    def collate(batch):
        images, targets = zip(*batch)
        return processor(
            images=list(images), annotations=list(targets), size=SIZE, return_tensors="pt"
        )

    def loader(split, limit, train):
        data = TableStructure(
            args.data, split, model.config.label2id, limit, augment=train, seed=args.seed
        )
        return DataLoader(
            data, args.batch, shuffle=train, collate_fn=collate, num_workers=args.workers
        )

    def loss_of(batch):
        labels = [{k: v.to(device) for k, v in t.items()} for t in batch["labels"]]
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            return model(
                pixel_values=batch["pixel_values"].to(device),
                pixel_mask=batch["pixel_mask"].to(device),
                labels=labels,
            ).loss

    train, val = loader("train", args.train_limit, True), loader("val", args.val_limit, False)
    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": rest, "lr": args.lr}, {"params": backbone, "lr": args.backbone_lr}],
        weight_decay=1e-4,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    def evaluate():
        model.eval()
        with torch.no_grad():
            return sum(loss_of(b).item() for b in val) / len(val)

    best = evaluate()
    print(f"start  val loss {best:.4f}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for step, batch in enumerate(train, 1):
            loss = loss_of(batch)
            (loss / args.accumulate).backward()
            total += loss.item()
            if step % args.accumulate == 0 or step == len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                optimizer.step()
                optimizer.zero_grad()
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{len(train)} loss {total / step:.4f}", flush=True)
        schedule.step()
        score = evaluate()
        print(
            f"epoch {epoch}  train loss {total / len(train):.4f}  val loss {score:.4f}", flush=True
        )
        if score < best:
            best = score
            model.save_pretrained(args.out)
            processor.save_pretrained(args.out)
            print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
