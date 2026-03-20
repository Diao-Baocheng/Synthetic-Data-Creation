import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple
import sys

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import torch

Image.MAX_IMAGE_PIXELS = None

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from baseline_model import CLASS_NAMES, build_model, get_transforms


DEFAULT_COLORS: Dict[str, Tuple[int, int, int]] = {
    "G3": (255, 165, 0),
    "G4": (255, 0, 0),
    "G5": (128, 0, 128),
    "normal": (0, 180, 0),
    "stroma": (30, 144, 255),
}


def add_legend(image: Image.Image) -> Image.Image:
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    margin = 16
    swatch = 18
    row_h = 24
    title_h = 24
    legend_w = 180
    legend_h = title_h + len(CLASS_NAMES) * row_h + 12

    x1 = margin
    y1 = margin
    x2 = x1 + legend_w
    y2 = y1 + legend_h

    draw.rectangle([x1, y1, x2, y2], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    draw.text((x1 + 8, y1 + 6), "Legend", fill=(0, 0, 0), font=font)

    for idx, cls_name in enumerate(CLASS_NAMES):
        y = y1 + title_h + idx * row_h
        color = DEFAULT_COLORS[cls_name]
        draw.rectangle([x1 + 8, y + 2, x1 + 8 + swatch, y + 2 + swatch], fill=color, outline=(0, 0, 0))
        draw.text((x1 + 8 + swatch + 8, y + 4), cls_name, fill=(0, 0, 0), font=font)

    return canvas


def load_checkpoint(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(str(ckpt_path), map_location=device)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        idx_to_label_raw = ckpt.get("idx_to_label")
    else:
        state_dict = ckpt
        idx_to_label_raw = None

    model = build_model(num_classes=len(CLASS_NAMES))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    if idx_to_label_raw is None:
        idx_to_label = {i: name for i, name in enumerate(CLASS_NAMES)}
    else:
        idx_to_label = {int(k): str(v) for k, v in idx_to_label_raw.items()}

    return model, idx_to_label


def generate_grid(width: int, height: int, patch_size: int, stride: int) -> List[Tuple[int, int]]:
    ys = list(range(0, height - patch_size + 1, stride))
    xs = list(range(0, width - patch_size + 1, stride))
    return [(x, y) for y in ys for x in xs]


@torch.no_grad()
def predict_patch_labels(
    image: Image.Image,
    model: torch.nn.Module,
    idx_to_label: Dict[int, str],
    image_size: int,
    patch_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> List[Tuple[int, int, str]]:
    transform = get_transforms(image_size=image_size)[1]
    width, height = image.size
    grid = generate_grid(width, height, patch_size, stride)

    if not grid:
        raise ValueError(
            "No valid patches can be extracted. "
            "Check that slide size is >= patch_size and stride is valid."
        )

    all_preds: List[Tuple[int, int, str]] = []
    batch_tensors = []
    batch_coords = []

    for x, y in grid:
        patch = image.crop((x, y, x + patch_size, y + patch_size)).convert("RGB")
        batch_tensors.append(transform(patch))
        batch_coords.append((x, y))

        if len(batch_tensors) >= batch_size:
            tensor = torch.stack(batch_tensors, dim=0).to(device)
            logits = model(tensor)
            preds = torch.argmax(logits, dim=1).cpu().tolist()

            for (px, py), pred_idx in zip(batch_coords, preds):
                all_preds.append((px, py, idx_to_label[int(pred_idx)]))

            batch_tensors = []
            batch_coords = []

    if batch_tensors:
        tensor = torch.stack(batch_tensors, dim=0).to(device)
        logits = model(tensor)
        preds = torch.argmax(logits, dim=1).cpu().tolist()
        for (px, py), pred_idx in zip(batch_coords, preds):
            all_preds.append((px, py, idx_to_label[int(pred_idx)]))

    return all_preds


def draw_prediction_maps(
    base_image: Image.Image,
    predictions: List[Tuple[int, int, str]],
    patch_size: int,
    alpha: int,
    out_dir: Path,
    slide_name: str,
) -> None:
    overlay_layer = Image.new("RGBA", base_image.size, (0, 0, 0, 0))
    draw_overlay = ImageDraw.Draw(overlay_layer)

    color_map = Image.new("RGB", base_image.size, (0, 0, 0))
    draw_color = ImageDraw.Draw(color_map)

    for x, y, label in predictions:
        color = DEFAULT_COLORS[label]
        x2 = x + patch_size - 1
        y2 = y + patch_size - 1
        draw_overlay.rectangle([x, y, x2, y2], fill=(color[0], color[1], color[2], alpha))
        draw_color.rectangle([x, y, x2, y2], fill=color)

    blended = Image.alpha_composite(base_image.convert("RGBA"), overlay_layer).convert("RGB")
    blended = add_legend(blended)
    color_map = add_legend(color_map)

    out_dir.mkdir(parents=True, exist_ok=True)
    blended.save(out_dir / f"{slide_name}_overlay.png")
    color_map.save(out_dir / f"{slide_name}_color_map.png")


def save_patch_predictions(
    predictions: List[Tuple[int, int, str]],
    out_dir: Path,
    slide_name: str,
) -> None:
    rows = [{"x": x, "y": y, "pred_label": label} for x, y, label in predictions]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{slide_name}_patch_predictions.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize 5-class patch predictions on a whole slide image"
    )
    parser.add_argument("--slide-path", type=str, required=True, help="Path to a single whole-slide image")
    parser.add_argument("--ckpt-path", type=str, default="best_resnet50_patch_majority_vote.pth")
    parser.add_argument("--out-dir", type=str, default="./outputs")
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=120)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    slide_path = Path(args.slide_path).expanduser().resolve()
    ckpt_path = Path(args.ckpt_path).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    if not slide_path.exists():
        raise FileNotFoundError(f"Slide image not found: {slide_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if args.patch_size <= 0 or args.stride <= 0 or args.batch_size <= 0:
        raise ValueError("patch-size, stride and batch-size must be positive integers")
    if not (0 <= args.alpha <= 255):
        raise ValueError("alpha must be between 0 and 255")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, idx_to_label = load_checkpoint(ckpt_path, device)

    slide_img = Image.open(slide_path).convert("RGB")
    predictions = predict_patch_labels(
        image=slide_img,
        model=model,
        idx_to_label=idx_to_label,
        image_size=args.image_size,
        patch_size=args.patch_size,
        stride=args.stride,
        batch_size=args.batch_size,
        device=device,
    )

    counts = Counter([label for _, _, label in predictions])
    majority_label = counts.most_common(1)[0][0]

    draw_prediction_maps(
        base_image=slide_img,
        predictions=predictions,
        patch_size=args.patch_size,
        alpha=args.alpha,
        out_dir=out_dir,
        slide_name=slide_path.stem,
    )
    save_patch_predictions(predictions=predictions, out_dir=out_dir, slide_name=slide_path.stem)

    print(f"Device: {device}")
    print(f"Slide: {slide_path}")
    print(f"Patches predicted: {len(predictions)}")
    print(f"Majority vote label: {majority_label}")
    print(f"Label counts: {dict(counts)}")
    print(f"Saved: {out_dir / (slide_path.stem + '_overlay.png')}")
    print(f"Saved: {out_dir / (slide_path.stem + '_color_map.png')}")
    print(f"Saved: {out_dir / (slide_path.stem + '_patch_predictions.csv')}")


if __name__ == "__main__":
    main()
