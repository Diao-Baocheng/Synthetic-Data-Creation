import gc
import argparse
from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None
random.seed(42)

DEFAULT_ROOT = Path('../subset_2')
DEFAULT_OUT_ROOT = Path('./generated_patches')
DEFAULT_TRAIN_CSV = Path('./train_dataset.csv')
DEFAULT_TEST_CSV = Path('./test_dataset.csv')

CLASSES = [
    ('G3_Mask.tif', 'G3'),
    ('G4_Mask.tif', 'G4'),
    ('G5_Mask.tif', 'G5'),
    ('Normal_Mask.tif', 'normal'),
    ('Stroma_Mask.tif', 'stroma'),
]

PATCH = 512
STRIDE = 512
MAX_PATCHES_PER_SLIDE = 220
MIN_DOM_RATIO = 0.08


def process_split(split: str, root: Path, out_root: Path) -> pd.DataFrame:
    img_dir = root / 'subset_2_images' / split
    ann_dir = root / 'subset_2_annotations' / split
    out_dir = out_root / split
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    images = sorted(img_dir.glob('*.tiff'))

    for img_path in tqdm(images, desc=f'{split} slides'):
        slide_id = img_path.stem
        slide_ann_dir = ann_dir / slide_id
        if not slide_ann_dir.exists():
            continue

        mask_paths = []
        for mask_name, cls_name in CLASSES:
            p = slide_ann_dir / mask_name
            if p.exists():
                mask_paths.append((Image.open(p), cls_name))

        if not mask_paths:
            continue

        img = Image.open(img_path).convert('RGB')
        w, h = img.size

        ys = list(range(0, h - PATCH + 1, STRIDE))
        xs = list(range(0, w - PATCH + 1, STRIDE))
        grid = [(x, y) for y in ys for x in xs]
        random.shuffle(grid)

        kept = 0
        for x, y in grid:
            if kept >= MAX_PATCHES_PER_SLIDE:
                break

            ratios = {}
            for mask_img, cls_name in mask_paths:
                crop = mask_img.crop((x, y, x + PATCH, y + PATCH))
                arr = np.array(crop)
                if arr.dtype == bool:
                    ratio = float(arr.mean())
                else:
                    ratio = float((arr > 0).mean())
                ratios[cls_name] = ratio

            if not ratios:
                continue

            label = max(ratios, key=ratios.get)
            if ratios[label] < MIN_DOM_RATIO:
                continue

            patch = img.crop((x, y, x + PATCH, y + PATCH))
            patch_name = f'{slide_id}_x{x}_y{y}.tiff'
            patch_path = out_dir / patch_name
            patch.save(patch_path, compression='tiff_lzw')

            rows.append(
                {
                    'patch_path': str(patch_path.resolve()),
                    'label': label,
                    'slide_id': slide_id,
                }
            )
            kept += 1

        # --- 释放当前 slide 占用的内存 ---
        img.close()
        del img
        for mask_img, _ in mask_paths:
            mask_img.close()
        del mask_paths
        gc.collect()

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build patch dataset CSV from subset_2 images and masks'
    )
    parser.add_argument(
        '--root',
        type=Path,
        default=DEFAULT_ROOT,
        help='subset_2 root directory containing subset_2_images and subset_2_annotations'
    )
    parser.add_argument(
        '--out-root',
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help='output directory for generated patches'
    )
    parser.add_argument(
        '--train-csv',
        type=Path,
        default=DEFAULT_TRAIN_CSV,
        help='output train CSV path'
    )
    parser.add_argument(
        '--test-csv',
        type=Path,
        default=DEFAULT_TEST_CSV,
        help='output test CSV path'
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    out_root = args.out_root.expanduser().resolve()
    train_csv = args.train_csv.expanduser().resolve()
    test_csv = args.test_csv.expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f'subset_2 root not found: {root}')

    out_root.mkdir(parents=True, exist_ok=True)
    train_csv.parent.mkdir(parents=True, exist_ok=True)
    test_csv.parent.mkdir(parents=True, exist_ok=True)

    train_df = process_split('Train', root=root, out_root=out_root)
    test_df = process_split('Test', root=root, out_root=out_root)

    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    print('train patches:', len(train_df))
    print('test patches:', len(test_df))
    if len(train_df):
        print('train label dist:', train_df['label'].value_counts().to_dict())
    if len(test_df):
        print('test label dist:', test_df['label'].value_counts().to_dict())
    print('train csv:', train_csv)
    print('test csv:', test_csv)


if __name__ == '__main__':
    main()
