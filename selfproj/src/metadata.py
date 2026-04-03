from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Dict, Iterable, List, Tuple


@dataclass(frozen=True)
class PetSample:
    image_id: str
    image_path: Path
    class_id: int
    species_id: int
    breed_id: int
    split: str


def _parse_annotation_line(line: str) -> Tuple[str, int, int, int]:
    parts = line.strip().split()
    if len(parts) != 4:
        raise ValueError(f"Expected 4 columns, got {len(parts)} in line: {line!r}")
    image_id = parts[0]
    class_id, species_id, breed_id = map(int, parts[1:])
    return image_id, class_id, species_id, breed_id


def _read_split_file(file_path: Path) -> List[Tuple[str, int, int, int]]:
    rows: List[Tuple[str, int, int, int]] = []
    with file_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append(_parse_annotation_line(line))
    return rows


def _rows_to_samples(
    rows: Iterable[Tuple[str, int, int, int]],
    images_dir: Path,
    split: str,
) -> List[PetSample]:
    samples: List[PetSample] = []
    for image_id, class_id, species_id, breed_id in rows:
        image_path = images_dir / f"{image_id}.jpg"
        if not image_path.exists():
            raise FileNotFoundError(f"Image missing for annotation id '{image_id}': {image_path}")
        samples.append(
            PetSample(
                image_id=image_id,
                image_path=image_path,
                class_id=class_id,
                species_id=species_id,
                breed_id=breed_id,
                split=split,
            )
        )
    return samples


def _stratified_train_val_split(
    samples: List[PetSample],
    val_fraction: float,
    seed: int,
) -> Tuple[List[PetSample], List[PetSample]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")

    class_to_samples: Dict[int, List[PetSample]] = {}
    for sample in samples:
        class_to_samples.setdefault(sample.class_id, []).append(sample)

    rng = random.Random(seed)
    train_samples: List[PetSample] = []
    val_samples: List[PetSample] = []

    for _, class_samples in class_to_samples.items():
        class_samples = list(class_samples)
        rng.shuffle(class_samples)

        val_count = max(1, int(round(len(class_samples) * val_fraction)))
        if len(class_samples) - val_count < 1:
            val_count = len(class_samples) - 1

        class_val = class_samples[:val_count]
        class_train = class_samples[val_count:]

        val_samples.extend(
            [
                PetSample(
                    image_id=s.image_id,
                    image_path=s.image_path,
                    class_id=s.class_id,
                    species_id=s.species_id,
                    breed_id=s.breed_id,
                    split="val",
                )
                for s in class_val
            ]
        )
        train_samples.extend(
            [
                PetSample(
                    image_id=s.image_id,
                    image_path=s.image_path,
                    class_id=s.class_id,
                    species_id=s.species_id,
                    breed_id=s.breed_id,
                    split="train",
                )
                for s in class_train
            ]
        )

    return train_samples, val_samples


def build_oxford_pet_splits(
    data_root: Path | str,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[PetSample]]:
    """Build train/val/test splits from Oxford Pet annotation files.

    The official dataset gives trainval and test lists. This helper creates a
    stratified train/val split from trainval and keeps test unchanged.
    """
    data_root = Path(data_root)
    annotations_dir = data_root / "annotations"
    images_dir = data_root / "images"

    trainval_rows = _read_split_file(annotations_dir / "trainval.txt")
    test_rows = _read_split_file(annotations_dir / "test.txt")

    trainval_samples = _rows_to_samples(trainval_rows, images_dir=images_dir, split="trainval")
    test_samples = _rows_to_samples(test_rows, images_dir=images_dir, split="test")

    train_samples, val_samples = _stratified_train_val_split(
        trainval_samples,
        val_fraction=val_fraction,
        seed=seed,
    )

    return {
        "train": train_samples,
        "val": val_samples,
        "test": test_samples,
    }
