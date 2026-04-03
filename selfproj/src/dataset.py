from __future__ import annotations

from typing import Any, Dict, List, Optional

from PIL import Image
from torch.utils.data import Dataset

from .metadata import PetSample


class OxfordPetDataset(Dataset):
    """Dataset that exposes image tensor + labels needed for metric learning."""

    def __init__(self, samples: List[PetSample], transform: Optional[Any] = None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image = Image.open(sample.image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return {
            "image": image,
            "class_id": sample.class_id,
            "species_id": sample.species_id,
            "breed_id": sample.breed_id,
            "image_id": sample.image_id,
            "index": idx,
        }
