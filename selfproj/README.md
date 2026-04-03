# Oxford Pet Representation Learning with Triplet Loss

This project learns image embeddings for the Oxford-IIIT Pet dataset using **Triplet Loss**.

The goal is to map images from the same breed close together in embedding space, while pushing images from different breeds apart.

## What The Model Does

- Learns a compact embedding vector for each pet image.
- Supports retrieval-style tasks:
  - given a query pet image,
  - find the most similar images in embedding space.
- Uses train/val/test splits from Oxford Pet annotations.

## Model Architecture

- Backbone: **EfficientNet-B0** (ImageNet pretrained)
- Projection head: MLP to embedding dimension (default: 128)
- Output: L2-normalized embedding vector

Implementation files:

- `data_handling/model.py`
- `data_handling/metadata.py`
- `data_handling/dataset.py`

## Loss Function and Mining

The training objective is **Semi-Hard Triplet Loss**.

Triplets are built by taking a positive image from the same breed, then sampling negatives from two groups:

- Easy negatives: images from a different species
- Hard negatives: images from the same species but a different breed

The sampler prefers hard negatives most of the time and uses easy negatives for the remaining portion. That keeps the model focused on fine-grained differences without making every update too aggressive.

Current settings:

- Margin: `0.2`
- Hard negative ratio: `0.7` (70% hard, 30% easy)

Implementation file:

- `data_handling/losses.py`

## Training and Evaluation

You can train either from:

1. Notebook: `test.ipynb`
2. Script: `python -m data_handling.train`

Utility file:

- `data_handling/train_utils.py`

### Final Test Results

Final Test Recall@K:

- Recall@1: **0.8844**
- Recall@5: **0.9627**
- Recall@10: **0.9763**

These are strong retrieval results for this setup.

## Retrieval Visualization

Example output (query image, top-5 closest, and far examples):

![Retrieval Results](../image_copy.png)

## Run Training (CLI)

From project root:

```bash
/home/farid/miniconda3/envs/controlnet/bin/python -m data_handling.train --epochs 10 --batch-size 32
```

## Notes

- If CUDA is unavailable, code falls back to CPU.
- Validation split is currently set to 5% (from trainval).
- Retrieval visualization is available in `test.ipynb`.
