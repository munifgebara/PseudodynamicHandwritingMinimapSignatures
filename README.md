# Pseudodynamic Handwriting Minimap Signatures

This repository contains tooling for pseudo-dynamic handwriting minimap signatures using the PaHaW dataset.

The first implemented workflow generates V1 minimap PNG images from PaHaW `.svc` files. V1 maps velocity, altitude, azimuth, and pressure into a compact visual representation for exploratory handwriting analysis.

## Dataset

Raw PaHaW files are expected under:

```text
dataset/PaHaW/
```

Generated minimaps are written to:

```text
dataset/minimaps/
```

Raw dataset files under `dataset/PaHaW/` must not be modified.

## Generate V1 Minimap Images

```bash
python scripts/create_minimaps.py --dataset-root dataset/PaHaW --output-dir dataset/minimaps --limit 4 --normalization per_file
```

Useful options:

```bash
python scripts/create_minimaps.py \
  --dataset-root dataset/PaHaW \
  --output-dir dataset/minimaps \
  --tasks 2 \
  --subjects 00001 00002 \
  --limit 4 \
  --image-size 512 \
  --normalization per_file \
  --include-air \
  --overwrite
```

## V1 Visual Encoding

- White background.
- Velocity maps to the red channel.
- Altitude maps to the green channel.
- Azimuth maps to the blue channel.
- Pressure maps to line width.
- Pen-in-air segments render as very light gray dashed lines.
- Time is used only to compute velocity.
- Pauses and acceleration are not represented in V1.

## Development

Install dependencies:

```bash
pip install -r requirements.txt
```

Run tests:

```bash
pytest
```
