# Renderer Validation

RGB_SPEED_V2 was compared with existing V2 PNGs for dimensions, RGB mode,
foreground pixels, centroid, bounding box, skeleton overlap, RGB values, and
pixel checksum.

- Rows compared: 222
- Checksum matches: 222
- Failed rows: 0
- Minimum foreground IoU: 1.000000
- Maximum centroid distance: 0.000000

Pairwise ablation checks were also recorded in `renderer_validation.csv` to
verify planned color-only and width-only differences.
