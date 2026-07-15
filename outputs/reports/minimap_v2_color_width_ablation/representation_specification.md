# Representation Specification

GitHub issue: GH-24 (https://github.com/munifgebara/PseudodynamicHandwritingMinimapSignatures/issues/24)

The 2x2 ablation changes only semantic color and inverse-speed stroke width.
All variants use the same V2 spatial normalization, canvas, margin,
antialiasing, temporal segment order, PNG format, and pen-contact rendering.

| Representation | Semantic color | Speed width | Pen-down color | Width |
|---|---:|---:|---|---|
| MONO_FIXED | No | No | (30, 30, 30) | 4px |
| RGB_FIXED | Yes | No | V2 semantic RGB | 4px |
| MONO_SPEED | No | Yes | (30, 30, 30) | 1-8px inverse speed |
| RGB_SPEED_V2 | Yes | Yes | V2 semantic RGB | 1-8px inverse speed |

The pen-up color is (225, 225, 225). It is kept at the existing V2 value
so that RGB_SPEED_V2 can be validated against the previous deterministic V2
images.
