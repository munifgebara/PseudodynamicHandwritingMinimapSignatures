# Minimap Encoding V2

Minimap Encoding V2 is the active visual representation for this project.

| Visual element | Encoded attribute |
|---|---|
| Red channel | Pressure |
| Green channel | Altitude |
| Blue channel | Azimuth |
| Stroke width | Inverse log speed |
| Background | White RGB 255,255,255 |
| Pen-up segments | Light gray dashed line |

Velocity is not encoded in a color channel. Pressure does not control stroke width.

## Semantic Color Range

Semantic channels use values from 30 to 220. The background remains 255,255,255 so semantic pixels are not confused with the background.

## Speed To Stroke Width

Speed is computed per segment:

```text
distance = sqrt((x2 - x1)^2 + (y2 - y1)^2)
delta_time = timestamp2 - timestamp1
speed = distance / delta_time
speed_log = log1p(speed)
```

Only positive `delta_time` values are used directly. Invalid, repeated, or non-monotonic timestamps trigger deterministic fallback to the previous valid speed or to the median valid speed for the file.

For each task, the scaling profile uses all selected files and ignores labels:

```text
low = percentile(speed_log, 5)
high = percentile(speed_log, 95)
normalized_speed = clip((speed_log - low) / max(high - low, epsilon), 0, 1)
stroke_width = round(8 - 7 * normalized_speed)
stroke_width = clip(stroke_width, 1, 8)
```

Expected behavior:

- speed at or below p05 maps to 8 px;
- speed at or above p95 maps to 1 px;
- zero speed maps to 8 px after clipping;
- intermediate speeds map to 2-7 px.

## Pressure To Red Channel

Pressure is scaled per task from pen-down points only:

```text
normalized_pressure = clip((pressure - pressure_p05) / max(pressure_p95 - pressure_p05, epsilon), 0, 1)
red = round(30 + 190 * normalized_pressure)
```

Pen-up segments are rendered as light gray dashed lines. Their pressure is not interpreted, but their stroke width still follows inverse log speed.

## Altitude And Azimuth

Altitude and azimuth preserve their V2 semantic channels:

- Green = altitude;
- Blue = azimuth.

Both channels use task-level robust p05/p95 scaling and the same 30-220 semantic RGB range. Invalid values are ignored when profiles are computed and clipped during rendering.

## Versioned Configuration

The formal machine-readable configuration is stored in:

```text
config/minimap_encoding_v2.json
```
