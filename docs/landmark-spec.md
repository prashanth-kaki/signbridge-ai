# Landmark feature specification v1

This is the shared contract for the Python extractor in Phase P1 and browser extraction in Phase P4. It deliberately uses no face landmarks.

## Detector input

Use MediaPipe Holistic Landmarker normalized image landmarks. Each coordinate is a finite `float32` triple `[x, y, z]`: `x` and `y` are normalized by image width and height; `z` is the detector's relative depth. Use the detector's anatomical `left` and `right` hand outputs, not screen-left and screen-right.

The pose landmarks used, in this exact order, are:

1. nose (MediaPipe pose index 0)
2. left shoulder (11)
3. right shoulder (12)
4. left elbow (13)
5. right elbow (14)
6. left wrist (15)
7. right wrist (16)

## Per-frame vector

Each frame is a `float32[149]` vector. Concatenate the following blocks in this exact order:

| Indices    | Values                                                          | Shape    |
| ---------- | --------------------------------------------------------------- | -------- |
| `0..62`    | left-hand landmarks, wrist through pinky tip, each `[x, y, z]`  | `21 × 3` |
| `63`       | left-hand presence flag (`1.0` detected, `0.0` missing)         | `1`      |
| `64..126`  | right-hand landmarks, wrist through pinky tip, each `[x, y, z]` | `21 × 3` |
| `127`      | right-hand presence flag (`1.0` detected, `0.0` missing)        | `1`      |
| `128..148` | pose landmarks in the seven-item order above, each `[x, y, z]`  | `7 × 3`  |

Flatten each landmark block in landmark-major, then coordinate-major order: `[landmark0.x, landmark0.y, landmark0.z, landmark1.x, ...]`.

For a missing hand, write 63 zeroes and its presence flag `0.0`. A frame is unusable and is skipped when either shoulder is absent, non-finite, or the two-dimensional shoulder width is less than `1e-6`. For another missing pose point, write its normalized coordinate triplet as zeroes. No pose-presence flags are included in v1.

## Normalization

For every detected hand and every included pose point in a usable frame:

1. Let `L` be the left shoulder `[x, y, z]` and `R` be the right shoulder `[x, y, z]`.
2. Compute `midpoint = (L + R) / 2` element-wise.
3. Compute `shoulder_width = sqrt((R.x - L.x)^2 + (R.y - L.y)^2)`. Do not include `z` in this scale.
4. Normalize each coordinate triple `P` as `(P - midpoint) / shoulder_width`, including `z`.

Missing landmarks remain zeroes; they are not normalized. The output is cast to `float32`.

## Sequence resampling

An extracted clip is a `float32[32, 149]` array. After discarding unusable frames, linearly resample the remaining `N >= 1` frame vectors to 32 timestamps, inclusive of both endpoints:

```text
t_j = j * (N - 1) / 31, for j = 0..31
output[j] = (1 - fraction(t_j)) * frames[floor(t_j)]
            + fraction(t_j) * frames[ceil(t_j)]
```

Handle each hand separately. If the two source flags differ, replace that hand's entire block (63 coordinates and flag) with the nearer source block. Choose the later block at exactly 0.5. This keeps the flags binary and missing coordinates zero. Keep linear interpolation for pose and for hands whose presence is unchanged.

For `N = 1`, repeat the sole frame 32 times. Use no random operations. Pass monotonically increasing video timestamps to MediaPipe and apply the same rules in the browser.
