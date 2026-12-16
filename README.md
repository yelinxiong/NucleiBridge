# NucleiBridge

Refine the positions of registered H&E nuclei using DAPI fluorescence from the same tissue section. NucleiBridge translates nuclear contours without changing their shape and records the evidence behind each decision.

![NucleiBridge concept illustration](docs/cover.png)

*AI-generated illustration for conceptual use.*

## Quick start

Run these commands from the repository directory in a fresh Python 3.13 environment. The example uses synthetic data.

```sh
python -m pip install .
python example.py
```

## Choose a nuclear position

Supply an H&E center and an XY contour for each nucleus, already registered to the DAPI pixel grid. NucleiBridge evaluates nearby DAPI foreground, checks competing assignments and records the final position for each input ID.

| Position source | Interpretation |
| --- | --- |
| `CODEX_DAPI_center` | Translate the original contour to the selected DAPI center. |
| `registered_HE_center` | Keep the registered H&E center. |
| `unresolved` | Preserve the audit record and omit the output polygon. |

## Python usage

```python
import numpy as np
import pandas as pd
from nucleibridge import route

dapi = np.zeros((48, 48))
dapi[10:15, 11:16] = 100
table = pd.DataFrame({
    "he_geometry_id": [7], "mapping_status": ["mapped"],
    "mapped_x_px": [12], "mapped_y_px": [12],
})
polygons = {7: np.array([[10, 10], [14, 10], [14, 14], [10, 14]])}

audit, contours, level = route(
    dapi, table, polygons,
    mpp=0.5, min_area=2, max_area=50, min_iou=0.3,
    threshold=10,
)
```

The values illustrate the bundled example. Choose thresholds appropriate for your image scale and intensity range.

- `dapi` is a two-dimensional array indexed by row and column. Optional `valid` and `tissue` masks must be Boolean arrays of the same shape.
- `table` is a pandas DataFrame with unique `he_geometry_id` values and columns `mapped_x_px`, `mapped_y_px` and `mapping_status`. Only rows marked `mapped` are eligible.
- `polygons` maps each ID to an array of (x, y) vertices in pixels. Use the same coordinate system as the mapped centers.
- `mpp` gives micrometers per pixel. Area limits use µm². The minimum intersection over union, `min_iou`, must be greater than zero and at most one.

The returned `audit` table includes positions, displacement and decision reasons. The `contours` dictionary uses the original IDs. The scalar `level` is the foreground threshold used for this image.

## Interpretation

A candidate may move at most 4 µm. Its component must meet the specified area and overlap limits. The translated contour must stay inside the image, and the nearest pixel to the DAPI center must have valid tissue support. Windows expand when a candidate component crosses a processing boundary. The audit separates the observed signal from the final position decision. Review contours near image edges and tile boundaries, verify mask support at selected centers and check that centers agree with their polygons. A resolved position still requires independent confirmation. Slide registration and segmentation are separate steps.
