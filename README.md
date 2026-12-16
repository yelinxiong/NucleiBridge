# NucleiBridge

**Research preview · 0.1.0.dev0 · Release on hold**

![NucleiBridge concept illustration](docs/cover.png)

*AI-generated concept art. No patient images or experimental outcomes are shown.*

NucleiBridge evaluates whether to move an already registered H&E nuclear contour toward a local DAPI signal. It preserves contour shape and records the selected center, fallback or unresolved status per nucleus.

## Inputs and outputs

Call `route` with a 2D DAPI array, a table with unique `he_geometry_id`, `mapped_x_px`, `mapped_y_px` and `mapping_status`, and XY polygons keyed by the same IDs. Coordinates are in pixels. Set `mpp` in µm per pixel, area limits in µm² and `min_iou` in (0, 1]. Boolean validity and tissue masks must match the image grid. Only rows marked `mapped` are eligible.

The function returns an audit table, translated polygons for resolved IDs and the foreground threshold. A DAPI shift must be at most 4 µm and satisfy at least four of six other checks. These include area, overlap and bounds, so individual checks can fail. The conflict resolver can revert a shift. The package does not perform slide registration or segmentation.

## Run locally

Use a fresh Python 3.13 environment in this folder.

```sh
python -m pip install .
python example.py
python -m unittest -v test_core
```

## Practical considerations

Check mapped centers against their polygons before calling `route`. Review translated contours near image and tile boundaries, and verify that each selected center lies within valid tissue. A resolved position still requires independent confirmation.
