"""Synthetic release checks for NucleiBridge. Run alongside nucleibridge.py."""
import unittest
import numpy as np
import pandas as pd
from nucleibridge import route


def run_case(dapi, *, center_x=10, valid=None):
    table = pd.DataFrame(dict(he_geometry_id=[7], mapped_x_px=[center_x],
                              mapped_y_px=[10], mapping_status=['mapped']))
    polygons = {7: np.array([[8,8],[12,8],[12,12],[8,12]])}
    return route(dapi, table, polygons, mpp=1, min_area=1, max_area=100,
                 min_iou=.1, threshold=10, valid=valid)


class AdditionalChecks(unittest.TestCase):
    def test_masked_centroid(self):
        image = np.zeros((32,32))
        image[8:13,9:14] = 100
        valid = np.ones_like(image, dtype=bool)
        valid[10,11] = False
        audit, _, _ = run_case(image, valid=valid)
        row = audit.iloc[0]
        if row.position_source == 'CODEX_DAPI_center':
            self.assertTrue(valid[int(row.output_y_px),int(row.output_x_px)],
                            'Selected DAPI center (11,10) falls in excluded pixel')

    def test_mismatched_center_and_polygon(self):
        try:
            audit, shapes, _ = run_case(np.zeros((32,32)), center_x=24)
        except ValueError:
            return
        self.assertNotIn(7, shapes, 'Mapped center x=24 is inconsistent with the square spanning x=8 to 12')

    def test_distinct_observations(self):
        image = np.zeros((32,32))
        empty = run_case(image)[0].iloc[0]
        image[10,8] = image[10,12] = 100
        split = run_case(image)[0].iloc[0]
        self.assertEqual((empty.component_count,split.component_count),(0,2))
        key = 'observation_reason' if 'observation_reason' in empty else 'position_reason'
        self.assertNotEqual(empty[key], split[key])


if __name__ == '__main__':
    unittest.main()
