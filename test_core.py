import numpy as np
import pandas as pd
import nucleibridge as tool
import unittest

class TestCore(unittest.TestCase):

    def test_routes(self):
        from example import demo
        audit, polys, level = demo()
        self.assertEqual(list(audit.position_source), ['CODEX_DAPI_center','registered_HE_center','unresolved'])
        self.assertEqual(set(polys), {7,8})
        np.testing.assert_equal(polys[7][0], [11,10])

    def test_tied_claims(self):
        a = pd.DataFrame(dict(position_source=['CODEX_DAPI_center']*2, mapped_x_px=[2.,6.],
            mapped_y_px=[2.,2.], shift_x_px=[2.,-2.], shift_y_px=[0.,0.],
            dapi_x_px=[4.,4.], dapi_y_px=[2.,2.]))
        v = np.array([[1,1],[3,1],[2,3]])
        tool.resolve_position_conflicts(a,np.vstack([v,v+[4,0]]),np.array([0,3,6]))
        self.assertTrue(a.position_source.eq('registered_HE_center').all())

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            tool.route(np.zeros((5,5)),pd.DataFrame({'he_geometry_id':[1,1]}),{},mpp=1,min_area=1,max_area=9,min_iou=.1)
