import numpy as np
import pandas as pd
import unittest
from nucleibridge import route

def run_case(x,r,left,right,tile):
    image = np.zeros((32,32))
    image[9:12,left:right] = 100
    table = pd.DataFrame([[1,x,10,'mapped']],columns=['he_geometry_id','mapped_x_px','mapped_y_px','mapping_status'])
    shape = np.array([[-r,-r],[r,-r],[r,r],[-r,r]])+[x,10]
    audit, polys, _ = route(image,table,{1:shape},mpp=1,min_area=1,max_area=100,
                             min_iou=.1,threshold=10,halo=5,tile=tile)
    return audit.output_x_px[0], polys[1]

class ReleaseChecks(unittest.TestCase):
    def test_bounds(self):
        _, shape = run_case(3,3,0,3,32)
        self.assertGreaterEqual(shape.min(),0)

    def test_tiling(self):
        a,b = [run_case(15,2,12,25,t)[0] for t in (16,32)]
        self.assertEqual(a,b)

        self.assertEqual(a, 18)

    def test_isolated_pixel(self):
        image = np.zeros((32, 32))
        image[10, 12] = 100
        table = pd.DataFrame(dict(he_geometry_id=[7], mapped_x_px=[10],
                                  mapped_y_px=[10], mapping_status=['mapped']))
        shapes = {7: np.array([[8,8],[12,8],[12,12],[8,12]])}
        for minimum, overlap in [(10, .01), (1, .5), (10, .5)]:
            audit, polys, _ = route(image, table, shapes, mpp=1, min_area=minimum,
                                    max_area=100, min_iou=overlap, threshold=10)
            self.assertEqual(audit.position_source[0], 'registered_HE_center')
            np.testing.assert_array_equal(polys[7], shapes[7])
