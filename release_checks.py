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
    print(tile,audit.position_source[0],audit.output_x_px[0],polys[1][:,0].min())
    return audit.output_x_px[0], polys[1]

class ReleaseChecks(unittest.TestCase):
    def test_bounds(self):
        _, shape = run_case(3,3,0,3,32)
        self.assertGreaterEqual(shape.min(),0)

    def test_tiling(self):
        a,b = [run_case(15,2,12,25,t)[0] for t in (16,32)]
        self.assertEqual(a,b)
