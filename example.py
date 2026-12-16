import numpy as np
import pandas as pd
import nucleibridge as tool

def demo():
    image = np.zeros((48,48))
    image[10:15,11:16] = 100
    table = pd.DataFrame(dict(he_geometry_id=[7,8,9], mapped_x_px=[12,25,36],
                              mapped_y_px=[12,25,36], mapping_status=['mapped','mapped','invalid']))
    polygons = {i:np.array([[-2,-2],[2,-2],[2,2],[-2,2]])+x
                for i,x in zip(table.he_geometry_id,table.mapped_x_px)}
    return tool.route(image, table, polygons, mpp=.5, min_area=2, max_area=50, min_iou=.3, threshold=10)

if __name__ == '__main__':
    print(demo()[0][['he_geometry_id','position_source','position_reason']])
