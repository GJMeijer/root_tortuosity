import numpy as np
import os
import pandas as pd
from skimage.io import imread
from analysis.python_functions.image_analysis import extract_medial_axis, create_path, create_polygon

# paths and files
mask_path = 'data/photos_initial_masked/'
meta_data_path = 'data/tensile_test_metadata.csv'
axis_path = 'results/data/root_axes/'
polygon_path = 'results/data/root_polygons/'

# load metadata
df_meta = pd.read_csv(meta_data_path, index_col = 'test_id')

# masked file names
mask_files = np.array([p for p in os.listdir(mask_path) if p.endswith('.png')])
mask_testid, mask_side = zip(*[m.split('_')[1:3] for m in mask_files])
mask_testid = np.array(mask_testid).astype(int)
mask_left = np.array([m == 'left' for m in mask_side])

# loop through successful tests
test_ids = df_meta[df_meta['successful'] == True].index.values
for test_id in test_ids:
    print(test_id)
    # get images
    im_left = imread(mask_path + mask_files[(mask_testid == test_id) & (mask_left == True)][0])
    im_right = imread(mask_path + mask_files[(mask_testid == test_id) & (mask_left == False)][0])
    # extract data
    axis_left = extract_medial_axis(im_left)
    axis_left['failure'] = df_meta.loc[test_id, ['breakage_left_row', 'breakage_left_column']].to_numpy()
    axis_right = extract_medial_axis(im_right)
    axis_right['failure'] = df_meta.loc[test_id, ['breakage_right_row', 'breakage_right_column']].to_numpy()
    dict_results = create_path(
        axis_left, 
        axis_right,
        span_length_mm = df_meta.loc[test_id, 'span_length_mm']
    )
    del dict_results['s_mm']
    v_nonscaled = np.append(0.0, np.cumsum(np.sqrt(np.diff(dict_results['x_mm'])**2 + np.diff(dict_results['y_mm'])**2 + np.diff(dict_results['z_mm'])**2)))
    dict_results['v_mm'] = v_nonscaled

    # make pandas dataframe
    df = pd.DataFrame(dict_results)
    # write dataframe to output
    file_path_out = axis_path + 'axis_test_' + str(test_id) + '.csv'
    df.to_csv(file_path_out, index = False)
    
    # make polygons for root masks
    polygon_left = create_polygon(im_left, axis_left['ends'], span_length_mm = df_meta.loc[test_id, 'span_length_mm'], left = True)
    polygon_right = create_polygon(im_right, axis_right['ends'], span_length_mm = df_meta.loc[test_id, 'span_length_mm'], left = False)
    # create and save pandas dataframes
    df_poly_left = pd.DataFrame(polygon_left)
    df_poly_right = pd.DataFrame(polygon_right) 
    poly_path_left = polygon_path + 'polygon_test_' + str(test_id) + '_left.csv'
    poly_path_right = polygon_path + 'polygon_test_' + str(test_id) + '_right.csv'
    df_poly_left.to_csv(poly_path_left, index = False)
    df_poly_right.to_csv(poly_path_right, index = False)
    