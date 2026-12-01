import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
from analysis.python_functions.beam import Shape3D

# paths and files
meta_data_path = 'data/tensile_test_metadata.csv'
axis_path = 'results/data/root_axes/'
instron_path = 'data/instron/'
out_path = 'results/data/'

# settings
filter_length = 3 # [mm]

# load metadata
df_meta = pd.read_csv(meta_data_path, index_col = 'test_id')

# select tests - only those that were succesful!
df_meta_filt = df_meta[df_meta['successful'] == True]
test_ids = df_meta_filt.index.values

# initiate lists for results
peak_displacement = []
peak_force = []
stiffness_value = []
stiffness_displacement = []
stiffness_force = []
arclength = []
diameter_min = []
diameter_mean = []
diameter_sd = []
diameter_max = []
diameter_stiffness = []

# loop through all tests
for test_id in test_ids:

    # print progress
    print(test_id)
    
    # max measured force
    df_instron = pd.read_csv(instron_path + 'instron_test_' + str(test_id) + '.csv')
    i_max = df_instron.force_kN.argmax()
    peak_force.append(df_instron.iloc[i_max].force_kN * 1000)
    peak_displacement.append(df_instron.iloc[i_max].displacement_mm)
    
    # stiffness
    df_instron = df_instron.iloc[0:(i_max + 1)]
    x = df_instron.displacement_mm.to_numpy()
    y = df_instron.force_kN.to_numpy() * 1000
    x = x - x[0]
    y = y - y[0]
    window_length = int(filter_length / np.diff(x).mean())
    yf = savgol_filter(y, window_length, 3)
    dy_dx = np.diff(yf) / np.diff(x)
    i_E = np.argmax(dy_dx)
    stiffness_value.append(dy_dx[i_E])
    stiffness_displacement.append(x[i_E])
    stiffness_force.append(y[i_E])
    
    # arc length
    df_axis = pd.read_csv(axis_path + 'axis_test_' + str(test_id) + '.csv', index_col = 's_id')
    xyz = df_axis[['x_mm', 'y_mm', 'z_mm']].to_numpy()
    D = np.sqrt(df_axis['diameter_y_mm'].to_numpy() * df_axis['diameter_z_mm'].to_numpy())
    shape = Shape3D(xyz, diameter = D)
    arclength.append(shape.calc_arclength())
    diameter_mean.append(shape.calc_average_diameter())
    diameter_sd.append(shape.calc_sd_diameter())
    minmaxres = shape.calc_minmax_diameter()
    diameter_min.append(minmaxres[0])
    diameter_max.append(minmaxres[1])
        
# create a pandas dataframe with summary data for each test
df = pd.DataFrame({
    'test_id': test_ids,
    'paper_id': 1 + np.sum(np.array(diameter_mean)[:, None] > diameter_mean, axis=1),
    'spanlength_mm': df_meta_filt.span_length_mm.to_numpy(),
    'arclength_mm': arclength,
    'peak_force_N': peak_force,
    'peak_displacement_mm': peak_displacement,
    'stiffness_value_N/mm': stiffness_value,
    'stiffness_force_N':stiffness_force,
    'stiffness_displacement_mm': stiffness_displacement,
    'diameter_mean_mm': diameter_mean,
    'diameter_sd_mm': diameter_sd,
    'diameter_min_mm': diameter_min,
    'diameter_max_mm': diameter_max
    })
df = df.set_index('test_id')

# write pandas dataframe to a csv file
df.to_csv(out_path + 'data_tests_summary.csv')  
