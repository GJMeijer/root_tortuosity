import numpy as np
import pandas as pd
from analysis.python_functions.beam import Shape3D, Material, UniaxialTensionBeam

# paths and files
meta_data_path = 'data/tensile_test_metadata.csv'
instron_path = 'data/instron/'
axes_path = 'results/data/root_axes/'
guess_data_path = 'data/biomechanical_parameter_guesses.csv'
out_path = 'results/data/predictions/'

# load metadata
df_meta = pd.read_csv(meta_data_path, index_col = 'test_id')
# read stiffness parameter guess data
df_biomechanics = pd.read_csv(guess_data_path, index_col = 'test_id')

# select tests - only succesful ones
test_ids = df_meta[df_meta['successful'] == True].index.values

# loop through successful tests
for test_id in test_ids:
    
    # print progress
    print('test_' + str(test_id))
    
    # read axis data
    df_axis = pd.read_csv(axes_path + 'axis_test_' + str(test_id) + '.csv')
    
    # read instron data
    df_instron = pd.read_csv(instron_path + 'instron_test_' + str(test_id) + '.csv')
    df_instron.displacement_mm = df_instron.displacement_mm - df_instron.displacement_mm.min()
    df_instron.force_kN = df_instron.force_kN - df_instron.force_kN[0]
    
    # create 3D shape object
    shape = Shape3D(
        df_axis[['x_mm', 'y_mm', 'z_mm']].to_numpy(),
        diameter = np.sqrt(df_axis['diameter_y_mm'].to_numpy() * df_axis['diameter_z_mm'].to_numpy())
        )
    
    # create material
    material = Material(
        elastic_modulus = df_biomechanics.loc[test_id].Ee_MPa,
        plastic_modulus = df_biomechanics.loc[test_id].Ep_MPa,
        yield_strain = df_biomechanics.loc[test_id].epsy
        )
    
    # max displacement
    imax = df_instron.force_kN.argmax()
    umax = df_instron.loc[imax, 'displacement_mm']
    
    # create beam model predictions
    beam = UniaxialTensionBeam(shape, material)
    beam.solve(umax, n_steps = 101)
    
    # save predicted force-displacement results
    force_displacement = beam.create_dataframe_test()
    force_displacement.to_csv(
        out_path + 'force_displacement/force_displacement_' + str(test_id) + '.csv',
        index = False
        )    
    
    # save predicted final axis shape and stresses
    final_axis = beam.create_dataframe_axis(n_nodes = 1001)
    final_axis.to_csv(
        out_path + 'final_step/final_axis_' + str(test_id) + '.csv',
        index = False
        )
