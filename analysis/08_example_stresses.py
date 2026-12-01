import os
root_path = "X:/Arch&CivilEng/ResearchProjects/GJMeijer/CAER_2025_roots/"
os.chdir(root_path)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from analysis.python_functions.beam import Shape3D


# paths and files
meta_data_path = 'data/tensile_test_metadata.csv'
axis_path = 'results/data/root_axes/'
final_path = 'results/data/predictions/final_step/'
results_path = 'results/data/predictions/final_step/'
instron_path = 'data/instron/'
out_path_plot = 'results/plots/'
out_path_data = 'results/data/'

# select test id
test_id = 41 # paper_id = 35

# load data
df_initial = pd.read_csv(axis_path + 'axis_test_' + str(test_id) + '.csv')
df_final = pd.read_csv(final_path + 'final_axis_' + str(test_id) + '.csv')
df_guess = pd.read_csv('data/biomechanical_parameter_guesses.csv', index_col = 'test_id')
# shape
D = np.sqrt(df_initial.diameter_y_mm.to_numpy() * df_initial.diameter_z_mm.to_numpy())
shape = Shape3D(df_initial[['x_mm','y_mm','z_mm']].to_numpy(), D)

# breakage locations
v_y = df_initial.iloc[df_initial.breakage_y.argmax()]['v_mm']
v_z = df_initial.iloc[df_initial.breakage_z.argmax()]['v_mm']
v_avg = 0.5 * (v_y + v_z)
ind_0 = int(np.abs(df_initial.v_mm - v_avg).argmin())
x_0 = df_initial.x_mm.iloc[ind_0]
ind_1 = int(np.abs(df_final.v - v_avg).argmin())
x_1 = df_final.x.iloc[ind_1]


# plot
cols = ['#1e1e46', '#8c1414', '#147d96', '#a59b6e']

fig, axs = plt.subplots(1, 3, sharey = True, figsize = (3.8, 3.5))

axs[0].axhline(x_1, c = cols[3], linestyle = '--')
axs[0].plot(df_final.tf_min, df_final.x, label = 'min', c = cols[2])
axs[0].plot(df_final.tf_medial, df_final.x, label = 'medial axis', c = cols[1])
axs[0].plot(df_final.tf_max, df_final.x, label = 'max', c = cols[0])
axs[0].set_xlabel(r'Fibre stress $t_f$ [MPa]')
axs[0].set_ylabel(r'$x$ [mm]')
axs[0].set_title('a)', fontsize = 'medium')
axs[0].set_ylim([0, df_final.x.max()])
axs[0].set_xlim([-20, 30])
axs[0].legend(loc = 'lower left', fontsize = 'small', labelspacing = 0.2, borderpad = 0.2)
axs[0].text(-19, x_1 + 2, 'Observed\nbreakage\nlocation', ha = 'left', va = 'bottom', c = cols[3], fontsize = 'small')

lim = 16
axs[1].axhline(x_0, c = cols[3], linestyle = '--')
axs[1].plot(df_initial.y_mm, df_initial.x_mm, c = cols[0])
axs[1].plot(df_initial.z_mm, df_initial.x_mm, c = cols[2])
axs[1].set_aspect('equal', 'box')
axs[1].set_title('b)', fontsize = 'medium')
axs[1].set_xlim([-lim, lim])
axs[1].set_axis_off()

axs[2].axhline(x_1, c = cols[3], linestyle = '--')
axs[2].plot(df_final.y, df_final.x, c = cols[0], label = 'y')
axs[2].plot(df_final.z, df_final.x, c = cols[2])
axs[2].set_aspect('equal', 'box')
axs[2].set_title('c)', fontsize = 'medium')
axs[2].set_xlim([-lim, lim])
axs[2].set_axis_off()

fig.tight_layout()

pos2 = axs[2].get_position().bounds
pos1 = axs[1].get_position().bounds
pos0 = axs[0].get_position().bounds
mx = 0.98
mn = 0.17
axs[2].set_position([mx - pos2[2], *pos2[1:]])
axs[1].set_position([mx - pos2[2] - pos1[2], *pos1[1:]])
axs[0].set_position([mn, pos0[1], mx - pos2[2] - pos1[2] - mn, pos0[3]])

fig.savefig(out_path_plot + str('example_stresses_testid_' + str(test_id) + '.pdf'))
