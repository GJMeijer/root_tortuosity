import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np


# paths and files
meta_data_path = 'data/tensile_test_metadata.csv'
axis_path = 'results/data/root_axes/'
polygon_path = 'results/data/root_polygons/'
out_path = 'results/plots/'

# load meta summary informationrenumering information
df_meta = pd.read_csv('results/data/data_tests_summary.csv', index_col = 'test_id')
# sort in order of test_id
df_meta = df_meta.sort_values('paper_id')

# get summary test data
test_ids = df_meta.index.values
paper_ids = df_meta.paper_id.to_numpy()
diams = np.round(df_meta.diameter_mean_mm.to_numpy(), 2)
tortuosity = np.round((df_meta.arclength_mm / df_meta.spanlength_mm).to_numpy(), 3)
ncol = 9

# plot colours
cols = ['#1e1e46', '#8c1414', '#147d96', '#a59b6e']
cols_back = [cols[0] + '66', cols[2] + '66']
cols_front = [cols[0], cols[2]]

# create plot
nrow = int(np.ceil(len(test_ids) / ncol))
fig, axs = plt.subplots(nrow, ncol, sharex = True, sharey = True, figsize = [8, 10])
for paper_id, test_id, diam, tort, ax in zip(paper_ids, test_ids, diams, tortuosity, axs.flatten()):
    # print progress
    print(paper_id)
    # load left image polygon data
    df_polygon_left = pd.read_csv(polygon_path + 'polygon_test_' + str(test_id) + '_left.csv')
    pol_left = Polygon(df_polygon_left[['z_mm', 'x_mm']].to_numpy(), facecolor = cols_front[1], alpha = 0.3)
    ax.add_patch(pol_left)
    # add right image polygon data
    df_polygon_right = pd.read_csv(polygon_path + 'polygon_test_' + str(test_id) + '_right.csv')
    pol_right = Polygon(df_polygon_right[['y_mm', 'x_mm']].to_numpy(), facecolor = cols_front[0], alpha = 0.3)
    ax.add_patch(pol_right)
    # load axis data
    df_axis = pd.read_csv(axis_path + 'axis_test_' + str(test_id) + '.csv')
    # plot failure locations
    i_break_y = (df_axis['breakage_y'] == 1).to_numpy()
    i_break_z = (df_axis['breakage_z'] == 1).to_numpy()
    # plot axis data
    ax.scatter(df_axis.loc[i_break_y, 'y_mm'], df_axis.loc[i_break_y, 'x_mm'], c = cols_front[0], marker = 'x')
    ax.scatter(df_axis.loc[i_break_z, 'z_mm'], df_axis.loc[i_break_z, 'x_mm'], c = cols_front[1], marker = 'x')
    ax.plot(df_axis['y_mm'].to_numpy(), df_axis['x_mm'].to_numpy(), c = cols_front[0], lw = 0.5)
    ax.plot(df_axis['z_mm'].to_numpy(), df_axis['x_mm'].to_numpy(), c = cols_front[1], lw = 0.5)
    
    # ajust axes
    ax.set_aspect('equal')
    ax.set_xlim([-50, 50])
    ax.set_ylim([-10, 200])
    ax.text(-50, 170, str(paper_id), ha = 'left', va = 'bottom')
    if paper_id == 1:
        diam_label = r'$D_{avg}$=' + str(diam) + 'mm'
        tort_label = r'$L_r/L_s$=' + str(tort)
    else:
        diam_label = str(diam) + ' mm'
        tort_label = str(tort)
    tort_label
    ax.text(-50, 165, diam_label, ha = 'left', va = 'top', fontsize = 'small')
    # ax.text(-50, 150, tort_label, ha = 'left', va = 'top', fontsize = 'small')
    ax.set_axis_off()
    
# plot scale bar in first plot
axs.flatten()[0].plot([40, 40], [10, 110], c = 'k')
axs.flatten()[0].annotate('100 mm', xy = [38, 60], rotation = 90, ha = 'right', va = 'center')
    
# layout
fig.tight_layout()
fig.subplots_adjust(wspace = 0, hspace = 0)
fig.savefig(out_path + 'all_root_shapes_paperid.pdf', format = 'pdf')

