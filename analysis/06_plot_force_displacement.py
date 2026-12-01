import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# paths and files
meta_data_path = 'data/tensile_test_metadata.csv'
instron_path = 'data/instron/'
results_path = 'results/data/predictions/force_displacement/'
out_path = 'results/plots/'

# load metadata
df_meta = pd.read_csv('results/data/data_tests_summary.csv', index_col = 'test_id')
# sort
df_meta = df_meta.sort_values('paper_id')

# load all force-displacement - measured
test_ids = df_meta.index.values
res_measured = []
for test_id in test_ids:
    print(test_id)
    res_measured.append(pd.read_csv(instron_path + 'instron_test_' + str(test_id) + '.csv'))
# load all force-displacement - predicted
res2_predicted = []
for test_id in test_ids:
    print(test_id)
    res2_predicted.append(pd.read_csv(results_path + 'force_displacement_' + str(test_id) + '.csv'))

# plot settings
ncol = 5
nrow = int(np.ceil(len(df_meta) / ncol))
cols = ['#1e1e46', '#8c1414', '#147d96', '#a59b6e']
labels = ['experiment', 'beam model']

# root settings - span length
Ls = 190.0

# plot
fig, axs = plt.subplots(nrow, ncol, sharex = True, sharey = True, figsize = [7.5, 10])
for r1, r2, paper_id, test_id, D, ax in zip(res_measured, res2_predicted, df_meta.paper_id.to_numpy(), test_ids, df_meta.diameter_mean_mm.to_numpy(), axs.flatten()):
    # cross-sectional area
    A = np.pi / 4.0 * D**2

    # plot measured
    x = r1.displacement_mm.to_numpy()
    x = (x - x[0]) / Ls
    y = r1.force_kN.to_numpy() * 1000.0
    y = (y - y[0]) / A
    ax.plot(x, y, c = cols[0], label = labels[0], linestyle = '--')

    # plot predicted
    x2 = r2.u.to_numpy() / Ls
    y2 = r2.Fx.to_numpy() / A
    ax.plot(x2, y2, c = cols[1], linestyle = '-', label = labels[1]) #  'dotted'))

    # adjust axes
    ax.set_xlim([0, 0.299])
    ax.set_ylim([0, 23.0])
    ax.text(0.05, 0.95, str(paper_id), ha = 'left', va = 'top', transform = ax.transAxes)

    # add labels
    if paper_id == 1:
        diam_label = r'$D_{avg}$=' + str(round(D, 2)) + ' mm'
    else:
        diam_label = str(round(D, 2)) + ' mm'
    ax.text(0.95, 0.95, diam_label, ha = 'right', va = 'top', transform = ax.transAxes, size = 'small')

# add legend
axs[0, 0].legend(fontsize = 'small', labelspacing = 0.2, borderpad = 0.2, loc = [0.17, 0.5]) #'center right')

# adjust plot
fig.supxlabel(r'Displacement $u$ / Span length $L_s$ [mm/mm]')
fig.supylabel(r'Force $F_x$ / Average cross-sectional area $A_{avg}$ [MPa]')
fig.tight_layout(pad = 0.8)
fig.subplots_adjust(wspace = 0, hspace = 0)

# save figure
fig.savefig(out_path + 'all_instron_traces_paperid.pdf', format = 'pdf')
