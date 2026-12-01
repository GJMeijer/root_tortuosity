import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from scipy.stats import pearsonr


# paths and files
data_path = 'results/data/'
fig_path = 'results/plots/'

# read data
df = pd.read_csv(data_path + 'data_tests_summary.csv', index_col = 'test_id')

# plot colours 
cols = np.array(['#1e1e46', '#8c1414', '#147d96', '#a59b6e'])
col_line = cols[1] 

# data for plotting
x = df.arclength_mm - df.spanlength_mm
y = df.stiffness_displacement_mm - df.stiffness_force_N / df['stiffness_value_N/mm'] 
z = df.diameter_mean_mm

# create plot object
fig, axs = plt.subplots(1, 2, figsize = (6.5, 2.8))

# first panel: intersection
p = axs[0].scatter(
    x, 
    y,
    c = cols[0],
    marker = '+',
    linewidth = 0.75
    )
axs[0].axline((0, 0), slope = 1, color = col_line, linestyle = '--', zorder = -10)
axs[0].text(28, 30, '1:1 line', c = col_line, fontsize = 'small', rotation = 45, ha = 'center', va = 'center')
axs[0].set_xlim([0, 42])
axs[0].set_ylim([0, 42])
axs[0].set_aspect('equal')
axs[0].set_xlabel(r'Arc length $L_r$ - Span length $L_s$ [mm]')
axs[0].set_ylabel(r'Axis intersection $u_{t}$ [mm]')
axs[0].text(
    0.03, 0.97, 
    'a)',
    ha = 'left', va = 'top', transform = axs[0].transAxes,
    fontsize = 'medium'
    )

# second panel: ratios
res = linregress(z, y / x)
p2 = axs[1].scatter(
    z,
    y / x,
    c = cols[0],
    marker = '+',
    linewidth = 0.75
    )
axs[1].axline((0, res.intercept), slope = res.slope, color = col_line, linestyle = '--', zorder = -10)
axs[1].set_xlim([0, 7])
axs[1].set_ylim([0, 1])
axs[1].set_xlabel(r'Average diameter $D_{avg}$ [mm]')
axs[1].set_ylabel(r'$u_t / (L_r - L_s)$')
axs[1].text(
    0.03, 0.97, 
    'b)',
    ha = 'left', va = 'top', transform = axs[1].transAxes,
    fontsize = 'medium'
    )
axs[1].text(
    0.03, 0.03, 
    'slope: ' + str(round(res.slope, 2)) + r', $p<0.001$',
    ha = 'left', va = 'bottom', transform = axs[1].transAxes, c = col_line,
    fontsize = 'small'
    )
axs[1].text(
    0.03, 0.12, 
    'intercept: ' + str(round(res.intercept, 2)),
    ha = 'left', va = 'bottom', transform = axs[1].transAxes, c = col_line,
    fontsize = 'small'
    )
axs[1].text(
    6, 
    res.intercept + 6 * res.slope - 0.045, 
    'linear fit', 
    rotation = -30,
    c = col_line, fontsize = 'small', ha = 'center', va = 'center'
    )


#fig2.colorbar(p2, label= 'Average diameter [mm]')
fig.tight_layout()
fig.savefig(fig_path + 'arclength_vs_axisintersection.pdf')

# stats - correlation
pears = pearsonr(x, y)
