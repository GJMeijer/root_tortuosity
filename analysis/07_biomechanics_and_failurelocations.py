import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.interpolate import PPoly
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.stats import linregress
from pyrootmemo.stats import PowerRegression
from analysis.python_functions.beam import Shape3D

# paths and files
meta_data_path = 'data/tensile_test_metadata.csv'
axis_path = 'results/data/root_axes/'
plot_path = 'results/plots/'
final_path = 'results/data/predictions/final_step/'
results_path = 'results/data/'


## LOAD AND PROCESS DATA

# load metadata and summary data
df_meta = pd.read_csv(meta_data_path, index_col = 'test_id')
df_sum = pd.read_csv(results_path + 'data_tests_summary.csv', index_col = 'test_id')
# merge
df_sum = df_sum.join(df_meta[['clamp_breakage']],how = 'left')
# load biomech data for beam model
df_beam = pd.read_csv('data/biomechanical_parameter_guesses.csv', index_col = 'test_id')
df_sum = df_sum.join(df_beam[['Ee_MPa', 'Ep_MPa', 'epsy']], how = 'left')

# plot settings
frac_cable = []
frac_beam = []
diameter_breakage = []
diameter_cable = []
diameter_beam = []
diameter_stiffness = []
s_breakage = []
s_cable = []
s_beam = []
s_maxcurvature = []
tf_max_beam = []

max_init_curv = []
avg_init_curv = []
frac_dim = []

# loop through all successful tests
for test_id in df_sum.index.values:
    print(test_id)
    # axis 
    df0 = pd.read_csv(axis_path + 'axis_test_' + str(test_id) + '.csv')
    D = np.sqrt(df0.diameter_y_mm.to_numpy() * df0.diameter_z_mm.to_numpy())
    shape = Shape3D(df0[['x_mm','y_mm','z_mm']].to_numpy(), D)

    # initial curvature
    max_init_curv.append(-minimize_scalar(
        lambda v: -np.sqrt(np.sum(shape.calc_curvature(v)[1:3]**2)),
        bracket = [0, shape.spline_coords[-1]]
        ).fun)
    avg_init_curv.append(quad(
        lambda v: np.sqrt(np.sum(shape.calc_curvature(v)[1:3]**2)) * np.linalg.norm(shape.spline_x(v, nu = 1), axis = 0),
        shape.spline_coords[0],
        shape.spline_coords[-1]
        )[0])
    frac_dim.append(shape.calc_fractal_dimension(scale_min = 4.0, scale_max = 40.0))

    v_maxcurvature = minimize_scalar(
        lambda v: -np.sqrt(np.sum(shape.calc_curvature(v)[1:3]**2)),
        bracket = [0, shape.spline_coords[-1]]
        ).x
    s_maxcurvature.append(shape.calc_arclength(end = v_maxcurvature))

    # real location of breakage
    i_y = df0.breakage_y.argmax()
    i_z = df0.breakage_z.argmax() 
    v_y = df0.iloc[i_y]['v_mm']
    v_z = df0.iloc[i_z]['v_mm']
    v_breakage = 0.5 * (df0.iloc[i_y]['v_mm'] + df0.iloc[i_z]['v_mm'])
    s_breakage.append(shape.calc_arclength(end = v_breakage))
    diameter_breakage.append(shape.spline_diameter(v_breakage))
   
    # cable
    v_roots = PPoly.from_spline(shape.spline_diameter.derivative()).roots()
    D_roots = shape.spline_diameter(v_roots)
    diameter_cable.append(D_roots.min())
    v_root = v_roots[np.argmin(D_roots)]
    s_cable.append(shape.calc_arclength(end = v_root))
    length_thicker = quad(
        lambda x: np.linalg.norm(shape.spline_x(x, nu = 1), axis = 0) * (shape.spline_diameter(x) >= diameter_breakage[-1]),
        shape.spline_coords[0], 
        shape.spline_coords[-1],
        limit = 50 * len(shape.spline_coords)
        )[0]
    frac_cable.append(length_thicker / shape.calc_arclength())
    
    # stiffness diameter
    diameter_stiffness.append(np.sqrt(4.0 / np.pi * shape.calc_arclength() / shape.calc_areainverse_integral()))
    # beam
    df1 = pd.read_csv(final_path + 'final_axis_' + str(test_id) + '.csv')
    index_beam = np.argmax(df1.tf_max)
    tf_breakage = np.interp(v_breakage, df1.v, df1.tf_max)
    tf_max_beam.append(df1.tf_max.max())
    s_beam.append(df1.s[index_beam])
    diameter_beam.append(shape.spline_diameter(df1.v.iloc[index_beam]))
    ds = np.diff(df1.s.to_numpy())
    ds_per_point = 0.5 * (np.append(0.0, ds) + np.append(ds, 0.0))
    frac_beam.append(np.sum(ds_per_point * (tf_breakage >= df1.tf_max)) / np.sum(ds_per_point))

df_sum['frac_cable'] = np.array(frac_cable)
df_sum['frac_beam'] = np.array(frac_beam)
df_sum['diameter_beam_mm'] = np.array(diameter_beam)
df_sum['diameter_breakage_mm'] = np.array(diameter_breakage)
df_sum['diameter_stiffness_mm'] = np.array(diameter_stiffness)
df_sum['tf_max_beam'] = np.array(tf_max_beam)
df_sum['s_breakage_mm'] = np.array(s_breakage)
df_sum['s_cable_mm'] = np.array(s_cable)
df_sum['s_beam_mm'] = np.array(s_beam)
df_sum['s_maxcurvature_mm'] = np.array(s_maxcurvature)

df_sum['k0_max'] = np.array(max_init_curv)
df_sum['k0_avg'] = np.array(avg_init_curv) / df_sum['arclength_mm']
df_sum['frac_dim'] = np.array(f['dimension'] for f in frac_dim)


## PLOT POWER LAWW

# plot settings
xlabs = [
    'Average diameter\n' + r'$D_{avg}$ [mm]', 
    r'Diameter $D$ at predicted' + '\nfailure location [mm]', 
    r'Diameter $D$ at predicted' + '\nfailure location [mm]'
    ]
titles = ['a) Conventional interpretation', 'b) Cable model', 'c) Beam model']
cols = ['#1e1e46', '#8c1414', '#147d96', '#a59b6e']


## PREDICTED STRENGTH

# fit
ft_1 = PowerRegression(
    df_sum['diameter_mean_mm'].to_numpy(),
    (df_sum['peak_force_N'] / (0.25 * np.pi * df_sum['diameter_mean_mm']**2)).to_numpy(),
    model = 'gamma'
    )
ft_2 = PowerRegression(
    df_sum['diameter_min_mm'].to_numpy(),
    (df_sum['peak_force_N'] / (0.25 * np.pi * df_sum['diameter_min_mm']**2)).to_numpy(),
    model = 'gamma'
    )
ft_3 = PowerRegression(
    df_sum['diameter_beam_mm'].to_numpy(),
    df_sum['tf_max_beam'].to_numpy(),
    model = 'gamma'
    )

# plot
fig, axs = plt.subplots(1, 3, sharex = True, sharey = True, figsize = (7.5, 3))
axs[0].set_xlim([0, 8])
axs[0].set_ylim([0, 70])
axs[0].set_ylabel(r'Tensile strength $t_u$ [MPa]')
axs[0].set_xlabel('temp')
fig.subplots_adjust(wspace = 0, hspace = 0)
for ft, ax, xt, t in zip([ft_1, ft_2, ft_3], axs, xlabs, titles):
    x = np.linspace(ft.x.min(), ft.x.max(), 251)
    y = ft.predict(x)
    confidence = np.array([0.95, 0.50])
    for c in confidence:
        x_conf, y_conf_lower, y_conf_upper = ft.calc_prediction_interval(level = c)
        ax.fill_between(x_conf, y_conf_lower, y_conf_upper, alpha = 0.20, facecolor = cols[1])
    ax.plot(x, y, c = cols[1], linestyle = '--')
    ax.scatter(ft.x, ft.y, c = cols[0], marker = '+', linewidth = 0.8)
    ax.set_xticks([0, 2, 4, 6])
    ax.text(
        0.03, 0.97, 
        str(r'$t_{u,0}=' + str(round(ft.multiplier, 1)) + ' \\pm ' + str(round(np.sqrt(ft.calc_covariance_matrix()[0,0]), 1)) + '$ MPa'), 
        ha = 'left', va = 'top', transform = ax.transAxes,
        c = cols[1],
        fontsize = 'small'
        )
    ax.text(
        0.03, 0.90, 
        str(r'$\beta_t=' + str(round(ft.exponent, 2)) + ' \\pm ' + str(round(np.sqrt(ft.calc_covariance_matrix()[1,1]), 2)) + '$'), 
        ha = 'left', va = 'top', transform = ax.transAxes,
        c = cols[1],
        fontsize = 'small'
        )
    ax.text(
        0.03, 0.83, 
        str(r'$\kappa=' + str(round(ft.shape, 1)) + '$'), 
        ha = 'left', va = 'top', transform = ax.transAxes,
        c = cols[1],
        fontsize = 'small'
        )
    ax.text(
        0.03, 0.76, 
        str(r'$CV=' + str(round(ft.shape**(-0.5), 3)) + '$'), 
        ha = 'left', va = 'top', transform = ax.transAxes,
        c = cols[1],
        fontsize = 'small'
        )
    ax.set_xlabel(xt)
    ax.set_title(t, size = 'medium')
    
# save figure
fig.savefig(plot_path + 'tensile_strength_comparison.pdf', format = 'pdf', bbox_inches='tight')


## PREDICTED ELASTIC STIFFNESS

# fit
ft_1b = PowerRegression(
    df_sum['diameter_mean_mm'].to_numpy(),
    (df_sum['stiffness_value_N/mm'] * df_sum['spanlength_mm'] / (0.25 * np.pi * df_sum['diameter_mean_mm']**2)).to_numpy(),
    model = 'gamma'
    )
ft_2b = PowerRegression(
    df_sum['diameter_mean_mm'].to_numpy(),
    (df_sum['stiffness_value_N/mm'] * df_sum['arclength_mm'] / (0.25 * np.pi * df_sum['diameter_stiffness_mm']**2)).to_numpy(),
    model = 'gamma'
    )
ft_3b = PowerRegression(
    df_sum['diameter_mean_mm'].to_numpy(),
    df_sum['Ee_MPa'].to_numpy(),
    model = 'gamma'
    )

# plot
fig3, axs3 = plt.subplots(1, 3, sharex = True, sharey = True, figsize = (7.5, 3))
axs3[0].set_xlim([0, 8])
axs3[0].set_ylim([0, 1200])
axs3[0].set_ylabel(r'Elastic stiffness $E_e$ [MPa]')
axs3[0].set_xlabel('temp')
fig3.subplots_adjust(wspace = 0, hspace = 0)
for ft, ax, xt, t in zip([ft_1b, ft_2b, ft_3b], axs3, xlabs, titles):
    x = np.linspace(ft.x.min(), ft.x.max(), 251)
    y = ft.predict(x)
    confidence = np.array([0.95, 0.50])
    for c in confidence:
        x_conf, y_conf_lower, y_conf_upper = ft.calc_prediction_interval(level = c)
        ax.fill_between(x_conf, y_conf_lower, y_conf_upper, alpha = 0.20, facecolor = cols[1])
    ax.plot(x, y, c = cols[1], linestyle = '--')
    ax.scatter(ft.x, ft.y, c = cols[0], marker = '+', linewidth = 0.8)
    ax.set_xticks([0, 2, 4, 6])
    ax.text(
        0.03, 0.97, 
        str(r'$E_{e,0}=' + str(round(ft.multiplier, 1)) + ' \\pm ' + str(round(np.sqrt(ft.calc_covariance_matrix()[0,0]), 1)) + '$ MPa'), 
        ha = 'left', va = 'top', transform = ax.transAxes,
        c = cols[1],
        fontsize = 'small'
        )
    ax.text(
        0.03, 0.90, 
        str(r'$\beta_E=' + str(round(ft.exponent, 2)) + ' \\pm ' + str(round(np.sqrt(ft.calc_covariance_matrix()[1,1]), 2)) + '$'), 
        ha = 'left', va = 'top', transform = ax.transAxes,
        c = cols[1],
        fontsize = 'small'
        )
    ax.text(
        0.03, 0.83, 
        str(r'$\kappa=' + str(round(ft.shape, 1)) + '$'), 
        ha = 'left', va = 'top', transform = ax.transAxes,
        c = cols[1],
        fontsize = 'small'
        )
    ax.text(
        0.03, 0.76, 
        str(r'$CV=' + str(round(ft.shape**(-0.5), 3)) + '$'), 
        ha = 'left', va = 'top', transform = ax.transAxes,
        c = cols[1],
        fontsize = 'small'
        )
    ax.set_xlabel(xt)
    ax.set_title(t, size = 'medium')
    
# save figure
fig3.savefig(plot_path + 'elastic_stiffness_comparison.pdf', format = 'pdf', bbox_inches='tight')



## FAILURE LOCATIONS - STRESS QUANTILES

fig2, axs2 = plt.subplots(1, 4, sharex = False, sharey = True, figsize = (7, 3))
n = 3
window_size = 2 # [mm]
marker_cols = cols[0:3]
marker_cols2 = [m + '99' for m in marker_cols]
marker_shapes = ['+', '2', '1']
labels = ['Not at jaw', 'Top jaw', 'Bottom jaw']


bins = np.linspace(0, 100, 21)
axs2[0].set_ylim([-3, 103])
axs2[0].set_ylabel('Stress quantile at observed\nfailure location ' + r'$q$ [%]')
axs2[0].set_title('a) Cable model', size = 'medium')
axs2[2].set_title('b) Beam model', size = 'medium')

Dr_mean_sorted = [df_sum.diameter_mean_mm[df_sum.clamp_breakage == i] for i in range(n)]
frac_cable_sorted = [100 * df_sum.frac_cable[df_sum.clamp_breakage == i] for i in range(n)]
frac_beam_sorted = [100 * df_sum.frac_beam[df_sum.clamp_breakage == i] for i in range(n)]
for D, f, c, m in zip(Dr_mean_sorted, frac_cable_sorted, marker_cols, marker_shapes):
    axs2[0].scatter(D, f, c = c, marker = m, linewidth = 0.8)    
axs2[1].hist(frac_cable_sorted, orientation = 'horizontal', stacked = True, bins = bins, color = marker_cols2, edgecolor = marker_cols, linewidth = 0.5)
for D, f, c, m, l in zip(Dr_mean_sorted, frac_beam_sorted, marker_cols, marker_shapes, labels):
    axs2[2].scatter(D, f, c = c, marker = m, label = l, linewidth = 0.8)
axs2[2].legend(fontsize = 'small', labelspacing = 0.2, borderpad = 0.2, loc = 'lower right')    
axs2[3].hist(frac_beam_sorted, orientation = 'horizontal', stacked = True, bins = bins, color = marker_cols2, edgecolor = marker_cols, linewidth = 0.5)
for ax in [axs2[0], axs2[2]]:
    ax.set_xlim([0, 7.99])
    ax.set_xlabel(r'Average diameter $D_{avg}$ [mm]')
for ax in [axs2[1], axs2[3]]:
    ax.set_xlim([0, 22])
    ax.set_xlabel(r'$n$')

# adjust axes manuall
fig2.tight_layout()
ratio = 0.3
spac = 0.05
pos = axs2[0].get_position().bounds
w = 0.99 - pos[0] - spac
w1 = w / (2 + 2 * ratio)
w2 = ratio * w / (2 + 2 * ratio)
axs2[0].set_position([pos[0], pos[1], w1, pos[3]])
axs2[1].set_position([pos[0] + w1, pos[1], w2, pos[3]])
axs2[2].set_position([pos[0] + w1 + w2 + spac, pos[1], w1, pos[3]])
axs2[3].set_position([pos[0] + w1 + w2 + spac + w1, pos[1], w2, pos[3]])

# save figure
fig2.savefig(plot_path + 'stress_quintiles.pdf', format = 'pdf', bbox_inches='tight')



### STATISTICS OF FAILURE LOCATION QUANTILES

from scipy.stats import kstest
kstest_cable = kstest(
    df_sum.frac_diameter,
    'uniform',
    )
kstest_beam = kstest(
    df_sum.frac_stress,
    'uniform',
    )


### FAILURE LOCATIONS - EXACT FAILURE POSISTIONS

# group
n = 3
s_D = [df_sum.s_cable_mm.loc[df_sum.clamp_breakage == i].to_numpy() for i in range(n)] 
s_s = [df_sum.s_beam_mm.loc[df_sum.clamp_breakage == i].to_numpy() for i in range(n)] 
s_r = [df_sum.s_breakage_mm.loc[df_sum.clamp_breakage == i].to_numpy() for i in range(n)] 
s_k = [df_sum.s_maxcurvature_mm.loc[df_sum.clamp_breakage == i].to_numpy() for i in range(n)] 

xlim = [-10, 235]
ylim = [-10, 235]
window_size = 2.0
pol = [Polygon(
    np.column_stack((
        [xlim[0], xlim[0] + window_size * np.sqrt(2), xlim[1], xlim[1], xlim[1] - window_size * np.sqrt(2), xlim[0]],
        [ylim[0], ylim[0], ylim[1] - window_size * np.sqrt(2), ylim[1], ylim[1], ylim[0] + window_size * np.sqrt(2)]
        )),
    facecolor = cols[3],
    alpha = 0.5,
    zorder = -20
    ) for i in range(3)]

fig5, axs5 = plt.subplots(1, 3, sharex = True, sharey = True, figsize = (7.5, 3))
for x, y, c, m, l in zip(s_D, s_r, marker_cols, marker_shapes, labels):
    axs5[0].scatter(x, y, c = c, marker = m, linewidth = 0.8, label = l)
for x, y, c, m, l in zip(s_s, s_r, marker_cols, marker_shapes, labels):
    axs5[1].scatter(x, y, c = c, marker = m, linewidth = 0.8, label = l)
for x, y, c, m, l in zip(s_k, s_r, marker_cols, marker_shapes, labels):
    axs5[2].scatter(x, y, c = c, marker = m, linewidth = 0.8, label = l)
for ax, l, p in zip(axs5, ['a) Cable', 'b) Beam', 'c) Initial curvature'], pol):
    ax.set_aspect('equal')
    ax.text(0.03, 0.97, l, ha = 'left', va = 'top', transform = ax.transAxes)
    ax.text(75, 65, '1:1 line' + r'$\pm$2 mm', fontsize = 'small', rotation = 45, c = cols[3])
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.add_patch(p)
axs5[0].set_ylabel(r'Arc length coordinate $s$' + ' at\nobserved failure [mm]')
axs5[0].set_xlabel(r'Arc length coordinate $s$' + '\nat smallest cross-\nsection [mm]')
axs5[1].set_xlabel(r'Arc length coordinate $s$' + '\nat largest predicted\nfibre stress [mm]')
axs5[2].set_xlabel(r'Arc length coordinate $s$' + '\nat largest initial\nroot curvature [mm]')
axs5[1].legend(fontsize = 'small', labelspacing = 0.2, borderpad = 0.2, loc = 'lower center')    
fig5.subplots_adjust(wspace = 0, hspace = 0)

fig5.savefig(plot_path + 'failure_locations.pdf', format = 'pdf', bbox_inches='tight')



### AVERAGE BEAM PROPERTIES

# yield strenth
tu = df_sum['tf_max_beam'].to_numpy()
ty = (df_sum.epsy * df_sum.Ee_MPa).to_numpy()
D = df_sum.diameter_mean_mm.to_numpy()
ft_ty = PowerRegression(D, ty, model = 'gamma')
ft_tytu = PowerRegression(D, ty / tu, model = 'gamma')

Ee = df_sum.Ee_MPa.to_numpy()
Ep = df_sum.Ep_MPa.to_numpy()
D = df_sum.diameter_mean_mm.to_numpy()
ft_EpEe = PowerRegression(D, Ep / Ee, model = 'gamma')
ft_Ep = PowerRegression(D, Ep, model = 'gamma')


### NUMBER OF LOCATIONS PREDICTED CORRECTLY 

window = 2.0

cable_all = df_sum[np.abs(df_sum['s_breakage_mm'] - df_sum['s_cable_mm']) <= window_size]
beam_all = df_sum[np.abs(df_sum['s_breakage_mm'] - df_sum['s_beam_mm']) <= window_size]
maxcurvature_all = df_sum[np.abs(df_sum['s_breakage_mm'] - df_sum['s_maxcurvature_mm']) <= window_size]
random_all = np.sum((2.0 * window) / df_sum.arclength_mm)

df_clamp = df_sum[df_sum.clamp_breakage != 0]
cable_clamp = np.sum(np.abs(df_clamp['s_breakage_mm'] - df_clamp['s_cable_mm']) <= window_size)
beam_clamp = np.sum(np.abs(df_clamp['s_breakage_mm'] - df_clamp['s_beam_mm']) <= window_size)
random_clamp = np.sum((2.0 * window) / df_clamp.arclength_mm)


## COMPARE MEASURES OF TORTUOSITY TO TENSILE STRENGTH

tru = (df_sum.peak_force_N / (0.25 * np.pi * df_sum.diameter_mean_mm**2)).to_numpy()
fig4, axs4 = plt.subplots(1, 4, sharey = True, figsize = (7.5, 2.3))
fig4.subplots_adjust(wspace = 0, hspace = 0)
y = [df_sum.arclength_mm.to_numpy() / df_sum.spanlength_mm.to_numpy(), 
     df_sum.frac_dim.to_numpy(dtype = float), 
     df_sum.k0_avg.to_numpy(), 
     df_sum.k0_max.to_numpy()
     ]
xlab = ['Arc length/span\n length ratio ' + r'$L_s$/$L_r$', 
        'Fractal\n dimension' + r' $N$', 
        'Average\n curvature' + r' $\kappa_{avg}$', 
        'Maximum\n curvature' + r' $\kappa_{max}$'
        ]
xlim = [[1.0, 1.249], [1.0, 1.059], [0.0, 0.099], [0.0, 0.799]]     
axlab = ['a)', 'b)', 'c)', 'd)']
for axi, yi, xlabi, xlimi, axlabi in zip(axs4.flatten(), y, xlab, xlim, axlab):
    print(yi)
    print(tru)
    linft = linregress(yi, tru)
    xft = np.array([yi.min(), yi.max()])
    yft = linft.intercept + xft * linft.slope
    plab = 'p=' + f"{linft.pvalue:.3f}"
    axi.scatter(yi, tru, marker = '+', c = cols[0], linewidth = 0.8)
    axi.plot(xft, yft, c = cols[1], linestyle = '--')
    axi.text(0.97, 0.97, plab, transform = axi.transAxes, ha = 'right', va = 'top', c = cols[1], fontsize = 'small')
    axi.text(0.03, 0.97, axlabi, transform = axi.transAxes, ha = 'left', va = 'top', c = 'k', fontsize = 'small')
    axi.set_xlim(xlimi)
    axi.set_ylim([0.0, 25])
    axi.set_xlabel(xlabi)
axs4[0].set_ylabel(r'Tensile strength [MPa]')

fig4.savefig(plot_path + 'tortuosity_strength.pdf', format = 'pdf', bbox_inches='tight')




### TEST

if False:
    # BIG PLOT OF TENSILE STRENGTH WITH PAPER-IDS
    # plot
    fig, axs = plt.subplots(1, 3, sharex = True, sharey = True, figsize = (15, 10))
    axs[0].set_xlim([1, 7])
    axs[0].set_ylim([0, 60])
    axs[0].set_ylabel(r'Tensile strength $t_u$ [MPa]')
    axs[0].set_xlabel('temp')
    fig.subplots_adjust(wspace = 0, hspace = 0)
    for ft, ax, xt, t in zip([ft_1, ft_2, ft_3], axs, xlabs, titles):
        x = np.linspace(ft.x.min(), ft.x.max(), 251)
        y = ft.predict(x)
        confidence = np.array([0.95, 0.50])
        for c in confidence:
            x_conf, y_conf_lower, y_conf_upper = ft.calc_prediction_interval(level = c)
            ax.fill_between(x_conf, y_conf_lower, y_conf_upper, alpha = 0.20, facecolor = cols[1])
        ax.plot(x, y, c = cols[1], linestyle = '--')
        #ax.scatter(ft.x, ft.y, c = cols[0], marker = '+', linewidth = 0.8)
        for x, y, l in zip(ft.x, ft.y, df_sum.paper_id.to_numpy()):
            ax.text(x, y, l, ha = 'center', va = 'center', alpha = 0.8, size = 8)
        ax.set_xticks([0, 2, 4, 6])
        ax.text(
            0.03, 0.97, 
            str(r'$t_{u,0}=' + str(round(ft.multiplier, 1)) + ' \\pm ' + str(round(np.sqrt(ft.calc_covariance_matrix()[0,0]), 1)) + '$ MPa'), 
            ha = 'left', va = 'top', transform = ax.transAxes,
            c = cols[1],
            fontsize = 'small'
            )
        ax.text(
            0.03, 0.90, 
            str(r'$\beta_t=' + str(round(ft.exponent, 2)) + ' \\pm ' + str(round(np.sqrt(ft.calc_covariance_matrix()[1,1]), 2)) + '$'), 
            ha = 'left', va = 'top', transform = ax.transAxes,
            c = cols[1],
            fontsize = 'small'
            )
        ax.text(
            0.03, 0.83, 
            str(r'$\kappa=' + str(round(ft.shape, 1)) + '$'), 
            ha = 'left', va = 'top', transform = ax.transAxes,
            c = cols[1],
            fontsize = 'small'
            )
        ax.text(
            0.03, 0.76, 
            str(r'$CV=' + str(round(ft.shape**(-0.5), 3)) + '$'), 
            ha = 'left', va = 'top', transform = ax.transAxes,
            c = cols[1],
            fontsize = 'small'
            )
        ax.set_xlabel(xt)
        ax.set_title(t, size = 'medium')

    
    tort = df_sum.arclength_mm / df_sum.spanlength_mm
    k0 = df_sum.k0_max
    ka = df_sum.k0_avg
    stre = (df_sum['peak_force_N'] / (0.25 * np.pi * df_sum['diameter_mean_mm']**2)).to_numpy()
    D = df_sum.diameter_mean_mm
    frc = df_sum.frac_dim.to_numpy()
    frc = np.array([i for i in frc])
    Lr = df_sum.arclength_mm
    Ls = df_sum.spanlength_mm
    
    plt.scatter(tort, stre, c = D)
    plt.scatter(np.log(tort), np.log(stre), c = D)
    plt.scatter(k0, stre, c = D)
    
    plt.scatter(D, stre, c = k0)
    
    import statsmodels.formula.api as smf
    
    df_sum['tu'] = df_sum['peak_force_N'] / (0.25 * np.pi * df_sum['diameter_mean_mm']**2)
    df_sum['logtu'] = np.log(df_sum['tu'])
    df_sum['logD'] = np.log(df_sum.diameter_mean_mm)
    df_sum['logLrLs'] = np.log(df_sum.arclength_mm / df_sum.spanlength_mm)
    df_sum['logk0avg'] = np.log(df_sum.k0_avg)
    df_sum['logk0max'] = np.log(df_sum.k0_max)
    df_sum['logfracdim'] = np.log(df_sum.frac_dim.astype(float))
    model1 = smf.ols(formula = 'logtu ~ logD', data = df_sum).fit()
    model1.summary()
    model2 = smf.ols(formula = 'logtu ~ logD + logLrLs', data = df_sum).fit()
    model2.summary()
    
    df_sum['kaD'] = 0.5 * df_sum.k0_avg * df_sum.diameter_mean_mm
    df_sum['k0D'] = 0.5 * df_sum.k0_max * df_sum.diameter_mean_mm
    df_sum['kaD2'] = df_sum.k0_avg * df_sum.diameter_mean_mm / df_sum.spanlength_mm
    df_sum['k0D2'] = df_sum.k0_max * df_sum.diameter_mean_mm / df_sum.spanlength_mm
    df_sum['k0D3'] = 1.0 - (df_sum.k0_max * df_sum.diameter_mean_mm / df_sum.spanlength_mm)
    df_sum['lfrc'] = np.log(frc)
    smf.ols(formula = 'tu ~ kaD + D', data = df_sum).fit().summary()
    smf.ols(formula = 'tu ~ k0D + D', data = df_sum).fit().summary()
    smf.ols(formula = 'tu ~ kaD2 + D', data = df_sum).fit().summary()
    smf.ols(formula = 'tu ~ k0D2  + D', data = df_sum).fit().summary()
    smf.ols(formula = 'logtu ~ kaD + logD', data = df_sum).fit().summary()
    
    plt.scatter(df_sum.logD, df_sum.logtu, c = df_sum.kaD)
    


    model1 = smf.ols(formula = 'logtu ~ logD + logLrLs', data = df_sum).fit()
    model1.summary()
    model2 = smf.ols(formula = 'logtu ~ logD + k0_avg', data = df_sum).fit()
    model2.summary()
    model3 = smf.ols(formula = 'logtu ~ logD + k0_max', data = df_sum).fit()
    model3.summary()
    model4 = smf.ols(formula = 'logtu ~ logD + logfracdim', data = df_sum).fit()
    model4.summary()

    model2b = smf.ols(formula = 'logtu ~ logD + k0D', data = df_sum).fit()
    model2b.summary()
    model3b = smf.ols(formula = 'logtu ~ logD + kaD', data = df_sum).fit()
    model3b.summary()

