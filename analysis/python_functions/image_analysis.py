from ccma import CCMA
import networkx as nx
import numpy as np
from scipy.signal import savgol_filter
from skimage.draw import polygon2mask
from skimage.filters import scharr
from skimage.measure import label, regionprops
from skimage.morphology import medial_axis
from skan import Skeleton, summarize
from skan.csr import skeleton_to_nx


# calculate best fitting angle of line through x, y point cloud, going through
# origin (x = 0, y = 0), using orthogonal regression
def calc_angle(x, y, yintercept = None):
    if yintercept is None:
        c0 = len(x)
        c1 = np.sum(x)
        c2 = np.sum(y)
        c3 = np.sum(x ** 2)
        c4 = np.sum(x * y)
        c5 = np.sum(y ** 2)
        angle = 0.5 * np.arctan2(
                2.0 * (c0 * c4 - c1 * c2),
                c0 * (c3 - c5) - c1**2 + c2**2
                )
        offset = (c2 / c0) * np.cos(angle) - (c1 / c0) * np.sin(angle)
        return(offset, angle)
    else:
        angle = 0.5 * np.arctan2(
            2.0 * np.sum(x * (y - yintercept)), 
            np.sum(x**2 - (y - yintercept)**2)
            )
        return(angle)    


# expand mask at edges, with circular blob, so full trace can be detected
# also return the postions of both end points
def extract_medial_axis(
        im, 
        fit_distance_multiplier = 1.0,
        extend_distance_multiplier = 3.0,
        plot = False
        ):
    
    ###
    ### MASK IMAGE and EXTEND BEYOND CLAMPS
    ###
    
    # binary image
    im_masked = (im == np.max(im))
    # find corner points
    rc = np.column_stack(np.where(im_masked))
    index_tl = np.argmax(-3 * rc[:, 0] - rc[:, 1])
    index_tr = np.argmax(-3 * rc[:, 0] + rc[:, 1])
    index_bl = np.argmax(3 * rc[:, 0] - rc[:, 1])
    index_br = np.argmax(3 * rc[:, 0] + rc[:, 1])
    # approximate diameters (distance between corner points)
    diam_top = np.sqrt(np.sum((rc[index_tl] - rc[index_tr])**2))
    diam_bottom = np.sqrt(np.sum((rc[index_bl] - rc[index_br])**2))
    # find edges
    edge = scharr(im_masked)
    rc_edge = np.column_stack(np.where(edge))
    # approximate angles/directions top and bottom
    rc_sel_top = rc[(rc[:, 0] <= (0.5 * (rc[index_tl, 0] + rc[index_tr, 0]) + 2 * fit_distance_multiplier * diam_top)), :]
    rc_sel_bot = rc[(rc[:, 0] >= (0.5 * (rc[index_bl, 0] + rc[index_br, 0]) - 2 * fit_distance_multiplier * diam_bottom)), :]
    angle_t_approx = calc_angle(*rc_sel_top.T)[1]
    angle_b_approx = calc_angle(*rc_sel_bot.T)[1]
    # offset angle 
    offset_angle = 0.8 * np.arctan2(1.0, fit_distance_multiplier)    

    # top left
    rc_tl = rc_edge[np.sum((rc_edge - rc[index_tl])**2, axis = 1) <= (fit_distance_multiplier * diam_top)**2]
    rc_tl = rc_tl[rc_tl[:, 1] <= (rc[index_tl, 1] + np.tan(angle_t_approx + offset_angle) * (rc_tl[:, 0] - rc[index_tl, 0]))]
    angle_tl = calc_angle(rc_tl[:, 0] - rc[index_tl, 0], rc_tl[:, 1] - rc[index_tl, 1], yintercept = 0)
    # top right
    rc_tr = rc_edge[np.sum((rc_edge - rc[index_tr])**2, axis = 1) <= (diam_top * fit_distance_multiplier)**2]
    rc_tr = rc_tr[rc_tr[:, 1] >= (rc[index_tr, 1] + np.tan(angle_t_approx - offset_angle) * (rc_tr[:, 0] - rc[index_tr, 0]))]
    angle_tr = calc_angle(rc_tr[:, 0] - rc[index_tr, 0], rc_tr[:, 1] - rc[index_tr, 1], yintercept = 0)
    # find midpoint in top
    if np.isclose(angle_tl, angle_tr):
        r_intersection = rc[index_tl, 0]
        c_intersection = 0.5 * (rc[index_tl, 1] + (rc[index_tr, 1] - (rc[index_tr, 0] - rc[index_tl, 0]) * np.tan(angle_tr)))
    else:
        r_intersection = (
            (rc[index_tl, 1] - rc[index_tr, 1] - rc[index_tl, 0] * np.tan(angle_tl) + rc[index_tr, 0] * np.tan(angle_tr))
            / (np.tan(angle_tr) - np.tan(angle_tl))
            )
        c_intersection = rc[index_tl, 1] + (r_intersection - rc[index_tl, 0]) * np.tan(angle_tl)
    angle_bisection = 0.5 * (angle_tl + angle_tr)
    angle_top = np.arctan2(rc[index_tr, 1] - rc[index_tl, 1], rc[index_tr, 0] - rc[index_tl, 0])
    r_top = (
        (c_intersection - rc[index_tl, 1] - r_intersection * np.tan(angle_bisection) + rc[index_tl, 0] * np.tan(angle_top))
        / (np.tan(angle_top) - np.tan(angle_bisection))
        )
    c_top = c_intersection + (r_top - r_intersection) * np.tan(angle_bisection)
    dist_intersec_top = np.sqrt((r_top - r_intersection)**2 + (c_top - c_intersection)**2)
    d_top = 2.0 * dist_intersec_top * np.abs(np.tan(0.5 * (angle_tl - angle_tr)))
    # add some area above top line (say 1 diameter)
    extend = extend_distance_multiplier * d_top
    rc_polygon = np.stack((
        rc[index_tl],
        rc[index_tl] - extend * np.array([np.cos(angle_bisection), np.sin(angle_bisection)]),
        rc[index_tr] - extend * np.array([np.cos(angle_bisection), np.sin(angle_bisection)]),
        #rc[index_tl] - extend * np.array([np.cos(angle_tl), np.sin(angle_tl)]),
        #rc[index_tr] - extend * np.array([np.cos(angle_tr), np.sin(angle_tr)]),
        rc[index_tr]
        ))
    top_polygon = polygon2mask(im_masked.shape, rc_polygon)
    im_masked[top_polygon] = np.max(im_masked)
    
    # bottom left
    rc_bl = rc_edge[np.sum((rc_edge - rc[index_bl])**2, axis = 1) <= (fit_distance_multiplier * diam_bottom)**2]
    rc_bl = rc_bl[rc_bl[:, 1] <= (rc[index_bl, 1] + np.tan(angle_b_approx - offset_angle) * (rc_bl[:, 0] - rc[index_bl, 0]))]
    angle_bl = calc_angle(rc_bl[:, 0] - rc[index_bl, 0], rc_bl[:, 1] - rc[index_bl, 1], yintercept = 0)
    # bottom right
    rc_br = rc_edge[np.sum((rc_edge - rc[index_br])**2, axis = 1) <= (fit_distance_multiplier * diam_bottom)**2]
    rc_br = rc_br[rc_br[:, 1] >= (rc[index_br, 1] + np.tan(angle_b_approx + offset_angle) * (rc_br[:, 0] - rc[index_br, 0]))]
    angle_br = calc_angle(rc_br[:, 0] - rc[index_br, 0], rc_br[:, 1] - rc[index_br, 1], yintercept = 0)
    # find midpoint in bottom
    if np.isclose(angle_bl, angle_br):
        r_intersection = rc[index_bl, 0]
        c_intersection = 0.5 * (rc[index_bl, 1] + (rc[index_br, 1] - (rc[index_br, 0] - rc[index_bl, 0]) * np.tan(angle_br)))
    else:
        r_intersection = (
            (rc[index_bl, 1] - rc[index_br, 1] - rc[index_bl, 0] * np.tan(angle_bl) + rc[index_br, 0] * np.tan(angle_br))
            / (np.tan(angle_br) - np.tan(angle_bl))
            )
        c_intersection = rc[index_bl, 1] + (r_intersection - rc[index_bl, 0]) * np.tan(angle_bl)
    angle_bisection = 0.5 * (angle_bl + angle_br)
    angle_bottom = np.arctan2(rc[index_br, 1] - rc[index_bl, 1], rc[index_br, 0] - rc[index_bl, 0])
    r_bottom = (
        (c_intersection - rc[index_bl, 1] - r_intersection * np.tan(angle_bisection) + rc[index_bl, 0] * np.tan(angle_bottom))
        / (np.tan(angle_bottom) - np.tan(angle_bisection))
        )
    c_bottom = c_intersection + (r_bottom- r_intersection) * np.tan(angle_bisection)
    dist_intersec_bottom = np.sqrt((r_bottom - r_intersection)**2 + (c_bottom - c_intersection)**2)
    d_bottom = 2.0 * dist_intersec_bottom * np.abs(np.tan(0.5 * (angle_bl - angle_br)))
    # add some area above top line (say 1 diameter)
    extend = extend_distance_multiplier * d_bottom
    rc_polygon = np.stack((
        rc[index_bl],
        rc[index_bl] + extend * np.array([np.cos(angle_bisection), np.sin(angle_bisection)]),
        rc[index_br] + extend * np.array([np.cos(angle_bisection), np.sin(angle_bisection)]),
        #rc[index_bl] + extend * np.array([np.cos(angle_bl), np.sin(angle_bl)]),
        #rc[index_br] + extend * np.array([np.cos(angle_br), np.sin(angle_br)]),
        rc[index_br]
        ))
    bottom_polygon = polygon2mask(im_masked.shape, rc_polygon)
    im_masked[bottom_polygon] = np.max(im_masked)
    
    
    ###
    ### EXTRACT AXIS, USING MEDIAL AXIS ALGORITHM
    ###
    
    # binary image (0, 1) from image mask (0, 255)
    im_binary = (im_masked == np.max(im_masked))
    # get medial axis    
    medial, medial_dist = medial_axis(im_binary, return_distance = True)
    # get skeleton, and summary
    skel = Skeleton(
        medial * medial_dist, 
        source_image = im_binary, 
        value_is_height = True
        )
    summ = summarize(skel, separator = '_', value_is_height = True)
    # make networkx Graph object
    g = skeleton_to_nx(skel, summary = summ)
    attrs = {
        (int(i), int(j), 0): {'weight': float(w)}
        for i, j, w in zip(
                summ.node_id_src.to_numpy(), 
                summ.node_id_dst.to_numpy(), 
                summ.branch_distance.to_numpy()
                )
        }
    nx.set_edge_attributes(g, attrs)
    g2 = nx.Graph(g)
    # get longest shortest path
    ppp = nx.all_pairs_dijkstra_path_length(g2, weight = 'weight')
    res_all = np.array([[i[0], max(i[1], key = i[1].get), max(i[1].values())] for i in ppp])
    res = res_all[np.argmax(res_all[:, 2]), :2].astype('int')
    pth = nx.shortest_path(g2, res[0], res[1], weight = 'weight')
    # get coordinates of each segment of the shortest longest path   
    prc = [
        g2[p0][p1]['path'] if g2[p0][p1]['indices'][0] == p0 else np.flip(g2[p0][p1]['path'], axis = 0)
        for p0, p1 in zip(pth[:-1], pth[1:])
        ]
    # remove those segments that are entirely outside root domain
    prc2 = [p for p in prc if any(p[:, 0] > r_top) and any(p[:, 0] < r_bottom)]
    # concatenate
    points_rc = np.concatenate((prc2[0], *[p[1:, :] for p in prc2[1:]]), axis = 0)
    if points_rc[0, 0] > points_rc[-1, 0]:
        points_rc = np.flip(points_rc, axis = 0)
    diameter_px = 2.0 * medial_dist[tuple(points_rc.T)]
  
    
    ###
    ### RETURN
    ###
    
    return({
        'points': points_rc,
        'diameter': diameter_px,
        'ends': np.array([[r_top, c_top], [r_bottom, c_bottom]])
        })


def rc2xy(rc, ends_rc, scale = 1.0, angle = 0.0):
    r, c = rc.T
    x = scale * ((r - ends_rc[-1, 0]) * np.cos(angle) + (c - ends_rc[-1, 1]) * np.sin(angle))
    y = scale * (-(r - ends_rc[-1, 0]) * np.sin(angle) + (c - ends_rc[-1, 1]) * np.cos(angle))
    return(np.column_stack((x, y)))
    

def xy2rc(xy, ends_rc, scale = 1.0, angle = 0.0):
    x, y = xy.T
    r = ends_rc[-1, 0] + (x * np.cos(angle) - y * np.sin(angle)) / scale
    c = ends_rc[-1, 1] + (x * np.sin(angle) + y * np.cos(angle)) / scale
    return(np.column_stack((r, c)))


def create_path(
        axis_left, 
        axis_right, 
        span_length_mm = 190.0,
        filter_length_axis_mm = 5.0,
        filter_length_diameter_mm = 20.0,
        polyorder = 3,
        n = 2001
        ):
    
    
    ###
    ### Combine axis to create single set of xyz-points
    ###
    
    # coordinate transformations - left
    angle_left = np.arctan2(
        axis_left['ends'][0, 1] - axis_left['ends'][1, 1], 
        axis_left['ends'][0, 0] - axis_left['ends'][1, 0]
        )
    length_px_left = np.sqrt(np.sum(np.diff(axis_left['ends'], axis = 0)**2))
    scale_left = span_length_mm / length_px_left
    xz = np.flip(rc2xy(axis_left['points'], axis_left['ends'], scale = scale_left, angle = angle_left), axis = 0)
    # coordinate transformations - right
    angle_right = np.arctan2(
        axis_right['ends'][0, 1] - axis_right['ends'][1, 1], 
        axis_right['ends'][0, 0] - axis_right['ends'][1, 0]
        )
    length_px_right = np.sqrt(np.sum(np.diff(axis_right['ends'], axis = 0)**2))
    scale_right = span_length_mm / length_px_right
    xy = np.flip(rc2xy(axis_right['points'], axis_right['ends'], scale = scale_right, angle = angle_right), axis = 0)
    # interpolate and make single, 3D point cloud
    x_unique = np.unique(np.concatenate((xy[:, 0], xz[:, 0])))
    y_unique = np.interp(x_unique, xy[:, 0], xy[:, 1])
    z_unique = np.interp(x_unique, xz[:, 0], xz[:, 1])
    ds = np.sqrt(np.diff(x_unique)**2 + np.diff(y_unique)**2 + np.diff(z_unique)**2)
    s = np.append(0.0, np.cumsum(ds))
    
    index_start = np.argmin((x_unique - 0.0)**2)
    index_end = np.argmin((x_unique - span_length_mm)**2)
    n_out = int(np.round(len(s) / (index_end - index_start) * n))
    s_out = np.linspace(np.min(s), np.max(s), n_out)
    xyz = np.column_stack((
        np.interp(s_out, s, x_unique),
        np.interp(s_out, s, y_unique),
        np.interp(s_out, s, z_unique)
        ))
    
    
    ###
    ### MAKE PATH and CALCULATE CURVATURE
    ###
    
    # estimate filter length, in pixels
    filter_length_axis_px = int(np.ceil(filter_length_axis_mm / np.max(s) * len(s)))
    # filter
    ccma = CCMA(w_ma = filter_length_axis_px, w_cc = filter_length_axis_px)
    xyz_fitted = ccma.filter(xyz)
    # mask
    mask = (xyz_fitted[:, 0] >= 0.0) & (xyz_fitted[:, 0] <= span_length_mm)
    # curvature (inverse of radius)
    #curvature_axis = _get_curvature_vectors(xyz_fitted)
    #curvature = np.linalg.norm(curvature_axis, axis = 1)
    # arc length
    ds_fitted = np.sqrt(np.sum(np.diff(xyz_fitted[mask, :], axis = 0)**2, axis = 1))
    s_fitted = np.append(0.0, np.cumsum(ds_fitted))
    
    
    ###
    ### DIAMETERS ###
    ###
        
    filter_length_diameter_left_px = int(filter_length_diameter_mm / scale_left)
    filter_length_diameter_right_px = int(filter_length_diameter_mm / scale_right)
    # filt_left = _get_weights(filter_length_diameter_left_px)
    # filt_right = _get_weights(filter_length_diameter_right_px)
    # d_filt_left_px = np.convolve(filt_left[-1], axis_left['diameter'], mode = 'same') 
    # d_filt_right_px = np.convolve(filt_right[-1], axis_right['diameter'], mode = 'same') 
    d_filt_left_px = savgol_filter(axis_left['diameter'], filter_length_diameter_left_px, polyorder = polyorder)
    d_filt_right_px = savgol_filter(axis_right['diameter'], filter_length_diameter_right_px, polyorder = polyorder)

    # interpolate          
    d_left = np.interp(x_unique, xz[:, 0], d_filt_left_px) * scale_left
    d_right = np.interp(x_unique, xy[:, 0], d_filt_right_px) * scale_right
    diameter = np.column_stack((
        np.interp(s_out, s, d_right),
        np.interp(s_out, s, d_left)        
        ))

    
    ###
    ### FAILURE POSITION
    ###
    
    # convert to xyz
    failure_xy = rc2xy(axis_right['failure'], axis_right['ends'], scale = scale_right, angle = angle_right)
    failure_xz = rc2xy(axis_left['failure'], axis_left['ends'], scale = scale_left, angle = angle_left)
    index_failure_right = np.argmin(np.sum((xyz_fitted[mask, :][:, [0, 1]] - failure_xy)**2, axis = 1))
    index_failure_left = np.argmin(np.sum((xyz_fitted[mask, :][:, [0, 2]] - failure_xz)**2, axis = 1))
    breakage_right = np.full(len(s_fitted), False)
    breakage_right[index_failure_right] = True
    breakage_left = np.full(len(s_fitted), False)
    breakage_left[index_failure_left] = True

    
    ###
    ### CREATE OUTPUT DATAFRAME
    ###
        
    # positions in image coordinates
    rc_left = xy2rc(xyz_fitted[:, [0, 2]], axis_left['ends'], scale = scale_left, angle = angle_left)
    rc_right = xy2rc(xyz_fitted[:, [0, 1]], axis_right['ends'], scale = scale_right, angle = angle_right)

    # make dataframe - flip right image y-coordinates to align with 3D cartesian system chosen
    df = {
        's_mm': s_fitted,
        'x_mm': xyz_fitted[mask, 0],
        'y_mm': -xyz_fitted[mask, 1],
        'z_mm': xyz_fitted[mask, 2],        
        'diameter_y_mm': diameter[mask, 0],
        'diameter_z_mm': diameter[mask, 1],
        #'curvature_rad_per_mm': curvature[mask],
        'breakage_y': breakage_right.astype(int),
        'breakage_z': breakage_left.astype(int),
        'row_left': rc_left[mask, 0],
        'column_left': rc_left[mask, 1],
        'row_right': rc_right[mask, 0],
        'column_right': rc_right[mask, 1]
        }
        
    return(df)
    

def create_polygon(im, ends, span_length_mm = 190.0, left = True):
    im_masked = (im == np.max(im))
    angle = np.arctan2(ends[0, 1] - ends[1, 1], ends[0, 0] - ends[1, 0])
    length_px = np.sqrt(np.sum(np.diff(ends, axis = 0)**2))
    scale = span_length_mm / length_px
    im_label = label(im_masked)
    props = regionprops(im_label)
    index_max = np.argmax(np.array([p.area for p in props]))
    coords_rc = boundary_tracing(props[index_max])
    coords_xy = rc2xy(coords_rc, ends, scale = scale, angle = angle)
    if left is True:
        return({
            'x_mm': coords_xy[:, 0],
            'z_mm': coords_xy[:, 1],
            'row': coords_rc[:, 0],
            'column': coords_rc[:, 1],
            })
    else:
        return({
            'x_mm': coords_xy[:, 0],
            'y_mm': -coords_xy[:, 1],
            'row': coords_rc[:, 0],
            'column': coords_rc[:, 1],
            })


def moore_neighborhood(current, backtrack):  # y, x
    """Returns clockwise list of pixels from the moore neighborhood of current\
    pixel:
    The first element is the coordinates of the backtrack pixel.
    The following elements are the coordinates of the neighboring pixels in
    clockwise order.

    Based on https://stackoverflow.com/questions/25379752/how-can-i-extract-the-boundary-curve-of-an-image-region-in-scikit-image

    Parameters
    ----------
    current ([y, x]): Coordinates of the current pixel
    backtrack ([y, x]): Coordinates of the backtrack pixel

    Returns
    -------
    List of coordinates of the moore neighborood pixels, or 0 if the backtrack
    pixel is not a current pixel neighbor
    """

    operations = np.array([[-1, 0], [-1, 1], [0, 1], [1, 1], [1, 0], [1, -1],
                           [0, -1], [-1, -1]])
    neighbors = (current + operations).astype(int)

    for i, point in enumerate(neighbors):
        if np.all(point == backtrack):
            # we return the sorted neighborhood
            return np.concatenate((neighbors[i:], neighbors[:i]))
    return 0


def boundary_tracing(region):
    """Coordinates of the region's boundary. The region must not have isolated
    points.

    Parameters
    ----------
    region : obj
        Obtained with skimage.measure.regionprops()

    Returns
    -------
    boundary : 2D array
        List of coordinates of pixels in the boundary
        The first element is the most upper left pixel of the region.
        The following coordinates are in clockwise order.
    """

    # creating the binary image
    coords = region.coords
    maxs = np.amax(coords, axis=0)
    binary = np.zeros((maxs[0] + 2, maxs[1] + 2))
    x = coords[:, 1]
    y = coords[:, 0]
    binary[tuple([y, x])] = 1

    # initilization
    # starting point is the most upper left point
    idx_start = 0
    while True:  # asserting that the starting point is not isolated
        start = [y[idx_start], x[idx_start]]
        focus_start = binary[start[0]-1:start[0]+2, start[1]-1:start[1]+2]
        if np.sum(focus_start) > 1:
            break
        idx_start += 1

    # Determining backtrack pixel for the first element
    if (binary[start[0] + 1, start[1]] == 0 and
            binary[start[0]+1, start[1]-1] == 0):
        backtrack_start = [start[0]+1, start[1]]
    else:
        backtrack_start = [start[0], start[1] - 1]

    current = start
    backtrack = backtrack_start
    boundary = []
    counter = 0

    while True:
        neighbors_current = moore_neighborhood(current, backtrack)
        y = neighbors_current[:, 0]
        x = neighbors_current[:, 1]
        idx = np.argmax(binary[tuple([y, x])])
        boundary.append(current)
        backtrack = neighbors_current[idx-1]
        current = neighbors_current[idx]
        counter += 1

        if (np.all(current == start) and np.all(backtrack == backtrack_start)):
            break

    return np.array(boundary)