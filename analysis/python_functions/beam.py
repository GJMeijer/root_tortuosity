import numpy as np
import pandas as pd
from scipy.integrate import quad, cumulative_trapezoid, solve_bvp
from scipy.interpolate import make_splrep, make_splprep, PPoly
from scipy.optimize import root_scalar
from scipy.stats import linregress


#################
### 3-D SHAPE ###
#################

class Shape3D:
    """
    Class for three-dimensional shape, described by a medial axis and a 
    diameter, both fitted as splines
    
    ...
    
    Attributes
    ----------
    x : np.ndarray
        known positions along shape axis (size n*3)
    diameter : np.ndarray
        known diameters at each location in x (size n)
    spline_coords : np.ndarray
        spline coordinates at known positions in x (size n)
    spline_x : scipy.interpolate.BSpline
        fitting spline for position x as function of spline coordinate v
    spline_diameter : scipy.interpolate.BSpline
        fitting spline for diameter as function of spline coordinate v
    
    Methods
    -------
    calc_position(v, order):
        calculate (derivative of) positions using spline interpolation
    calc_coord_system(v):
        calculate local coordinate system matrix
    calc_rotation_angles(v):
        calculate euler rotation angles
    calc_curvature(v):
        calculate curvature vector
    calc_arclength(start, end)
        calculate arc length along (segment of) medial axis
    calc_areainverse_integral(start, end)
        integrate inverse cross-sectional area along medial axis
    calc_average_diameter(start, end)
        calculate average diameter along medial axis
    create_dataframe(n_points)
        create a pandas dataframe with data for shape at discrete points
        
    """
    
    def __init__(
            self,
            x: np.ndarray,
            diameter: float | np.ndarray,
            spline_order: int = 3
            ):
        """
        Initiate three-dimensional root shape class

        Parameters
        ----------
        x : np.ndarray (size n*3)
            Array with positions of known (x, y, z) coordinates along the axis
        diameter: float | np.ndarray (size n)
            Diameter at every position in x
        spline_order : int, optional
            Spline polynomrial order for fitting. The default is 3.

        """
        if not isinstance(x, np.ndarray):
            raise TypeError('x must be a 2-D numpy array')
        if not x.ndim == 2:
            raise TypeError('x must be a 2-D numpy array')
        if not x.shape[0] > 1:
            raise TypeError('x must contain at least two points (rows)')
        if not x.shape[1] == 3:
            raise TypeError('x must contain three dimensions (3 columns)')
        self.x = x
        self.spline_coords = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(x, axis = 0), axis = 1)))
        self.spline_x, _ = make_splprep(x.transpose(), u = self.spline_coords, k = spline_order)
        if not (isinstance(diameter, np.ndarray) or isinstance(diameter, float)):
            raise TypeError('diameter must be of type float or numpy array')
        if np.isscalar(diameter):
            diameter = np.full(x.shape[0], diameter)
        elif len(diameter) != x.shape[0]:
            raise ValueError('diameter must be scalar or have some number of elements as x')
        self.diameter = diameter
        self.spline_diameter = make_splrep(
            self.spline_coords,
            self.diameter,
            k = spline_order
            )
    
    
    def calc_position(
            self,
            v: np.ndarray,
            order: int = 0
            ):
        """
        Calculate derivatives of position vectors x with respect to the 
        arc-length position s

        Parameters
        ----------
        v : np.ndarray (size n)
            vector with spline coordinates
        order : int, optional
            derivative order. The default is 0.

        Returns
        -------
        np.ndarray (size 3*n)
            derivative of three-dimensional position (x, y, z) with respect to
            arc length coordinate s, for each position in v

        """
        if order == 0:
            return(self.spline_x(v))
        else:
            dx_dv = self.spline_x(v, nu = 1)
            ds_dv = np.linalg.norm(dx_dv, axis = 0)
            if order == 1:
                return(dx_dv / ds_dv)
            else:
                d2x_dv2 = self.spline_x(v, nu = 2)
                d2s_dv2 = np.sum(dx_dv * d2x_dv2, axis = 0) / ds_dv
                d2v_ds2 = -d2s_dv2 * ds_dv**(-3)
                if order == 2:
                    return(d2x_dv2 * ds_dv**(-2) + dx_dv * d2v_ds2)
                else:
                    raise ValueError('derivatives higher than second-order not yet implemented')

                    
    def calc_coord_system(
            self,
            v: np.ndarray
            ):
        """
        Calculate the local coordinate system at spline coordinates v.
        
        This local right-handed Cartesian coordinate system is defined by 
        three orthogonal unit axes x', y' and z':
        - the x'-axis aligns with the medial axis of the 3-D shape
        - the y'-axis is located in the (global) x,y plane
        - the z'-axis is the cross-product of x' and y'

        Parameters
        ----------
        v : np.ndarray (size n)
            vector with spline coordinates

        Returns
        -------
        np.ndarray (size 3*3*n)
            local coordinate system for each location n along the spline

        """
        dx_ds, dy_ds, dz_ds = self.calc_position(v, order = 1)
        sq = np.sqrt(dx_ds**2 + dy_ds**2)
        Lambda0 = np.zeros((3, 3, *np.shape(v)))
        Lambda0[0, 0, ...] = dx_ds
        Lambda0[1, 0, ...] = dy_ds
        Lambda0[2, 0, ...] = dz_ds
        Lambda0[0, 1, ...] = -dy_ds / sq
        Lambda0[1, 1, ...] = dx_ds / sq
        Lambda0[0, 2, ...] = -dx_ds * dz_ds / sq
        Lambda0[1, 2, ...] = -dy_ds * dz_ds / sq
        Lambda0[2, 2, ...] = sq
        return(Lambda0)
    
    
    def calc_rotation_angles(
            self,
            v: np.ndarray
            ) -> np.ndarray:
        """
        Calculate set rotational angles
        
        Calculate the magnitudes of three successive rotational angles that 
        together create the local coodinate system (see function 
        `calc_coord_system()`).
        
        The three rotations are defined by taking the global Cartesian system
        (three-dimensional identity matrix) and applying the three rotations as 
        follows:
        * rotation around x-axis (positive from y to z)
        * rotation around y'-axis (positive from z' to x')
        * rotation around z''-axis (positive from y'' to z'')

        Parameters
        ----------
        v : np.ndarray (size n)
            vector with spline coordinates

        Returns
        -------
        np.ndarray
            array (size 3*n) with thre three succesive rotations, for each 
            position n in v.

        """
        dx_ds, dy_ds, dz_ds = self.calc_position(v, order = 1)
        return(np.stack((
            np.zeros_like(v),
            np.arcsin(-dz_ds),
            np.arctan2(dy_ds, dx_ds)
            ), axis = 0))
        
        
    def calc_curvature(
            self,
            v: np.ndarray
            ):
        """
        Calculate initial curvature vector ('k'), defined in the local
        coordinate system.

        Parameters
        ----------
        v : np.ndarray (size n)
            vector with spline coordinates

        Returns
        -------
        np.ndarray (size 3*n) 
            initial curvature vectors for each point n
        
        """
        dx_ds, dy_ds, dz_ds = self.calc_position(v, order = 1)
        d2x_ds2, d2y_ds2, d2z_ds2 = self.calc_position(v, order = 2)
        return(np.stack((
            dz_ds * (dx_ds * d2y_ds2 - d2x_ds2 * dy_ds) / (dx_ds**2 + dy_ds**2),
            -d2z_ds2 / np.sqrt(dx_ds**2 + dy_ds**2),
            (dx_ds * d2y_ds2 - d2x_ds2 * dy_ds) / np.sqrt(dx_ds**2 + dy_ds**2)
            ), axis = 0))
    
    
    def calc_arclength(
            self,
            start: float | int | None = None,
            end: float | int | None = None
            ) -> float:
        """
        Calculate root arc length from spline interpolation describing the 
        three-dimensional root axis as function of spline coordinate 'v'. 
        
        Arc length is calculates as:
            L_r = int_{v=start}^{end} ds_dv * dv
        where:
            ds_dv = sqrt(dx0_dv**2 + dy0_dv**2 + dz0_dv**2)
        
        This integral is numerically evaluated using scipy's `quad()` 
        integration function.

        Parameters
        ----------
        start : float | int | None, optional
            Starting position of integral, in spline coordinates. The default 
            is None, in which case the first known coordiante along the axis is
            used
        end : float | int | None, optional
            End position of integral, in spline coordinates. The default 
            is None, in which case the last known coordinate along the root is 
            used

        Returns
        -------
        float
            arc length value

        """
        start = self.spline_coords[0] if start is None else start
        end = self.spline_coords[-1] if end is None else end
        return(quad(
            lambda x: np.linalg.norm(self.spline_x(x, nu = 1), axis = 0),
            start, 
            end, 
            limit = 50 * len(self.spline_coords)
            )[0])
    
    
    def calc_areainverse_integral(
            self,
            start: float | int | None = None,
            end: float | int | None = None
            ) -> float:
        """
        Calculate the integral of the inverse root cross-sectional area along the
        root axis (s), using fitted splines for the intial position (x0) and 
        diameter (D). Both splines are fitted as function of spline coordinate (v).
        
        Integral is:
            output = int_{v=start}^{end} ds_dv / A * dv
        where:
            ds_dv = sqrt(dx0_dv**2 + dy0_dv**2 + dz0_dv**2)
            A = pi / 4 * D**2
        
        This integral is numerically evaluated using scipy's `quad()` integration
        function.
    
        Parameters
        ----------
        start : float | int | None, optional
            Starting position of integral, in spline coordinates. The default 
            is None, in which case the first known coordiante along the axis is
            used
        end : float | int | None, optional
            End position of integral, in spline coordinates. The default 
            is None, in which case the last known coordinate along the root is 
            used
    
        Returns
        -------
        float
            integral of 1/A along root axis s.
    
        """
        start = self.spline_coords[0] if start is None else start
        end = self.spline_coords[-1] if end is None else end
        return(quad(
            lambda x: np.linalg.norm(self.spline_x(x, nu = 1), axis = 0) / (0.25 * np.pi * self.spline_diameter(x)**2),
            start, 
            end,
            limit = 50 * len(self.spline_coords)
            )[0])
    
    
    def calc_average_diameter(
            self,
            start: float | int | None = None,
            end: float | int | None = None
            ) -> float:
        """
        Calculate the average diameter along the arc length coordinate (s) of 
        the shape.
        
        Uses the fitted splines for the intial position (x0) and diameter (D). 
        Both splines are fitted as function of spline coordinate (v).
        
        Integral is:
            output = int_{v=start}^{end} D * ds_dv * dv
        where:
            ds_dv = sqrt(dx0_dv**2 + dy0_dv**2 + dz0_dv**2)

        Parameters
        ----------
        start : float | int | None, optional
            Starting position of integral, in spline coordinates. The default 
            is None, in which case the first known coordiante along the axis is
            used
        end : float | int | None, optional
            End position of integral, in spline coordinates. The default 
            is None, in which case the last known coordinate along the root is 
            used

        Returns
        -------
        float
            Average diameter.

        """
        start = self.spline_coords[0] if start is None else start
        end = self.spline_coords[-1] if end is None else end
        D_integral = quad(
            lambda x: np.linalg.norm(self.spline_x(x, nu = 1), axis = 0) * self.spline_diameter(x),
            start, 
            end,
            limit = 50 * len(self.spline_coords)
            )[0]
        return(D_integral / self.calc_arclength(start, end))
    
    
    def calc_sd_diameter(
            self,
            start: float | int | None = None,
            end: float | int | None = None
            ) -> float:
        """
        Calculate the standard deviation of the diameter along the arc length 
        coordinate (s) of the shape.
        
        Uses the fitted splines for the intial position (x0) and diameter (D). 
        Both splines are fitted as function of spline coordinate (v).
        
        Integral is:
            sd = sqrt(A / L_r)
        where:
            A = int_{v=start}^{end} (D - D_avg)**2 * ds_dv * dv
            ds_dv = sqrt(dx0_dv**2 + dy0_dv**2 + dz0_dv**2)
            L_r = arc length of the root

        Parameters
        ----------
        start : float | int | None, optional
            Starting position of integral, in spline coordinates. The default 
            is None, in which case the first known coordiante along the axis is
            used
        end : float | int | None, optional
            End position of integral, in spline coordinates. The default 
            is None, in which case the last known coordinate along the root is 
            used

        Returns
        -------
        float
            Standard devation of diameter along the root axis

        """
        start = self.spline_coords[0] if start is None else start
        end = self.spline_coords[-1] if end is None else end
        D_avg = self.calc_average_diameter(start, end)
        L_r = self.calc_arclength(start, end)
        A = quad(
            lambda x: (self.spline_diameter(x) - D_avg)**2 * np.linalg.norm(self.spline_x(x, nu = 1), axis = 0),
            start, 
            end,
            limit = 50 * len(self.spline_coords)
            )[0]
        return(np.sqrt(A / L_r))
    
    
    def calc_minmax_diameter(
            self,
            start: float | int | None = None,
            end: float | int | None = None
            ) -> float:
        start = self.spline_coords[0] if start is None else start
        end = self.spline_coords[-1] if end is None else end
        dD_dv = self.spline_diameter.derivative(1)
        v_roots_all = PPoly.from_spline(dD_dv).roots()
        v_roots = v_roots_all[(v_roots_all >= 0.0) & (v_roots_all <= 1.0)]
        v = np.unique(np.append(0.0, np.append(v_roots, 1.0)))
        D = self.spline_diameter(v)
        return(D.min(), D.max(), v[np.argmin(D)], v[np.argmax(D)])
               
    
    def create_dataframe(
            self,
            n_points = 101
            ) -> pd.DataFrame:
        """
        Create pandas DataFrame with initial beam positions

        Parameters
        ----------
        n_points : int, optional
            number of points along the root axis to calculate results at. Will
            be equally spaced along the spline coordinate v. The default is 
            101.

        Returns
        -------
        pandas.DataFrame:
            pandas DataFrame with calculated parameters:
            * v: spline position
            * s: arc length position
            * x, y, z: global position coordinates
            * theta1, 2, 3: rotational angles
            * k1, 2, 3: initial curvatures

        """
        v = np.linspace(self.spline_coords[0], self.spline_coords[-1], n_points)
        s = np.append(0.0, np.cumsum([
            self.calc_arclength(start, end)
            for start, end in zip(v[:-1], v[1:])
            ]))
        x = self.spline_x(v)
        diameter = self.spline_diameter(v)
        theta = self.calc_rotation_angles(v)
        k = self.calc_curvature(v)
        return(pd.DataFrame({
            'v': v, 's': s, 'diameter': diameter,
            'x': x[0, :], 'y': x[1, :], 'z': x[2, :],
            'theta1': theta[0, :], 'theta2': theta[1, :], 'theta3': theta[2, :],
            'k1': k[0, :], 'k2': k[1, :], 'k3': k[2, :]
            }))
    
    
    def calc_fractal_length(self, scale, offset = 0.0, n_points = 1000):
        v = np.linspace(self.spline_coords[0], self.spline_coords[-1], n_points)
        x = self.spline_x(v).T
        A = x[:-1, :]
        B = x[1:, :]
        V = B - A
        v_dot_v = np.einsum('ij,ij->i', V, V)
        x0 = [x[0, :]]
        flag = True
        while True:
            if flag is True:
                radius = (1.0 - offset) * scale
                flag = False
            else:
                radius = scale            
            C = x0[-1]
            if np.linalg.norm(x[-1, :] - C) <= radius:
                x0.append(x[-1, :])
                break
            U = C - A
            u_dot_v = np.einsum('ij,ij->i', U, V)
            u_dot_u = np.einsum('ij,ij->i', U, U)
            a = v_dot_v
            b = -2.0 * u_dot_v
            c = u_dot_u - radius**2
            D = b**2 - 4.0 * a * c
            valid = (D >= 0)
            T = np.column_stack((
                (-b[valid] - np.sqrt(D[valid])) / (2.0 * a[valid]),
                (-b[valid] + np.sqrt(D[valid])) / (2.0 * a[valid])
                ))
            T_mask = (T >= 0.0) & (T <= 1.0)
            row, col = np.nonzero(T_mask)
            Ti = T[np.max(row), col[row == row.max()].max()]
            i = np.nonzero(valid)[0][np.max(row)]
            x0.append(A[i, :] + Ti * (B[i, :] - A[i, :]))
        return(np.sum(np.linalg.norm(np.diff(np.array(x0), axis = 0), axis = 1)))
    
    
    def calc_fractal_dimension(
            self,
            scale_min = 1.0,
            scale_max = 190.0,
            n_scale = 100,
            n_points = 1000,
            n_offset = 10
            ):
        scales = np.logspace(np.log10(scale_min), np.log10(scale_max), n_scale)
        offsets = np.linspace(0.0, 1.0, n_offset + 1)[:-1]
        L = np.array([[self.calc_fractal_length(scale, offset, n_points) for scale in scales] for offset in offsets])
        Lavg = L.mean(axis = 0)
        ft = linregress(np.log(1.0 / scales), np.log(Lavg / scales))
        return({
            'dimension': ft.slope, 
            'scales': scales,
            'lengths': Lavg
            })
        


################
### GEOMETRY ###
################

def calc_local_coord_system(
        theta: np.ndarray, 
        jacobian: bool = False
        ) -> np.ndarray:
    """
    Calculate three-dimensional (local) coordinate system axes, as function of 
    three subsequent rotations, and defined in global coordinates
    
    The three rotations are defined by taking the global Cartesian system
    (three-dimensional identity matrix) and applying the three rotations as 
    follows:
    * rotation around x-axis (positive from y to z)
    * rotation around y'-axis (positive from z' to x')
    * rotation around z''-axis (positive from y'' to z'')

    Parameters
    ----------
    theta : np.ndarray (size 3*n, or 3)
        (Series of) three rotations for each of n seperate locations
    jacobian : bool, optional
        If True, instead of returning the coordinate system, return the 
        derivative of the coordinate system with respect to each of the three 
        rotations. The default is False.

    Returns
    -------
    numpy array. Size 3*3*n when `jacobian = False`. Size 3*3*3*n when 
    `jacobian = True`, defined as 
    `output_{ijkz} = d_Lambda_{ijz}/d_theta_{kz}`

    """
    theta1, theta2, theta3 = theta
    s1 = np.sin(theta1)
    s2 = np.sin(theta2)
    s3 = np.sin(theta3)
    c1 = np.cos(theta1)
    c2 = np.cos(theta2)
    c3 = np.cos(theta3)
    Lambda1 = np.zeros((theta.shape[0], *theta.shape))
    Lambda1[0, 0, ...] = 1.0
    Lambda1[1, 1, ...] = Lambda1[2, 2, ...] = c1
    Lambda1[1, 2, ...] = -s1
    Lambda1[2, 1, ...] = s1
    Lambda2 = np.zeros_like(Lambda1)
    Lambda2[1, 1, ...] = 1.0
    Lambda2[0, 0, ...] = Lambda2[2, 2, ...] = c2
    Lambda2[0, 2, ...] = s2
    Lambda2[2, 0, ...] = -s2
    Lambda3 = np.zeros_like(Lambda1)
    Lambda3[2, 2, ...] = 1.0
    Lambda3[0, 0, ...] = Lambda3[1, 1, ...] = c3
    Lambda3[0, 1, ...] = -s3
    Lambda3[1, 0, ...] = s3
    if np.isscalar(theta1):
        Lambda = Lambda3 @ Lambda2 @ Lambda1
    else:
        Lambda = np.einsum('ijz,jkz,klz->ilz', Lambda3, Lambda2, Lambda1)
    if jacobian is False:
        return(Lambda)
    else:
        dLambda1_dtheta1 = np.zeros_like(Lambda1)
        dLambda1_dtheta1[1, 1, ...] = dLambda1_dtheta1[2, 2, ...] = -s1
        dLambda1_dtheta1[1, 2, ...] = -c1
        dLambda1_dtheta1[2, 1, ...] = c1
        dLambda2_dtheta2 = np.zeros_like(Lambda1)
        dLambda2_dtheta2[0, 0, ...] = dLambda2_dtheta2[2, 2, ...] = -s2
        dLambda2_dtheta2[0, 2, ...] = c2
        dLambda2_dtheta2[2, 0, ...] = -c2
        dLambda3_dtheta3 = np.zeros_like(Lambda1)
        dLambda3_dtheta3[0, 0, ...] = dLambda3_dtheta3[1, 1, ...] = -s3
        dLambda3_dtheta3[0, 1, ...] = -c3
        dLambda3_dtheta3[1, 0, ...] = c3
        dLambda_dtheta = np.zeros((theta.shape[0], theta.shape[0], *theta.shape))
        if np.isscalar(theta1):
            dLambda_dtheta[:, :, 0] = Lambda3 @ Lambda2 @ dLambda1_dtheta1
            dLambda_dtheta[:, :, 1] = Lambda3 @ dLambda2_dtheta2 @ Lambda1
            dLambda_dtheta[:, :, 2] = dLambda3_dtheta3 @ Lambda2 @ Lambda1
        else:
            dLambda_dtheta[:, :, 0, :] = np.einsum('ijz,jkz,klz->ilz', Lambda3, Lambda2, dLambda1_dtheta1)
            dLambda_dtheta[:, :, 1, :] = np.einsum('ijz,jkz,klz->ilz', Lambda3, dLambda2_dtheta2, Lambda1)
            dLambda_dtheta[:, :, 2, :] = np.einsum('ijz,jkz,klz->ilz', dLambda3_dtheta3, Lambda2, Lambda1)
        return(dLambda_dtheta)


def calc_Ainv(
        theta: np.ndarray, 
        jacobian = False
        ) -> np.ndarray:
    """
    Calculate the matrix linking the curvature strains (kappa) to the 
    derivatives of the rotational angles (theta), i.e. dtheta_ds_{i} = 
    Ainv_{ij} kappa_{j}.
    
    For the definition of angles theta, see `calc_local_coord_system()` 
    documentation.
    
    Parameters
    ----------
    theta : np.ndarray (size 3*n, or 3)
        (Series of) three rotations for each of n seperate locations
    jacobian : bool, optional
        If True, instead of returning the matrix, return the derivative of the 
        matrix system with respect to each of the three rotations. The default 
        is False.

    Returns
    -------
    numpy array. Size 3*3*n when `jacobian = False`. Size 3*3*3*n when 
    `jacobian = True`, defined as 
    `output_{ijkz} = d_Ainv_{ijz}/d_theta_{kz}`

    """
    theta1, theta2, theta3 = theta
    s1 = np.sin(theta1)
    s2 = np.sin(theta2)
    c1 = np.cos(theta1)
    c2 = np.cos(theta2)
    Ainv = np.zeros((theta.shape[0], *theta.shape))
    Ainv[0, 0, ...] = 1.0
    Ainv[0, 1, ...] = s1 * s2 / c2
    Ainv[0, 2, ...] = c1 * s2 / c2
    Ainv[1, 1, ...] = c1
    Ainv[1, 2, ...] = -s1
    Ainv[2, 1, ...] = s1 / c2
    Ainv[2, 2, ...] = c1 / c2
    if jacobian is False:
        return(Ainv)
    else:
        dAinv_dtheta = np.zeros((theta.shape[0], theta.shape[0], *theta.shape))
        dAinv_dtheta[0, 1, 0, ...] = c1 * s2 / c2
        dAinv_dtheta[0, 2, 0, ...] = -s1 * s2 / c2
        dAinv_dtheta[1, 1, 0, ...] = -s1
        dAinv_dtheta[1, 2, 0, ...] = -c1
        dAinv_dtheta[2, 1, 0, ...] = c1 / c2
        dAinv_dtheta[2, 2, 0, ...] = -s1 / c2
        dAinv_dtheta[0, 1, 1, ...] = s1 / c2**2
        dAinv_dtheta[0, 2, 1, ...] = c1 / c2**2
        dAinv_dtheta[2, 1, 1, ...] = s1 * s2 / c2**2
        dAinv_dtheta[2, 2, 1, ...] = c1 * s2 / c2**2
        return(dAinv_dtheta)


#########################
### FORCE EQUILIBRIUM ###
#########################

def calc_internalforces(
        w: np.ndarray, 
        p: np.ndarray, 
        jacobian: bool = False
        ) -> np.ndarray:
    """
    Calculate forces and moment on root cross-section, based on current 
    position and forces/moments applied at the tensile test jaws.
    
    Calculates normal force (F1), torsion (M1) and bending moments (M2 and M3):
    F = [F1, M1, M2, M3]^T. 
    
    Parameters
    ----------
    w : np.ndarray (size 6*n)
        Current degrees of freedom in the system of equations. Consist of 
        position x, y, z and rotations theta1, theta2, theta3:
        w = [x, y, z, theta1, theta2, theta3]^T
    p : np.ndarray size(6)
        Forces/moments at the jaws. Consist of forces in global x, y and 
        z-direction and moments around x, y and z-axes:
        p = [fx, fy, fz, mx, my, mz]
    jacobian : bool, optional
        If False, returns internal forces 'F'. If True, returns the derivatives
        of 'F' with respect to 'w' and with respect to 'p'. The default is 
        False.

    Returns
    -------
    np.ndarray 
        array (size 4*n) with axial force (F1), torsional moment (M1) and 
        bending moments (M2 and M3), for each location n. 
        If `jacobian = True` return derivatives dF/dw (size 4*6*n) and dF/dp
        (size 4*6*n) at each location n
        
    """
    x = w[0:3, ...]
    theta = w[3:6, ...]
    f = p[0:3]
    m = p[3:6]
    Lambda = calc_local_coord_system(theta)
    x_cross_f = np.cross(x, f, axisa = 0, axisb = 0, axisc = 0)
    if jacobian is False:
        F1 = np.einsum('i...,i->...', Lambda[:, 0, ...], f)
        M = np.einsum('ji...,j->i...', Lambda, m) - np.einsum('ji...,j...->i...', Lambda, x_cross_f)
        F = np.concatenate((F1[np.newaxis, ...], M), axis = 0)
        return(F)
    else:
        dLambda_dtheta = calc_local_coord_system(theta, jacobian = True)
        dF1_dx = np.zeros_like(x)
        dF1_dtheta = np.einsum('ij...,i->j...', dLambda_dtheta[:, 0, :, ...], f)
        dM_dx = np.cross(Lambda, f, axisa = 0, axisc = 1)
        dM_dtheta =  np.einsum('jik...,j->ik...', dLambda_dtheta, m) - np.einsum('jik...,j...->ik...', dLambda_dtheta, x_cross_f)
        dF_dx = np.concatenate((dF1_dx[np.newaxis, ...], dM_dx), axis = 0)
        dF_dtheta = np.concatenate((dF1_dtheta[np.newaxis, ...], dM_dtheta), axis = 0)
        dF_dw = np.concatenate((dF_dx, dF_dtheta), axis = 1)
        dF1_df = Lambda[:, 0, ...]
        dF1_dm = np.zeros_like(x)
        dM_df = -np.cross(Lambda, x, axisa = 0, axisb = 0, axisc = 1)
        dM_dm = np.swapaxes(Lambda, 0, 1)
        dF_df = np.concatenate((dF1_df[np.newaxis, ...], dM_df), axis = 0)
        dF_dm = np.concatenate((dF1_dm[np.newaxis, ...], dM_dm), axis = 0)
        dF_dp = np.concatenate((dF_df, dF_dm), axis = 1)
        return(dF_dw, dF_dp)


####################
### CONSTITUTIVE ###
####################


class Material:
    
    def __init__(
            self,
            elastic_modulus: float,
            **kwargs
            ):
        """
        Initialise instance of Material class

        Parameters
        ----------
        elastic_modulus : float
            tissue elastic modulus.
        **kwargs
            other material parameters, such as 'plastic_modulus' or 
            'yield_strain'.

        Returns
        -------
        None.

        """
        self.elastic_modulus = elastic_modulus
        for k, v in kwargs.items():
            setattr(self, k, v)
        if not hasattr(self, 'plastic_modulus'):
            self.plastic_modulus = self.elastic_modulus
        if not hasattr(self, 'yield_strain'):
            if not hasattr(self, 'yield_strength'):
                self.yield_strain = np.inf
            else:
                self.yield_strain = self.yield_strength / self.elastic_modulus
        if not hasattr(self, 'shear_modulus'):
            nu = 0.3
            self.shear_modulus = self.elastic_modulus / (2.0 * (1.0 + nu))

    
    def calc_fibre_strain(
            self,
            strain : np.array,
            diameter: float | np.ndarray,
            side: float = 1.0
            ) -> float | np.ndarray:
        """
        Calculate fibre strain from known beam strains

        Parameters
        ----------
        strain : np.array (size 4*n)
            Euler-Bernoulli beam strains: axial strain, torsional curvature, 
            bending curvature in local y' direction, bending curvature in 
            local z' direction
        diameter : float | np.array
            diameter at every position in n
        side : float, optional
            indicates the side of the root where strain is calculated. 
            side = 0.0 for the medial axis, side = 1.0 for the concave side 
            (highest tensile strain, or side = -1.0 for the convex side 
            (lowest tensile strain). The default is 1.0.

        Returns
        -------
        float | np.ndarray
            tensile fibre strain

        """
        eps1, kap1, kap2, kap3 = strain
        return(eps1 + side * 0.5 * diameter * np.sqrt(kap2**2 + kap3**2))


    def calc_fibre_stress(
            self,
            fibre_strain: float | np.ndarray
            ) -> float | np.ndarray:
        """
        Calculate fibre stress as function of fibre strain

        Parameters
        ----------
        fibre_strain : float | np.ndarray
            fibre strain

        Returns
        -------
        float | np.ndarray (same size as `fibre_strain`)
            fibre tensile stress 

        """
        return(
            self.elastic_modulus * fibre_strain
            - (self.elastic_modulus - self.plastic_modulus)
            * (fibre_strain - self.yield_strain)
            * (fibre_strain >= self.yield_strain)
            )


    def calc_bernoulli_stiffness(
            self,
            eps: np.ndarray, 
            D: np.ndarray, 
            jacobian: bool = False
            ) -> np.ndarray:
        """
        Calculate root forces (F) acting on cross-section as function of 
        strains (eps):
            F = f(eps)
        eps consist of four elements: axial strain eps1, torsional curvature 
        kappa1 and bending strains kappa2 and kappa3. F likewise consists of 
        four elements: axial force F1, torsion M1 and bending moments M2 and 
        M3.
    
        This function assumes Euler-Bernoulli beam conditions (neglible shear 
        strains) so shear forces do not need to be calculated. 
        
        Torsion is assumed linear elastic. The other terms are calculated 
        assuming elasto-plastic (modelled as bi-linear elastic) behaviour of 
        each 'fibre' on the cross-section.
    
        Parameters
        ----------
        eps : np.ndarray (size 4*n)
            Array with strains: axial strain eps1, torsion strain kap1, and 
            bending strains kappa2 and kappa3, at each position n
        D : np.ndarray (size n)
            Diameter values at each position n.
        jacobian : bool, optional
            If False, return the forces. If True, return the first-order derivative
            of forces with respect to 'eps'
    
        Returns
        -------
        np.ndarray (size 4*n)
            Array with forces/moments for each position n
    
        """
        eps1, kap1, kap2, kap3 = eps
        Ee = self.elastic_modulus
        Ep = self.plastic_modulus
        G = self.shear_modulus
        epsy = self.yield_strain
        # geometry
        R = D / 2.0
        A = np.pi * R**2
        I = np.pi / 4.0 * D**4
        J = np.pi / 2.0 * D**4
        # principal curvature
        kap = np.sqrt(kap2**2 + kap3**2)
        # behaviour type
        mask_e = (eps1 + 0.5 * kap * D) <= epsy
        mask_p = (eps1 - 0.5 * kap * D) >= epsy
        mask_ep = np.bitwise_and(~mask_e, ~mask_p)
        # initiate empty matrix
        F = np.zeros_like(eps, dtype = np.float64)
        # elastic torsion
        F[1, ...] = G * J * kap1
        # fully elastic
        if mask_e.any():
            F[0, mask_e] = Ee * (A * eps)[mask_e]
            F[2, mask_e] = Ee * (I * kap2)[mask_e]
            F[3, mask_e] = Ee * (I * kap3)[mask_e]
        # fully plastic
        if mask_p.any():
            F[0, mask_p] = A[mask_p] * Ee * epsy + A[mask_p] * Ep * (eps[mask_p] - epsy)
            F[2, mask_p] = Ep * (I * kap2)[mask_p]
            F[3, mask_p] = Ep * (I * kap3)[mask_p]
        # elasto-plastic
        if mask_ep.any():
            ep = eps[mask_ep]
            kp = kap[mask_ep]
            Ap = A[mask_ep]
            Ip = I[mask_ep]
            Rp = R[mask_ep]
            ry = (epsy - ep) / kp
            sqrt = np.sqrt(Rp**2 - ry**2)
            acos = np.arccos(ry / Rp)
            F[0, mask_ep] = (
                Ee * Ap  * ep 
                - (Ee -  Ep) * kp * (
                    1.0 / 3.0 * sqrt * (2.0 * Rp**2 + ry**2)
                    - ry * Rp**2 * acos
                ))
            Mp = (
                Ee * Ip * kp
                - (Ee - Ep) * kp * (
                    ry / 12.0 * sqrt * (2.0 * ry**2 - 5.0 * Rp**2)
                    + Rp**4 / 4.0 * acos
                ))
            n2 = kap2[mask_ep] / kp
            n3 = kap3[mask_ep] / kp
            F[2, mask_ep] = Mp * n2
            F[3, mask_ep] = Mp * n3
        if jacobian is False:
            return(F)
        else:
            dF_deps = np.zeros((eps.shape[0], *eps.shape)) 
            # elastic torsion
            dF_deps[1, 1, ...] = G * J
            # fully elastic
            if mask_e.any():
                dF_deps[0, 0, mask_e] = Ee * A[mask_e]
                dF_deps[2, 2, mask_e] = Ee * I[mask_e]
                dF_deps[3, 3, mask_e] = Ee * I[mask_e]
            # fully plastic
            if mask_p.any():
                dF_deps[0, 0, mask_p] = Ep * A[mask_p]
                dF_deps[2, 2, mask_p] = Ep * I[mask_p]
                dF_deps[3, 3, mask_p] = Ep * I[mask_p]
            # partly elastic, partly plastic
            if mask_ep.any():
                dry_dep = -1.0 / kp
                dry_dkp = -(epsy - ep) / kp**2
                dNp_dry = -(Ee - Ep) * kp * (
                    -1.0 / 3.0 * ry / sqrt * (2.0 * Rp**2 + ry**2)
                    + 1.0 / 3.0 * sqrt * (2.0 * ry)
                    - Rp**2 * acos
                    + ry * Rp**2 / sqrt
                    )
                dNp_dep = Ee * Ap
                dNp_dkp = -(Ee -  Ep) * (
                    1.0 / 3.0 * sqrt * (2.0 * Rp**2 + ry**2)
                    - ry * Rp**2 * acos
                    )
                dMp_dry = -(Ee - Ep) * kp * (
                    1.0 / 12.0 * sqrt * (2.0 * ry**2 - 5.0 * Rp**2)
                    - ry**2 / 12.0 / sqrt * (2.0 * ry**2 - 5.0 * Rp**2)
                    + ry / 12.0 * sqrt * (4.0 * ry)
                    - Rp**4 / 4.0 / sqrt
                    )
                dMp_dkp = Ee * Ip - (Ee - Ep) * (
                    ry / 12.0 * sqrt * (2.0 * ry**2 - 5.0 * Rp**2)
                    + Rp**4 / 4.0 * acos
                    )
                dn2_dkap2 = kap3[mask_ep]**2 / kp**3
                dn2_dkap3 = -kap2[mask_ep] * kap3[mask_ep] / kp**3
                dn3_dkap2 = -kap2[mask_ep] * kap3[mask_ep] / kp**3
                dn3_dkap3 = kap2[mask_ep]**2 / kp**3  
                dkp_dkap2 = kap2[mask_ep] / kap
                dkp_dkap3 = kap3[mask_ep] / kap
                dF_deps[0, 0, mask_ep] = (dNp_dep + dNp_dry * dry_dep)
                dF_deps[0, 2, mask_ep] = (dNp_dkp + dNp_dry * dry_dkp) * dkp_dkap2
                dF_deps[0, 3, mask_ep] = (dNp_dkp + dNp_dry * dry_dkp) * dkp_dkap3
                dF_deps[2, 0, mask_ep] = (dMp_dry * dry_dep) * n2
                dF_deps[2, 2, mask_ep] = (dMp_dkp + dMp_dry * dry_dkp) * dkp_dkap2 * n2 + Mp * dn2_dkap2
                dF_deps[2, 3, mask_ep] = (dMp_dkp + dMp_dry * dry_dkp) * dkp_dkap3 * n2 + Mp * dn2_dkap3
                dF_deps[3, 0, mask_ep] = (dMp_dry * dry_dep) * n3
                dF_deps[3, 2, mask_ep] = (dMp_dkp + dMp_dry * dry_dkp) * dkp_dkap2 * n3 + Mp * dn3_dkap2
                dF_deps[3, 3, mask_ep] = (dMp_dkp + dMp_dry * dry_dkp) * dkp_dkap3 * n3 + Mp * dn3_dkap3
            return(dF_deps)
        

    def calc_bernoulli_compliance(
            self,
            F: np.ndarray, 
            D: np.ndarray, 
            jacobian: bool = False
            ) -> np.ndarray:
        """
        Calculate root strains (eps) acting on cross-section as function of 
        internal forces F:
            eps = f(F)
        eps consist of four elements: axial strain eps1, torsional curvature 
        kappa1, and bending strains kappa2 and kappa3. F likewise consists of 
        four elements: axial force F1, torsion M1 and bending moments M2 and 
        M3.
    
        See `calc_bernoulli_stiffness()` documentation for more details.
    
        Parameters
        ----------
        F : np.ndarray (size 4*n)
            Array with forces/moments: axial force F1, torsion M1, and 
            bending moments M2 and M3, at each position n
        D : np.ndarray (size n)
            Diameter values at each position n.
        jacobian : bool, optional
            If False, return the forces. If True, return the first-order derivative
            of forces with respect to 'eps'
    
        Returns
        -------
        np.ndarray (size 4*n)
            Array with strains/curvature strains for each position n
    
        """
        # unpack
        F1, M1, M2, M3 = F
        Ee = self.elastic_modulus
        Ep = self.plastic_modulus
        G = self.shear_modulus
        epsy = self.yield_strain
        # geometry
        R = 0.5 * D
        A = np.pi / 4.0 * D**2
        I = np.pi / 64.0 * D**4
        J = 2.0 * I
        # principal moment
        M = np.sqrt(M2**2 + M3**2)
        # normalised axial force and principal moment
        Nh = F1 / (Ee * A)
        Mh = M * R / (Ee * I)
        # behaviour type
        mask_e = (Nh - epsy) <= (-Mh)
        mask_p = (Nh - epsy) >= Mh
        mask_ep = np.bitwise_and(~mask_e, ~mask_p)
        # initiate empty matrix
        eps = np.zeros_like(F, dtype = np.float64)
        # elastic torsion
        eps[1, ...] = M1 / (G * J)
        # fully elastic
        if mask_e.any():
            eps[0, mask_e] = (F1 / A)[mask_e] / Ee
            eps[2, mask_e] = (M2 / I)[mask_e] / Ee
            eps[3, mask_e] = (M3 / I)[mask_e] / Ee
        # fully plastic
        if mask_p.any():
            eps[0, mask_p] = (F1 / A)[mask_p] / Ep - (Ee / Ep - 1.0) * epsy
            eps[2, mask_p] = (M2 / I)[mask_p] / Ep
            eps[3, mask_p] = (M3 / I)[mask_p] / Ep
        # partly elastic, partly plastic
        if mask_ep.any():
            Np = F1[mask_ep]
            Mp = M[mask_ep]
            Ap = A[mask_ep]
            Ip = I[mask_ep]
            Rp = R[mask_ep]
            ry_guess = -Rp * (Np / (Ee * Ap) - epsy) / (Mp * Rp / (Ee * Ip))
            ry = np.array([root_scalar(
                _bernoulli_compliance_root,
                args = (f, m, Ee, Ep, epsy, r, a, i, 0),
                bracket = [-r, r]
                ).root
                for (r, f, m, r, a, i) in zip(ry_guess, Np, Mp, Rp, Ap, Ip)])
            kappa = -((3.0 * (Np - Ee * Ap * epsy) * Rp**2 + 12.0 * Mp * ry)
                / (2.0 * (Ee - Ep) * (Rp**2 - ry**2)**2.5))
            n2 = M2[mask_ep] / Mp
            n3 = M3[mask_ep] / Mp    
            eps[0, mask_ep] = epsy - ry * kappa
            eps[2, mask_ep] = kappa * n2
            eps[3, mask_ep] = kappa * n3
        if jacobian is False:
            return(eps)
        else:
            deps_dF = np.zeros((F.shape[0], *F.shape))
            # elastic torsion
            deps_dF[1, 1, ...] = 1.0 / (G * J)
            # fully elastic
            if mask_e.any():
                deps_dF[0, 0, mask_e] = 1.0 / (Ee * A[mask_e])
                deps_dF[2, 2, mask_e] = 1.0 / (Ee * I[mask_e])
                deps_dF[3, 3, mask_e] = 1.0 / (Ee * I[mask_e])
            # fully plastic
            if mask_p.any():
                deps_dF[0, 0, mask_p] = 1.0 / (Ep * A[mask_p])
                deps_dF[2, 2, mask_p] = 1.0 / (Ep * I[mask_p])
                deps_dF[3, 3, mask_p] = 1.0 / (Ep * I[mask_p])
            # partly elastic, partly plastic
            # calculate from anaytical solution
            if mask_ep.any():
                _, droot_dry, droot_dNp, droot_dMp = _bernoulli_compliance_root(ry, Np, Mp, Ee, Ep, epsy, Rp, Ap, Ip, output = 2)
                dry_dNp = -droot_dNp / droot_dry
                dry_dMp = -droot_dMp / droot_dry
                dkappa_dry = (
                    -(12.0 * Mp) / (2.0 * (Ee - Ep) * (Rp**2 - ry**2)**2.5)
                    - 2.5 * (3.0 * (Np - Ee * Ap * epsy) * Rp**2 + 12.0 * Mp * ry)
                    / (2.0 * (Ee - Ep) * (Rp**2 - ry**2)**3.5)
                    * (2.0 * ry)                
                    )
                dkappa_dNp = (
                    -(3.0 * Rp**2) / (2.0 * (Ee - Ep) * (Rp**2 - ry**2)**2.5)
                    + dkappa_dry * dry_dNp
                    )
                dkappa_dMp = (
                    -(12.0 * ry) / (2.0 * (Ee - Ep) * (Rp**2 - ry**2)**2.5)
                    + dkappa_dry * dry_dMp
                    )
                deps_dNp = -(dry_dNp * kappa + ry * dkappa_dNp)
                deps_dMp = -(dry_dMp * kappa + ry * dkappa_dMp)
                deps_dF[0, 0, mask_ep] = deps_dNp
                deps_dF[0, 2, mask_ep] = deps_dMp * n2
                deps_dF[0, 3, mask_ep] = deps_dMp * n3
                dn2_dM2 = M3[mask_ep]**2 / Mp**3
                dn2_dM3 = -M2[mask_ep] * M3[mask_ep] / Mp**3
                dn3_dM2 = -M2[mask_ep] * M3[mask_ep] / Mp**3
                dn3_dM3 = M2[mask_ep]**2 / Mp**3
                deps_dF[2, 0, mask_ep] = dkappa_dNp * n2
                deps_dF[2, 2, mask_ep] = dkappa_dMp * n2**2 + kappa * dn2_dM2
                deps_dF[2, 3, mask_ep] = dkappa_dMp * n2 * n3 + kappa * dn2_dM3
                deps_dF[3, 0, mask_ep] = dkappa_dNp * n3
                deps_dF[3, 2, mask_ep] = dkappa_dMp * n3 * n2 + kappa * dn3_dM2
                deps_dF[3, 3, mask_ep] = dkappa_dMp * n3**2 + kappa * dn3_dM3
            return(deps_dF)


def _bernoulli_compliance_root(
        ry: float, 
        F: float,
        M: float, 
        Ee: float, 
        Ep: float, 
        epsy: float, 
        R: float, 
        A: float, 
        I: float, 
        output: int = 0, 
        ) -> float | tuple:
    """
    Root function to solve to find the r-position on the root cross-section 
    where fibres transition from elastic to plastic behaviour (ry). 

    Parameters
    ----------
    ry : float
        DESCRIPTION.
    F : float
        axial force (F1).
    M : float
        principal moment (M = sqrt(M2**2 + M3**2).
    Ee : float
        elastic tissue stiffness.
    Ep : float
        plastic tissue stiffness.
    epsy : float
        tissue yield strain.
    R : float
        root radius
    A : float
        root cross-sectional area (circular root)
    I : float
        root second moment of area (circular root)
    output : int, optional
        controls what is retured. 
        - output = 0. return root only
        - output = 1: return root and the derivative of the root with respect 
                      to ry. 
        - output = 2: return root and derivatives of the root with respect to 
                      ry, F and M
        The default is 0.

    Returns
    -------
    float | tuple
        root, and optional derivatives depending on settings for jacobian.

    """
    a = 2.0 * M * (Ee - Ep) * (R**2 - ry**2)**2.5
    b = 3.0 * (F - Ee * A * epsy) * R**2 + 12.0 * M * ry
    c = (Ee * I) - (Ee - Ep) * (ry / 12.0 * np.sqrt(R**2 - ry**2) * (2.0 * ry**2 - 5.0 * R**2) + R**4 / 4.0 * np.arccos(ry / R))
    root = a + b * c
    if output == 0:
        return(root)
    else:
        da_dry = -10.0 * M * (Ee - Ep) * ry * (R**2 - ry**2)**1.5
        db_dry = 12.0 * M
        dc_dry = -(Ee - Ep) * (
            (1.0 / 12.0) * np.sqrt(R**2 - ry**2) * (2.0 * ry**2 - 5.0 * R**2)
            + (ry / 12.0) * (-ry / np.sqrt(R**2 - ry**2)) * (2.0 * ry**2 - 5.0 * R**2)
            + (ry / 12.0) * np.sqrt(R**2 - ry**2) * (4.0 * ry)
            - R**4 / 4.0 / np.sqrt(R**2 - ry**2)
            )
        droot_dry = da_dry + db_dry * c + b * dc_dry
        if output == 1:
            return(root, droot_dry)
        else:
            da_dM = a / M
            db_dF = 3.0 * R**2
            db_dM = 12.0 * ry
            droot_dF = db_dF * c
            droot_dM = da_dM + db_dM * c
            return(root, droot_dry, droot_dF, droot_dM)


#####################
### COMPATIBILITY ###
#####################

def calc_compatibility(
        w: np.ndarray, 
        eps: np.ndarray, 
        k0: np.ndarray, 
        jacobian: bool = False
        ) -> np.ndarray:
    """
    Calculate compatiblity relationship, i.e. the link between positions/
    orientations and strains/curvatures.
    
    returns dw/ds = [dx/ds, dy/ds, dz/ds, dtheta1/ds, dtheta2/ds, dtheta3/ds]^T
    for each position n along the root.    
    
    Parameters
    ----------
    w : np.ndarray (size 6*n)
        Current degrees of freedom in the system of equations. Consist of 
        position x, y, z and rotations theta1, theta2, theta3:
        w = [x, y, z, theta1, theta2, theta3]^T
    eps : np.ndarray (size 4*n)
        Strains. consists of axial strain (eps1), torsional strain (kappa1) 
        and bending strains (kappa2 and kappa3), for each poisition n.
        eps = [eps1, kappa1, kappa2, kappa3]^T
    k0 : np.ndarray (size 3*n)
        Curvature vector for initial position, for each position n.
    jacobian : bool, optional
        If True returns derivatives of position 'w' with respect to arc length
        position 's', i.e. 'dw/ds'. If False, return the first-order 
        derivatives if dw/ds with respect to 'w' and 'eps' instead. 
        The default is False.

    Returns
    -------
    np.ndarray | tuple
        derivatives dw/ds (size 6*n) for each position n. If `jacobian = False`
        returns tuple with d(dw/ds)/dw (size 6*6*n) and d(dw/dw)/deps 
        (size 6*4*n) instead.

    """
    theta = w[3:6, ...]
    Lambda = calc_local_coord_system(theta)
    Ainv = calc_Ainv(theta)
    if jacobian is False:
        dx_ds = Lambda[:, 0, ...] * (1.0 + eps[0, ...])
        dtheta_ds = np.einsum('ij...,j...->i...', Ainv, eps[1:, ...] + k0)
        dw_ds = np.concatenate((dx_ds, dtheta_ds), axis = 0)
        return(dw_ds)
    else:
        dLambda_dtheta = calc_local_coord_system(theta, jacobian = True)
        dAinv_dtheta = calc_Ainv(theta, jacobian = True)
        ddx_ds_dtheta = dLambda_dtheta[:, 0, :, ...] * (1.0 + eps[0, ...])
        ddx_ds_deps1 = Lambda[:, 0, ...] 
        ddtheta_ds_dtheta = np.einsum('ijk...,j...->ik...', dAinv_dtheta, eps[1:, ...] + k0)
        ddtheta_ds_deps1 = Ainv 
        ddw_ds_dtheta = np.concatenate((ddx_ds_dtheta, ddtheta_ds_dtheta), axis = 0)
        ddw_ds_dw = np.concatenate((np.zeros_like(ddw_ds_dtheta), ddw_ds_dtheta), axis = 1)
        ddx_ds_deps = np.concatenate((ddx_ds_deps1[:, np.newaxis, ...], np.zeros_like(ddtheta_ds_deps1)), axis = 1)
        ddtheta_ds_deps = np.concatenate((np.zeros_like(ddtheta_ds_deps1[:, 0:1, ...]), ddtheta_ds_deps1), axis = 1)
        ddw_ds_deps = np.concatenate((ddx_ds_deps, ddtheta_ds_deps), axis = 0)
        return(ddw_ds_dw, ddw_ds_deps)


#######################################
### DIFFERENTIAL EQUATION FUNCTIONS ###
#######################################

def solve_bvp_fun(
        v: np.ndarray,
        w: np.ndarray,
        p: np.ndarray,
        shape: Shape3D,
        material: Material,
        jacobian: bool = False
        ) -> np.ndarray | tuple:
    """
    System of first-order differential equation to solve. Defines function f 
    that satisfies: dw(v)/dv = f(v, w).
    
    Parameters
    ----------
    v : np.ndarray (size n)
        spline coordinate at each position n, with is related to the arc length 
        coordinate s by: dv/ds = sqrt(dx0/ds**2 + dy0/ds**2 + dz0/ds**2)
    w : np.ndarray (size 6*n)
        degrees of freedom at each postiion n, consisting of positions and
        rotations: [x, y, z, theta1, theta2, theta3]^T
    p : np.ndarray
        array with (unknown) forces and moments at the jaws, in all three 
        directions: p = [Fx, Fy, Fz, Mx, My, Mz]^T. These values are solved for
        using known boundary conditions
    shape : Shape3D 
        instance of class Shape3D that describe the initial root position and 
        diameters
    material : Material
        instance of class Material with tissue material properties 
    jacobian : bool, optional
        If False, return dw/dv. If True, return the derivatives d/dw(dw/dv)
        and d/dp(dw/dv) instead.
        
    Returns
    -------
    If `jacobian = False' return a numpy array (size 6*n) containing dw/dv for 
    each position n. If `jacobian = True`, return a tuple containing 
    derivatives d/dw dw/dv (size 6*6*n) and d/dp dw/dv (size 6*6*n) instead.

    """
    D = shape.spline_diameter(v)
    ds_dv = np.linalg.norm(shape.spline_x(v, nu = 1), axis = 0)
    k0 = shape.calc_curvature(v)
    F = calc_internalforces(w, p)
    eps = material.calc_bernoulli_compliance(F, D)
    dw_ds = calc_compatibility(w, eps, k0)
    if jacobian is False:
        return(dw_ds * ds_dv)
    else:
        dF_dw, dF_dp = calc_internalforces(w, p, jacobian = True)
        deps_dF = material.calc_bernoulli_compliance(F, D, jacobian = True)
        ddw_ds_dw, ddw_ds_deps = calc_compatibility(w, eps, k0, jacobian = True)
        ddw_ds_dw = ddw_ds_dw + np.einsum('ij...,jk...,kl...->il...', ddw_ds_deps, deps_dF, dF_dw)
        ddw_dv_dw = ddw_ds_dw * ds_dv        
        ddw_ds_dp = np.einsum('ij...,jk...,kl...->il...', ddw_ds_deps, deps_dF, dF_dp)
        ddw_dv_dp = ddw_ds_dp * ds_dv
        return(ddw_dv_dw, ddw_dv_dp)
    

def solve_bvp_bc(
        wa: np.ndarray, 
        wb: np.ndarray, 
        p: np.ndarray, 
        shape: Shape3D,
        u: float = 0.0, 
        jacobian: bool = False
        ) -> np.array | tuple:
    """
    Boundary conditions for the system of first-order differential equations
    described by the function `solve_bvp_fun()`. 

    Parameters
    ----------
    wa : np.ndarray (size 6)
        degrees of freedom at position v=0, consisting of positions and
        rotations: [x, y, z, theta1, theta2, theta3]^T
    wb : np.ndarray
        degrees of freedom at position v=end, consisting of positions and
        rotations: [x, y, z, theta1, theta2, theta3]^T
    p : np.ndarray
        array with (unknown) forces and moments at the jaws, in all three 
        directions: p = [Fx, Fy, Fz, Mx, My, Mz]^T. These values are solved for
        using known boundary conditions
    shape : Shape3D 
        object of type Shape3D that describe the initial root position and 
        diameters
    u : float, optional
        Prescribed displacement at the tensile test jaw, in x-direction. 
        The default is 0.0 (i.e. no displacement)
    jacobian : bool, optional
        if True, returns derivatives of boundary conditions with respect to 
        wa, wb and p instead. The default is False

    Returns
    -------
    If `jacobian = False' return a numpy array (size 12) with expressions for 
    all boundary conditions, which all must be zero in order for the system to
    be solved. If `jacobian = True`, return a tuple containing 
    derivatives dbc/dwa (size 12*6), dbc/dwb (size 12*6) and dbc/dp 
    (size 12*6) instead.

    """
    if jacobian is False:
        vab = shape.spline_coords[[0, -1]]
        x0 = shape.spline_x(vab)
        theta0 = shape.calc_rotation_angles(vab)
        bc = np.zeros(12)
        bc[0:3] = wa[0:3] - x0[:, 0]  # no displacement at s=0
        bc[3:6] = wa[3:6] - theta0[:, 0]  # no rotation at s=0
        bc[6] = wb[0] - x0[0, 1] - u  # known displacement as s=Lr
        bc[7:9] = wb[1:3] - x0[1:, 1]  # no rotation at s=Lr
        bc[9:12] = wb[3:6] - theta0[:, 1]
        return(bc)
    else:
        dbc_dwa = np.zeros((12, 6))
        dbc_dwb = np.zeros((12, 6))
        dbc_dp = np.zeros((12, 6))
        dbc_dwa[0, 0] = 1.0  # no displacement at s=0
        dbc_dwa[1, 1] = 1.0
        dbc_dwa[2, 2] = 1.0
        dbc_dwa[3, 3] = 1.0  # no rotation at s=0
        dbc_dwa[4, 4] = 1.0
        dbc_dwa[5, 5] = 1.0
        dbc_dwb[6, 0] = 1.0  # known displacement as s=Lr
        dbc_dwb[7, 1] = 1.0
        dbc_dwb[8, 2] = 1.0
        dbc_dwb[9, 3] = 1.0  # no rotation at s=Lr
        dbc_dwb[10, 4] = 1.0
        dbc_dwb[11, 5] = 1.0
        return(dbc_dwa, dbc_dwb, dbc_dp)

    
#####################
### INITIAL GUESS ###
#####################


class UniaxialTensionBeam:
    
    def __init__(
            self,
            shape: Shape3D,
            material: Material
            ):
        self.shape = shape
        self.material = material
    
    
    def calc_initialguess(
            self,
            v: np.ndarray,
            ) -> tuple:
        """
        Initial guess for degrees of freedom w = [x, y, z, theta1, theta2, theta3]
        and jaw forces/moments F = [Fx, Fy, Fz, Mx, My, Mz] at zero-displacement, 
        i.e. at u = 0
    
        Parameters
        ----------
        v : np.ndarray (size n)
            Spline coordinates at which to make a guess
    
        Returns
        -------
        tuple
            tuple containing an array degrees with freedom w (size 6*n) at 
            positions v, and an array with initial guesses for jaw forces/moments.
    
        """
        x0 = self.shape.spline_x(v)
        theta0 = self.shape.calc_rotation_angles(v)
        w = np.concatenate((x0, theta0), axis = 0)
        p = np.zeros(6)
        return(w, p)
    
    
    def calc_nextguess_integration(
            self,
            v: np.ndarray,
            sol,
            displacement_increment: float
            ) -> tuple:
        """
        Make a decent initial guess for the next displacement step in the 
        differential equation solver, based on current solution. Guesses
        are needed for:
        * the degrees of freedom: w = [x, y, z, theta1, theta2, theta3]^T at 
          each spline position 'v'
        * the forces/moments at the jaw: p = [Fx, Fy, Fz, Mx, My, Mz]^T
          at the first non-zero cross-head displacement 'u'.
        
        Estimations are made using an Euler forward prediction. The gradients 
        are derived from the derivatives of the `solve_bvp_fun()` which returns
        d/dw(dw/dv) and d/dp(dw/dv).
        1. Find the derivative of dw/dp with respect to v is estimated using 
           numerical integration
             d/dv(dw/dp) = d/dp(dw/dv) + int d/dp(dw/dv) * dv
        2. Find the derivative dw/dp through another numerical integration, 
           this time of the result of 1.:
             dw/dp = int d/dv(dw/dp) * dv
        3. At the root end, w(0) = u and all other degrees of freedom remain 
           unchanged. Therefore at the root end:
             dp/dw = (dw/dp)^{-1}
             dp/du = first column of dp/dw
        4. The forces/moments at the next displacement can now be estimated
           using an Euler-forward prediction:
             p_next = p_current + dp/du * (u_next - u_current)
        5. With the esimated results, the next position can also be calculated 
           using and Euler-forward prediction:
             w_next = w_current + dw/dp * dp/du * (u_next - u_current)
        
        Parameters
        ----------
        v : np.ndarray
            Spline positions v to estimate initial guess at.
        sol : dict
            current solution dictionary, consisting of fields 'w' for the 
            PPoly object describing w as function of v, and field 'p' for 
            scalars
        displacement_increment : float
            Displacement increment (from current to next displacement step)
            
        Returns
        -------
        tuple
            tuple with array of initial guesses for degrees of freedom 'w' at 
            positions 'v' (size 6*n) and array with initial guesses for 
            forces/moments at the jaw 'p' (size 6)

        """
        w_current = sol['w'](v)
        p_current = sol['p']
        ddwdv_dw, ddwdv_dp = solve_bvp_fun(v, w_current, p_current, self.shape, self.material, jacobian = True)
        dwdp = cumulative_trapezoid(ddwdv_dp, x = v, axis = -1, initial = 0)
        ddwdp_dv = ddwdv_dp + np.einsum('ijz,jkz->ikz', ddwdv_dw, dwdp)
        dwdp = cumulative_trapezoid(ddwdp_dv, x = v, axis = -1, initial = 0)
        dp_du = np.linalg.inv(dwdp[:, :, -1])[:, 0]
        dw_du = np.einsum('ijz,j->iz', dwdp, dp_du)
        return(
            w_current + dw_du * displacement_increment, 
            p_current + dp_du * displacement_increment
            )
    
    
    def calc_nextguess_gradient(
            self,
            v: np.ndarray,
            sol_current: dict,
            sol_previous: dict,
            displacements: np.ndarray
            ) -> tuple:
        """
        Make a decent initial guess for the next displacement step in the 
        differential equation solver, based on linear forecasting baed on the 
        last two known solutions

        Parameters
        ----------
        v : np.ndarray
            Spline positions v to estimate initial guess at.
        sol_current : dict
            last known solution.
        sol_previous : dict
            second-to-last known solution
        displacements : np.ndarray (size 3)
            array with last two known displacement + the next displacement
            step to predict for

        Returns
        -------
        tuple
            tuple with array of initial guesses for degrees of freedom 'w' at 
            positions 'v' (size 6*n) and array with initial guesses for 
            forces/moments at the jaw 'p' (size 6)

        """
        scale_current = (displacements[2] - displacements[0]) / (displacements[1] - displacements[0])
        scale_previous = -(displacements[2] - displacements[1]) / (displacements[1] - displacements[0])
        return(
            scale_current * sol_current['w'](v) + scale_previous * sol_previous['w'](v),
            scale_current * sol_current['p'] + scale_previous * sol_previous['p']
            )
            
    
    def solve(
            self,
            max_displacement: float,
            n_steps: int = 101,
            n_nodes: int = 251,
            tol: float = 1.0e-3, 
            max_nodes: int = 1e5,
            display_progress: bool = False
            ) -> None:
        """
        Solve large-deformation Euler-Bernoulli beam equations for a series
        of displacement steps.
        
        Boundary conditions are: 
        - displacement and rotations fixed at first root end (s = 0)
        - displacement and rotations fixed at second root end (s = Lr), apart
          from the displacement in x-direction (which is specified by the user
          through the `max_displacement` and `n_steps` inputs)
        
        Solutions are made using the `solve_bvp()` solver in the 
        `scipy.integrate` library. The jacobian of both the solving function 
        and boundary conditions are explicitly defined.
        
        Initial guesses are made for each displacement step based on the 
        previous step. If a step cannot be solved, the solver will quit early.

        Parameters
        ----------
        max_displacement : float
            maximum cross-head displacement.
        n_steps : int, optional
            number of displcament steps to calculate results at. These are 
            equally spaced between 0 and `max_displacement`. The default is 
            100.
        n_nodes : int, optional
            number of nodes along the axis to write solutions at. These are
            equally spaced along the spline coordinate v. The default is 251.
        tol : float, optional
            `solve_bvp()` solver tolerance. The default is 1.0e-3.
        max_nodes : int, optional
            `solve_bvp()` solver maximum number of nodes. The default is 1e5.
        display_progress : bool, optional
            If True, show calculation progress in terminal. The default is 
            False.

        Returns
        -------
        None
            Assign fields to class instance:
            * 'displacements': numpy array with cross-head displacements
            * 'solutions': list with dictionaries for each displacement step,
              containing fields `w` with PPoly object to calculate degrees of
              freedom (x, y, z, theta1, theta2, theta3) at any arc length 
              position 'v', and field `p` with forces/moments applied to root
              end (Fx, Fy, Fz, Mx, My, Mz).

        """
        self.displacements = np.linspace(0.0, max_displacement, n_steps)
        v = np.linspace(self.shape.spline_coords[0], self.shape.spline_coords[-1], n_steps)
        self.spline_coords = v
        self.solutions = [None] * n_steps
                
        for i in range(n_steps):
            if display_progress is True:
                print('Step_id ' + str(i) + ' out of ' + str(n_steps - 1))
            if i == 0:
                w_guess, p_guess = self.calc_initialguess(self.spline_coords)
            elif i == 1:
                w_guess, p_guess = self.calc_nextguess_integration(v, self.solutions[i - 1], self.displacements[i] - self.displacements[i - 1])
            else:
                w_guess, p_guess = self.calc_nextguess_gradient(v, self.solutions[i - 1], self.solutions[i - 2], self.displacements[(i - 2) : (i + 1)])
            sol = solve_bvp(
                fun = lambda v, w, p: solve_bvp_fun(v, w, p, self.shape, self.material),
                bc = lambda wa, wb, p: solve_bvp_bc(wa, wb, p, self.shape, self.displacements[i]),
                x = v,
                y = w_guess,    
                p = p_guess,
                fun_jac = lambda v, w, p: solve_bvp_fun(v, w, p, self.shape, self.material, jacobian = True),
                bc_jac = lambda wa, wb, p: solve_bvp_bc(wa, wb, p, self.shape, self.displacements[i], jacobian = True),
                tol = tol,
                max_nodes = max_nodes
                )
            self.solutions[i] = {'w': sol.sol, 'p': sol.p}
            if sol.success is False:
                break

    
    def create_dataframe_test(self) -> pd.DataFrame:
        """
        Create a dataframe with predicted tensile test measurements for all 
        successful displacement iterations

        Returns
        -------
        pandas.DataFrame
            DataFrame with cross-head displacements (u) and applied forces 
            (Fx, Fy, Fz) and moments (Mx, My, Mz) to each root end, defined in
            global coordinates (x alignes with axis of pulling)

        """
        if not hasattr(self, 'solutions'):
            raise ValueError('Solutions not yet calculated. Run `solve()` function first')
        p = np.array([
            sol['p']
            for sol in self.solutions
            if sol is not None
            ])
        return(pd.DataFrame({
            'u': self.displacements[0:len(p)],
            'Fx': p[:, 0], 'Fy': p[:, 1], 'Fz': p[:, 2],
            'Mx': p[:, 3], 'My': p[:, 4], 'Mz': p[:, 5]
            }))

        
    def create_dataframe_axis(
            self,
            step: int | None = None,
            n_nodes: int = 101
            ) -> pd.DataFrame:
        """
        Create a dataframe with predicted positions, rotations, strains, 
        fibre strains and fibre stresses along the displaced root axis, for a 
        single displacement step

        Parameters
        ----------
        step : int
            displacement step number. Uses python indexing, so starts at zero.
            The default is None, in which case the last successful calculation 
            step will be returned
        n_nodes : int, optional
            number of points along the root axis to calculate results at. Will
            be equally spaced along the spline coordinate v. The default is 
            101.

        Returns
        -------
        pandas.DataFrame:
            pandas DataFrame with calculated parameters:
            * v: spline position
            * s: arc length position
            * x, y, z: global position coordinates
            * theta1, 2, 3: rotational angles
            * F1: axial force on cross-section
            * M1, M2, M3: moments on cross-section
            * eps1: axial strain
            * kappa1, 2, 3: torsional and bending strain
            * epsf_min, medial, max: fibre tensile strain (min, at medial axis, 
              and max)
            * tf_min, medial, max: fibre tensile stress (min, at medial axis, 
              and max)

        """
        if not hasattr(self, 'solutions'):
            raise ValueError('Solutions not yet calculated. Run `solve()` function first')
        n_solutions = np.sum([s is not None for s in self.solutions])
        if step is None:
            step = n_solutions - 1
        else:
            if (step <= -n_solutions) or (step >= n_solutions):
                raise ValueError('No solution for specified displacement step')
        sol = self.solutions[step]
        v = np.linspace(self.shape.spline_coords[0], self.shape.spline_coords[-1], n_nodes)
        s = np.append(0.0, np.cumsum([
            self.shape.calc_arclength(start, end)
            for start, end in zip(v[:-1], v[1:])
            ]))
        w = sol['w'](v)
        p = sol['p']
        F = calc_internalforces(w, p)
        D = self.shape.spline_diameter(v)
        eps = self.material.calc_bernoulli_compliance(F, D)
        epsf_max = self.material.calc_fibre_strain(eps, D, side = 1.0)
        epsf_med = self.material.calc_fibre_strain(eps, D, side = 0.0)
        epsf_min = self.material.calc_fibre_strain(eps, D, side = -1.0)
        sigf_max = self.material.calc_fibre_stress(epsf_max)
        sigf_med = self.material.calc_fibre_stress(epsf_med)
        sigf_min = self.material.calc_fibre_stress(epsf_min)
        return(pd.DataFrame({
            'v': v, 's': s,
            'x': w[0, :], 'y': w[1, :], 'z': w[2, :],
            'theta1': w[3, :], 'theta2': w[4, :], 'theta3': w[5, :],
            'F1': F[0, :], 'M1': F[1, :], 'M2': F[1, :], 'M3': F[3, :],
            'eps1': eps[0, :], 'kappa1': eps[1, :], 'kappa2': eps[2, :], 'kappa3': eps[3, :],
            'epsf_min': epsf_min, 'epsf_medial': epsf_med, 'epsf_max': epsf_max,
            'tf_min': sigf_min, 'tf_medial': sigf_med, 'tf_max': sigf_max            
            }))
        

############
### TEST ###
############

if False:
    material = Material(
        elastic_modulus = 150.0,
        plastic_modulus = 50.0,
        shear_modulus = 100.0,
        yield_strain = 0.04
        )
        
    shape = Shape3D(
        np.array([[0.0, 0.0, 0.0], [50.0, 10.0, 0.0], [100.0, 0.0, 10.0], [150.0, 0.0, 0.0]]),
        diameter = 5.0
        )
        
    beam = UniaxialTensionBeam(shape, material)
    beam.solve(10.0, 10, display_progress = True)
    test_results = beam.create_dataframe_test()
    axis_results = beam.create_dataframe_axis()
    
    
    #####################
    ### TEST JACOBIAN ###
    #####################

    eps = 1.0e-6
    np.random.seed(0)
    
    theta = np.random.rand(3)
    L = calc_local_coord_system(theta)
    dL = calc_local_coord_system(theta, True)
    dL_check = dL.copy()
    for i in range(3):
        theta2 = theta.copy()
        theta2[i] = theta2[i] + eps
        L2 = calc_local_coord_system(theta2)
        dL_check[..., i] = (L2 - L) / eps
    
    A = calc_Ainv(theta)
    dA = calc_Ainv(theta, True)
    dA_check = dA.copy()
    for i in range(3):
        theta2 = theta.copy()
        theta2[i] = theta2[i] + eps
        A2 = calc_Ainv(theta2)
        dA_check[..., i] = (A2 - A) / eps
    
    w = np.random.rand(6)
    p = np.random.rand(6)
    F = calc_internalforces(w, p)
    dF_dw, dF_dp = calc_internalforces(w, p, True)
    dF_dw_check = dF_dw.copy()
    dF_dp_check = dF_dp.copy()
    for i in range(6):
        w2 = w.copy()
        w2[i] = w2[i] + eps
        F2 = calc_internalforces(w2, p)
        dF_dw_check[..., i] = (F2 - F) / eps
        p2 = p.copy()
        p2[i] = p2[i] + eps
        F3 = calc_internalforces(w, p2)
        dF_dp_check[..., i] = (F3 - F) / eps

    F = np.random.rand(4, 1) * 1000
    D = np.array([5.0])
    e = material.calc_bernoulli_compliance(F, D)
    de = material.calc_bernoulli_compliance(F, D, True)
    de_check = de.copy()
    for i in range(3):
        F2 = F.copy()
        F2[i, ...] = F2[i, ...] + eps
        e2 =  material.calc_bernoulli_compliance(F2, D)
        de_check[..., i, :] = (e2 - e) / eps

    v = np.array([0.5])
    w = np.random.rand(6, 1)
    p = np.random.rand(6)
    f = solve_bvp_fun(v, w, p, shape, material)
    df_dw, df_dp = solve_bvp_fun(v, w, p, shape, material, True)
    df_dw_check = df_dw.copy()
    df_dp_check = df_dp.copy()
    for i in range(6):
        w2 = w.copy()
        w2[i] = w2[i] + eps
        f2 = solve_bvp_fun(v, w2, p, shape, material)
        df_dw_check[..., i, :] = (f2 - f) / eps
        p2 = p.copy()
        p2[i] = p2[i] + eps
        f3 = solve_bvp_fun(v, w, p2, shape, material)
        df_dp_check[..., i, :] = (f3 - f) / eps