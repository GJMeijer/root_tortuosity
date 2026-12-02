# root_tortuosity

Effect of root tortuosity on tensile test results. This repo contains data, analysis and Python code to replicate all results in the paper "". 


## Note on test numbering

In this repo, all tested root segments are numbered in order of testing. This is different from the numbering in the paper, which is based on increasing diameter order of successful tests.

References to `test_id` refer to the order of testing. References to `paper_id` refer to the numering in the paper.

The conversion between the two numbering systems can be found in the data file `\results\data\data_tests_summary.csv`.


## Note on coordinate systems

Each root was photographed from the front-left (`left`) and front-right (`right`), at orthagonal angles. Image positions are described by pixel position:

* `row`: image row (vertical position), counting top-to-bottom.
* `column`: image column (horizontal position), counting left-to-right.

Global root positions are expressed in a right-handed Cartesian coordinate system where the origin is located at the bottom (stationary) test clamp. The three axis are defined as:

* `x`: Points upwards, starting from zero at the bottom (stationary) test clamp.
* `y`: Horizontal coordinate, in the plane of the right image (positive pointing left in the image).
* `z`: Horizontal coordinate, in the plane of the left image (positive pointing right in the image).


## Folder and file structure

The main folder structure:

* `data/` contains all row data (images, tensile test data files)
* `analysis/` contains all code to transform this data into results:
* `results/` contains the results (data and plots) of all analyses.

### `data/` folder

* `photos_initial/`: photos of initial position of each tested root segment. Each tested segment has two orthagonal photos, one taken from the front-left (`left`) and one from the front-right (`right`).
* `photos_initial_masked/`: images with masked root pixels in each photo.
* `tensile_test_metadata.csv`: csv file with root test conditions for each root. Columns starting with `breakage_` indicate the visually estimated position of breakage in terms of pixel position in the images. Column headers are:

    * `test_id`: unique test identifier.
    `spanlength_mm`: test span length (initial distance between clamps), in mm.
    * `displacement_rate_mm_per_min`: test crosshead displacement rate, in mm per minute.
    * `successful`: if `1`, the test completed succesfully (e.g. no slippage in clamps etc). `0` indicates an unsuccesful tensile test.
    * `clamp_breakage`: if `1`, breakage was observed at the clamp. If `0`, failure was observed elsewhere.
    * `breakage_left_column`, `breakage_left_row`, `breakage_right_column` and `breakage_right_row`: Pixel coordinate of root breakage positions in left and right images.
    * `date_sampled` and `date_tested`: dates of root sampling and tensile testing, in dd/mm/yyyy format.
    * `sampled_length_mm`: full length of field-samples root, before trimming to test size.
    * `diameter_top_min_mm`, `diameter_top_max_mm`, `diameter_bottom_min_mm`, `diameter_bottom_max_mm`: manually measured diameters near both ends of the untrimmed root segment, in mm.
    * `notes_oliver`: additional notes by Oliver Manners at moment of testing.

* `biomechanical_parameter_guesses.csv`: Estimated values for root biomechanical parameters that resulted in good similarity between measured and predicted force-displacement curves. Column headers are:

    * `test_id`: unique test identifier.
    * `Ee_MPa`: elastic stiffness of root tissue, in MPa.
    * `Ep_MPa`: plastic stiffness of root tissue, in MPa.
    * `epsy`: yield strain of root tissue, in mm/mm.
    * `paper_id`: test identifier in paper.
    * `diameter_mm`: average root diameter, in mm.

### `analysis/` folder

Python scripts used to process and analyse data, and to create figures for the paper. All script assume that the root path is located at the root of this project.

* `01_create_axes.py`: Python script to extract medial axes from masked root images.
* `02_summarise_data.py`: Python script to summarize tensile test data and diameter measurements.
* `03_arclength_intersection.py`: Python script to compare the transition point between 'straightening' and 'elastic' behaviour observed in tensile tests to root arc length measurements (Figure 6).
* `04_plot_shapes_axes.py`: Python script to plot initial root shapes (Figure 3).
* `05_predict_model.py`: Python script to predict force-displacement behaviour for each tested segment, using the beam model and the assumed root biomechanical properties in the `data/biomechanical_parameter_guesses.csv` file.
* `06_plot_force_displacement.py`: Python script to plot measured and predicted force-displacement curves (Figure 5).
* `07_biomechanics_and_failurelocations.py`: Python script to analyse biomechanical parameters (strength, stiffness, Figures 7 and 8) and the locations of failure (Figures 9 and 10).
* `08_example_stresses.py`: Python script to plot stress distributions along the root axis (Figure 11).

The subfolder `python_functions/` contains Python functions and classes:

* `python_functions/beam.py`: Contains python classes to describe and analyse:

        1. three-dimensional root geometry (`Shape3D` class).
        2. beam material behaviour (`Material` class).
        3. beam model for behaviour in uniaxial tension (`UniaxialTensionBeam` class). 
    
    Each of these classes has methods, for example the `Shape3D` class has methods to calculate arc length, curvature, fractal dimension etc. If you want to reuse this code, this file (probably) contains the piece(s) of code you are interested in.

* `python_functions/image_analysis.py`: Various functions for image analysis, used to extract medial axes and geometrical properties.


### `results/` folder

The subfolder `data/` contains files with results in the form of data (e.g. csv files with numerical data):
        
* `data/data_tests_summary.csv`: File with summarised results for each tested segment. Column headers are:

    `test_id`: unique identifier for tested segment.
    `paper_id`: test number in paper.
    `spanlength_mm`: test span length (initial distance between clamps), in mm.
    `arclength_mm`: arc length along undisplaced root segment, in mm.
    `peak_force_N`: peak tensile force measured in Instron, in N.
    `peak_displacement_mm`: Instron displacement at peak force, in mm.
    `stiffness_value_N/mm`: Maximum stiffness during test, in N/mm.
    `stiffness_force_N`: Instron force at moment of maximum stiffness, in N.
    `stiffness_displacement_mm`: Instron displacement at moment of maximum stiffness, in mm.
    `diameter_mean_mm`: Average diameter along initial root axis (assuming circular shape), in mm.
    `diameter_sd_mm`: Standard deviation of root diameter along root axis, in mm.
    `diameter_min_mm`: Minimum diameter along root axis, in mm.
    `diameter_max_mm`: Maximum diameter along root axis, in mm.
    
* `data/predictions/final_step/`: Folder with files describing predicted shape and stresses along the displaced root axis at the moment of reaching peak force, for each tested segment. Each test has its own csv file with the following headers:

    * `v`: Spline coordinate, in mm.
    * `s`: Root axis coordinate, in mm.
    * `x`, `y` and `z`: Displaced root position in Cartesian coordinate system, in mm.
    * `theta1`, `theta2` and `theta3`: Rotations describing the local coordinate system, in radians.
    * `F1`: Axial force, in N.
    * `M1`, `M2` and `M3`: Torsion and bending moments in local coordinate system, in Nmm.
    * `eps1`: Axial strain, in mm/mm.
    * `kappa1`, `kappa2`, `kappa3`: Root curvature strain, in dimensionless coordinates.
    * `epsf_min`, `epsf_medial` and `epsf_max`: root fibre strain on cross-section, at locations where smallest, at medial axis, and at location where largest.
    * `tf_min`, `tf_medial` and `tf_max`: root fibre stress on cross-section, at locations where smallest, at medial axis, and at location where largest.

* `data/predictions/force_displacement/`: Folder with files describing the beam model predicted force--displacement behaviour, for each tested segment. Each test has its own csv file with the following headers:

    * `u`: Instron displacement, in mm.
    * `Fx`, `Fy` and `Fz`: Predicted force at clamp in x, y and z-directions, in N.
    * `Mx`, `My` and `Mz`: Predicted moments at clamp in x, y and z-directions, in Nmm.

* `data/root_axes/`: Folder with fitted initial root axis (created by `analysis/01_create_axes.py`), for each tested segment.  Each test has its own csv file with the following headers:

    * `x_mm`, `y_mm` and `z_mm`: Initial root position in Cartesian coordinates, in mm.
    * `diameter_y_mm` and `diameter_z_mm`: Diameters measured from images in y (right image) and z (left image) directions, in mm.
    * `breakage_y` and `breakage_z`: Value of 1 indicates position along root where failure was observed.
    * `row_left`, `column_left`, `row_right` and `column_right`: Pixel positions in images.
    * `v_mm`: Spline coordinate, in mm.

* `data/root_polygons/`: Folder with polygon coordinates describing initial root positions in each image, for each tested segment.  Each test has two csv files, one for the left and one for the right image, with the following headers:

    * `x_mm` and `y_mm` (right image) or `z_mm` (left image): positions of polygon vertices in Cartesian coordinates, in mm.
    * `row` and `column`: positions of polygon vertices in image pixel coordinates.

The subfolder `plots/` contains all plots generated by the various analysis files in the `analysis/` folder.


## Python environment

All used Python packges are listed in the `environment.yml` file, which can be used to recreate the used Python environment. Not all packages are strictly necessary for every task. In short:

* `pandas` is used for data management.
* `numpy` and `scipy` are used for data manipulation/computation.
* `matplotlib` is used for any plotting. 
* A combination of `networkx`, `skan` and `ccma` is used to extract and smooth the medial axes of each tested root segment. These packages are only required to rerun the `analysis/01_create_axes.py` script.
* `pyrootmemo` is used to conduct power law fitting. Please note that this package may not yet be available through the usual channels. Please see its dococumentation for [installation instructions](https://pyrootmemo.readthedocs.io/latest/quickstart.html#installation). This package is only required to rerun the `analysis/07_biomechanics_and_failurelocations.py` script.


## Guidance for reusing the beam model

If you want to use this code to make predictions for your own root, follow the following procedure:

1. Create a three-dimensional root shape object, using the `Shape3D` class defined in the `analysis/python/beam.py` file:

    ```python
    import numpy as np
    xyz = np.array([
        np.linspace(0.0, 100.0, 100),               # x-coordinates [mm]
        5.0 * np.sin(np.linspace(0.0, np.pi, 100)), # y-coordinates [mm]
        np.zeros(100)                               # z-coordinates [mm]
    ])
    diameter = np.full(100, 2.0)                  # diameter at every point [mm]
    root_shape = Shape3D(xyz, diameter)
    ```

2. Define material behaviour, using the `Material` class defined in the `analysis/python/beam.py` file. Assuming this class has been imported already:

    ```python
    tissue = Material(
        100.0,                        # Elastic modulus, MPa
        plastic_modulus = 25.0,       # Plastic modulus, MPa  
        yield_strain = 0.05           # yield strain, in mm/mm
    )
    ```

3. Create a tensile test, using the `UniaxialTensionBeam` class defined in the `analysis/python/beam.py` file:

    ```python
    beam = UniaxialTensionBeam(root_shape, tissue)
    ```

4. Run predictions for a series of displacement steps:

    ```python
    max_displacement = 100.0    # Max tensile displacement, in mm
    n_steps = 50                # Number of (equally-spaced) displacement steps
    sol = beam.solve(max_displacement, n_steps = n_steps)
    ```   

5. Create some pandas dataframes with results:

    ```python
    # extract dataframe with force-displacement results
    df_force_disp = sol.create_dataframe_test()          
    # extract dataframe with root axis at last step 
    df_beam_shape = sol.create_dataframe_axis()
    ```

These steps only required the `numpy`, `scipy` and `pandas` Python packages to be installed.

For more information about all attributes and methods of each of the classes used above, please see the Python documented code.