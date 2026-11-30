"""
Probing MeshSeries
==================

This example shows how to access MeshSeries data on subsets of the geometry.
"""

# %%

# sphinx_gallery_start_ignore

# sphinx_gallery_thumbnail_number = -1

# sphinx_gallery_end_ignore

import numpy as np

import ogstools as ot
from ogstools import examples

# %% [markdown]
# To get a MeshSeries you would usually use:
#
# ..  code-block:: python
#
#   ms = MeshSeries("filepath/filename")
#
# or
#
# ..  code-block:: python
#
#   ms = sim.meshseries
#
# We will use one of the OGSTools examples for this demonstration.

# %%
ms = examples.load_meshseries_LF_2D_XDMF()
print(f"Original MeshSeries number of points: {ms[0].n_points}")
print(f"Original MeshSeries number of timesteps: {len(ms.timesteps)}")

# %% [markdown]
# If you have run a simulation but are only interested in results at a few points instead of the entire domain, it is often useful to extract only the data you need before proceeding with your analysis.
# To achieve this, OGSTools offers two inbuilt functions: :meth:`~ogstools.MeshSeries.probe`, which creates a new MeshSeries and :meth:`~ogstools.MeshSeries.probe_values`, which returns a numpy array containing the values at your requested points.

# %% [markdown]
# Probing
# -------
# :meth:`~ogstools.MeshSeries.probe` takes a list of points as input and returns a new MeshSeries with the same time values as the original but spatially restricted to your points.
# You can additionally specify which variables (both point and cell data) of the original MeshSeries you want to keep in the new one. If you do not specify any variables all point data is kept as default.
# The resulting MeshSeries can then be used for further analysis, e.g. plotting. For further information see :ref:`sphx_glr_auto_examples_howto_plot_plot_observation_points.py`, :ref:`sphx_glr_auto_examples_howto_postprocessing_plot_aggregate.py` or :ref:`sphx_glr_auto_examples_howto_plot_plot_analytical_solution.py`.

# %%
points = np.array([[1, 1, 0], [3, 4, 0]])
probes = ms.probe(points=points, data_name=ot.variables.pressure)
print(f"Reduced MeshSeries number of points: {probes[0].n_points}")
print(f"Reduced MeshSeries number of timesteps: {len(probes.timesteps)}")
fig = probes.plot_line(ot.variables.pressure, labels=["x:1, y:1", "x:3, y:4"])
# %% [markdown]
# .. note::
#    Since the data in a MeshSeries is only stored on the cells/their vertices, interpolation is usually necessary to get the data at the specified points.
#    You can set the interpolation method either as "linear" or "nearest" (i.e. nearest neighbour) as an additional parameter of :meth:`~ogstools.MeshSeries.probe`.

# %% [markdown]
# Probing values only
# -------------------
# Alternatively, you can use :meth:`~ogstools.MeshSeries.probe_values` to get only a numpy array of the values at your specified points over time.
# The process of doing this is essentially the same as above:

# %%
pressure_values = ms.probe_values(
    points=points, data_name=ot.variables.pressure
)
print(f"Shape of pressure_values: {pressure_values.shape}")

# %% [markdown]
# Since probe_values returns a numpy array instead of a MeshSeries, most OGSTools
# functions are unable to further analyse the data. You can however use other Python
# libraries (like matplotlib) for further analysis.

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot(ms.timevalues, pressure_values)
ax.legend(["x:1, y:1", "x:3, y:4"])
fig.show()

# %% [markdown]
# Access data quickly for XDMF
# ----------------------------
# If you have a MeshSeries in XDMF format and only need data at mesh vertices or cells whose ids you already know, you can use
# :meth:`~ogstools.MeshSeries.probe_values` to access its data much faster using ids instead of coordinates.
# Since you again only get a numpy array containing the values at the ids over time, you need to fall back on other libraries to analyse these results as well.
# To access the data at a set of points this way, simply use:

# %%
point_ids = [5, 15, 47]
pressure_values = ms.probe_values([], ot.variables.pressure, ids=point_ids)
print(f"Shape of pressure_values: {pressure_values.shape}")

# %% [markdown]
# The same syntax also lets you access cell_data.

# %%
cell_ids = [2, 7, 8]
material_id_values = ms.probe_values([], "MaterialIDs", ids=cell_ids)
print(f"Shape of material_id_values: {material_id_values.shape}")

# %% [markdown]
# To find the point or cell ids you can use pyvistas `find_closest_point` or `find_containing_cell` functions (though note that the first mesh has to be read and its entire geometry constructed for these operations which can be computationally intensive as well).

# %%
points = ([12, 4, 0], [10, 0, 0], [0, 3.5, 0])
print(
    f"point ids: {[ms[0].find_closest_point(coordinates) for coordinates in points]}"
)
cell_centers = ([0.5, 1.25, 0], [1.5, 1.75, 0], [2.5, 0.25, 0])
print(
    f"cell ids: {[ms[0].find_containing_cell(coordinates) for coordinates in cell_centers]}"
)
# %% [markdown]
# Access the H5-file directly (advanced)
# --------------------------------------
# To execute the fast probing on MeshSeries saved in XDMF format, OGSTools utilises
# a Python library called `h5py <https://docs.h5py.org/en/stable/>`_ to efficiently
# read the underlying h5-file which contains the actual data. If you wish to access the underlying h5-file
# directly you can get its path using :meth:`~ogstools.MeshSeries.rawdata_file`.
# You can then read the timevalues and mesh data (in this case pressure) directly from the file.
# Each data field is stored with one row per time index and one column per spatial index (i.e. point or cell id).

# %%
import h5py

h5_path = ms.rawdata_file()
with h5py.File(h5_path, "r") as h5_file:
    mesh_group = next(iter(h5_file["meshes"].values()))
    print(list(mesh_group.keys()))
    h5_times = h5_file["times"][:]
    h5_pressures = mesh_group["pressure"][:, [5, 15, 47]]
print(f"Shape of h5_pressures: {h5_pressures.shape}")

# %% [markdown]
# Since the data in the h5-file is stored in the units used
# by the simulation (in this case Pa instead of MPa) we have to transform it
# before we plot again to check that we have accessed the same data.
# %%
h5_pressures = ot.variables.pressure.transform(h5_pressures)
fig, ax = plt.subplots()
ax.plot(h5_times, h5_pressures)
ax.legend(["point 5", "point 15", "point 47"])
fig.show()

# %%
