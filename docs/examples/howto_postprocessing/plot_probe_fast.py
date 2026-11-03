"""
Fast data access for xdmf
=========================

This example shows how to quickly access values of MeshSeries in XDMF format.
"""

# %%

# sphinx_gallery_start_ignore

# sphinx_gallery_thumbnail_number = -1

# sphinx_gallery_end_ignore

import matplotlib.pyplot as plt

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
# We will use one of the ogstools examples for this demonstration

# %%
ms = examples.load_meshseries_LF_2D_XDMF()

# %% [markdown]
# Access data quickly
# -------------------
# If you have a MeshSeries in XDMF format you can use
# :meth:`~ogstools.MeshSeries.probe_values` to access its data much
# faster than with :meth:`~ogstools.MeshSeries.probe`.
# It does however only work on point- (or cell-) ids and returns a
# numpy array instead of a MeshSeries.
# To access the data at a set of points, simply use

# %%
pressures = ms.probe_values([], ot.variables.pressure, ids=[5, 15, 47])

# %% [markdown]
# The same syntax also lets you access cell_data

# %%
material_ids = ms.probe_values([], "MaterialIDs", ids=[2, 7, 8])

# %% [markdown]
# Since probe_values utilises the unique structure of XDMF files to read only
# the requested data (instead of the whole mesh) this method requires you to
# know (and specify) the ids of the points or cells you are looking for.

# %% [markdown]
# Further usage
# -------------
# Since probe_values returns a numpy array instead of a MeshSeries, most ogstools
# functions are unable to further analyse the data. You can however use other python
# libraries (like matplotlib) for further analysis

# %%
fig, ax = plt.subplots()
ax.plot(ms.timevalues, pressures)
ax.legend(["point 5", "point 15", "point 47"])
fig.show()
