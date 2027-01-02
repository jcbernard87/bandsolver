"""Support code for one-dimensional cell models built on bandsolver: everything around the model itself.

- ``driver``: runs a protocol of constant-current, constant-voltage and rest steps in time
- ``protocol``: reads the protocol text
- ``restart``: restart files
- ``output``: the columns to write, and profiles against position
- ``namelist``: reads the input file (a Fortran namelist subset)
- ``mesh``: the mesh of a separator and a cathode

Optional: ``import bandsolver`` does not load it. It holds no equations; a model describes itself to the driver by
subclassing ``driver.Stepper``. Plain Python and numpy.
"""
