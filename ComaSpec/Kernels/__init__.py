"""Kernels: the formulas of ComaSpec as pure functions of arrays.

Each function takes arrays and, last, the array backend `xp`, and keeps the equation it
implements in its docstring. The rules are in `ComaSpec/Utils/Backend.py`. Users do not
call kernels: the objects do, and they check the inputs and raise the errors.
"""
