"""Inkbench local digit lab."""
import os

# Bound resource use and remove BLAS scheduling variation in fresh processes.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
