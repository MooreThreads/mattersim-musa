from setuptools import setup, Extension
import numpy as np
from Cython.Build import cythonize

extensions = cythonize([
    Extension(
        "mattersim.datasets.utils.threebody_indices",
        ["src/mattersim/datasets/utils/threebody_indices.pyx"],
        include_dirs=[np.get_include()],
        define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_24_API_VERSION")],
    )
])

cmdclass = {}
try:
    import torch
    import torch_musa
    from torch_musa.utils.musa_extension import BuildExtension, MUSAExtension

    extensions.append(
        MUSAExtension(
            name="mattersim.utils._musa_fp64_ops",
            sources=["src/mattersim/utils/musa_fp64_ops.mu"],
        )
    )
    cmdclass["build_ext"] = BuildExtension
except ImportError:
    pass

setup(
    ext_modules=extensions,
    cmdclass=cmdclass,
)
