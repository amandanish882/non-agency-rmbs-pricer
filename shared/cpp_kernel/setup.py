"""
Build script for the RMBS `pricing_kernel` C++ extension module.

Exposes Hull-White 1F Monte Carlo (MCEngine) and tranche waterfall
(WaterfallEngine) to Python under module name `pricing_kernel`.

Platform-specific compile flags:
  - Windows (MSVC):      /O2 /std:c++17 /EHsc
  - Linux / macOS (GCC/Clang): -O3 -std=c++17 -fPIC

Usage:
    pip install ./shared/cpp_kernel/
    # or
    cd shared/cpp_kernel && python setup.py build_ext --inplace

Debug build (generates .pdb on Windows, enables gdb/lldb stepping on Unix):
    python setup.py build_ext --inplace --debug
"""

import os
import sys
import platform
import pybind11
from setuptools import setup, Extension

# Detect debug mode: --debug flag or DEBUG_BUILD=1 env var
debug_mode = "--debug" in sys.argv or os.environ.get("DEBUG_BUILD") == "1"

ext_modules = [
    Extension(
        "pricing_kernel",
        ["bindings/pybind_module.cpp"],
        include_dirs=["include", pybind11.get_include()],
        language="c++",
    ),
]

# Platform-specific compile flags
if platform.system() == "Windows":
    if debug_mode:
        for ext in ext_modules:
            ext.extra_compile_args = ["/Od", "/Zi", "/std:c++17", "/EHsc", "/DDEBUG"]
            ext.extra_link_args = ["/DEBUG:FULL"]
    else:
        for ext in ext_modules:
            ext.extra_compile_args = ["/O2", "/std:c++17", "/EHsc"]
else:
    # Linux and macOS share the same GCC/Clang-style flags.
    if debug_mode:
        for ext in ext_modules:
            ext.extra_compile_args = ["-O0", "-g", "-std=c++17", "-fPIC", "-DDEBUG"]
    else:
        for ext in ext_modules:
            ext.extra_compile_args = ["-O3", "-std=c++17", "-fPIC"]

setup(
    name="pricing_kernel",
    version="1.0.0",
    description="RMBS C++ pricing kernel: Hull-White 1F MC + tranche waterfall",
    ext_modules=ext_modules,
)
