"""Build a small dependency-free C++17 library alongside the Python module."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LIB = ROOT / ('prisms.dll' if os.name == 'nt' else 'kernel.so')

if __name__ == '__main__':
    flags = ['-static', '-static-libgcc', '-static-libstdc++'] if os.name == 'nt' else ['-fPIC']
    flags += ['-dynamiclib' if sys.platform == 'darwin' else '-shared']
    subprocess.run([os.environ.get('CXX', 'g++'), '-O3', '-std=c++17', '-ffp-contract=off',
                    *flags, str(ROOT / 'kernel.cpp'), str(ROOT / 'fast.cpp'), '-o', str(LIB)], check=True)

