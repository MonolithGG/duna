"""Validate the GPU and benchmark Duna without rebuilding."""
import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def benchmark(full):
    exe = ROOT/'out'/('duna.exe' if os.name == 'nt' else 'duna')
    if not exe.is_file():
        raise SystemExit('Run python build.py --compile-only first.')
    mode = 'full' if full else 'quick'
    for args in (['info'], ['test'], ['bench', '--' + mode]):
        subprocess.run([exe, *args], cwd=ROOT, check=True)
    print(f'Results in reports/{mode}.csv and reports/{mode}.profile')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--quick', action='store_true', help='Benchmark two sizes')
    group.add_argument('--full', action='store_true', help='Benchmark all sizes (default)')
    benchmark(not parser.parse_args().quick)
