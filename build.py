"""Build Duna and run its validation suite."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def compiler_environment():
    if os.name != 'nt' or (os.getenv('VSCMD_ARG_TGT_ARCH') == 'x64' and shutil.which('cl')):
        return
    finder = Path(os.environ['ProgramFiles(x86)']) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    if not finder.exists():
        sys.exit('Install Visual Studio C++ x64 build tools.')
    directory = subprocess.check_output([
        finder, '-latest', '-products', '*', '-requires',
        'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath',
    ], text=True).strip()
    setup = Path(directory) / 'VC/Auxiliary/Build/vcvars64.bat'
    if not setup.exists():
        sys.exit('Visual Studio C++ x64 tools not found.')
    # Import the environment from the vendor SDK, without running user arguments in cmd.
    data = subprocess.check_output(f'cmd.exe /d /u /c call "{setup}" >nul && set',
                                   encoding='utf-16-le')
    for line in data.splitlines():
        key, sep, value = line.partition('=')
        if key and sep:
            os.environ[key] = value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compile-only', action='store_true', help='Skip GPU tests and benchmarks')
    mode.add_argument('--full', action='store_true', help='Benchmark all sizes')
    mode.add_argument('--quick', action='store_true', help='Benchmark the default sizes')
    parser.parse_args()
    compiler_environment()
    sys.exit(subprocess.call([sys.executable, ROOT/'tools/build.py', *sys.argv[1:]], cwd=ROOT))
