"""Compiles raster.c once and loads it. Recompiles by itself when the C file changes."""
import ctypes
import hashlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).with_name("raster.c")
FLAGS = ["-O3", "-ffast-math", "-shared"]


def compilers():
    """Every C compiler that can be used, in order of preference."""
    found = [os.environ["CC"].split()] if os.environ.get("CC") else []
    found += [[p] for p in map(shutil.which, ("gcc", "clang", "cc")) if p]
    if importlib.util.find_spec("ziglang"):
        found.append([sys.executable, "-m", "ziglang", "cc"])
    return found


def cache_dir():
    home = os.environ.get("PS1ENGINE_CACHE")
    return Path(home) if home else Path.home() / ".cache" / "ps1engine"


def library_path():
    mark = hashlib.sha256(SOURCE.read_bytes() + " ".join(FLAGS + [platform.system(), platform.machine()]).encode()).hexdigest()[:16]
    ext = {"Windows": ".dll", "Darwin": ".dylib"}.get(platform.system(), ".so")
    return cache_dir() / ("raster-" + mark + ext)


def build():
    target = library_path()
    if target.is_file():
        return target
    options, errors = compilers(), []
    if not options:
        raise RuntimeError("No C compiler found. Install one, or run: pip install ziglang")
    target.parent.mkdir(parents=True, exist_ok=True)
    extra = [] if os.name == "nt" else ["-fPIC", "-lm"]
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:          # two processes may compile at the same time
        out = Path(tmp) / target.name
        for cc in options:
            r = subprocess.run([*cc, *FLAGS, str(SOURCE), "-o", str(out), *extra], capture_output=True, text=True, errors="replace")
            if r.returncode == 0 and out.is_file():
                try:
                    os.replace(out, target)
                except PermissionError:                                  # on Windows, another process is already using it
                    if not target.is_file():
                        raise
                return target
            errors.append("%s: %s" % (cc[-1], r.stderr.strip()[-400:]))
    raise RuntimeError("raster.c did not compile.\n" + "\n".join(errors))


_library = None


def library():
    global _library
    if _library is None:
        lib = ctypes.CDLL(str(build()))
        p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.ps1_render.argtypes = [i, i, i, p, p, p, p, p, p, p, p, p, p, p, f, p]
        lib.ps1_render.restype = i
        _library = lib
    return _library
