from __future__ import annotations

import os
import sys
import warnings

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _compile_args() -> list[str]:
    if sys.platform == "win32":
        return ["/O2", "/std:c++17"]
    args = ["-O3", "-std=c++17"]
    if sys.platform == "darwin":
        args.append("-mmacosx-version-min=11.0")
    return args


class OptionalBuildExt(build_ext):
    """Build the native C++17 spatial accelerator, falling back cleanly if unavailable."""

    def build_extension(self, ext: Extension) -> None:
        try:
            super().build_extension(ext)
        except Exception as exc:
            if os.environ.get("ORRERY_REQUIRE_NATIVE") == "1":
                raise
            warnings.warn(
                f"Could not compile optional native extension {ext.name} ({exc}); "
                "Orrery will use its pure-NumPy/SciPy fallback.",
                stacklevel=2,
            )


ext_modules = []
if os.environ.get("ORRERY_NO_NATIVE") != "1":
    ext_modules.append(
        Extension(
            "orrery._native",
            sources=["src/orrery/_native/orrery_native.cpp"],
            language="c++",
            extra_compile_args=_compile_args(),
        )
    )

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt},
)
