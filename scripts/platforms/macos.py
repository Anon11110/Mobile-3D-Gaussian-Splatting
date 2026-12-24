#!/usr/bin/env python3
"""
macOS-specific platform configuration.
"""

import platform
from typing import List

from utils.terminal import term
from .platformBase import PlatformConfig


class MacOSConfig(PlatformConfig):
    """macOS-specific configuration."""

    default_backend = "metal4"

    # macOS-specific CMake generators
    XCODE = "Xcode"
    UNIX_MAKEFILES = "Unix Makefiles"
    NINJA = "Ninja"

    def get_default_generator(self) -> str:
        """Get the default CMake generator for macOS."""
        return self.XCODE

    def get_supported_generators(self) -> List[str]:
        """Get list of supported CMake generators for macOS."""
        return [self.XCODE, self.UNIX_MAKEFILES, self.NINJA]

    def configure(self):
        term.section("Configuring for macOS")

        # macOS-specific CMake settings
        arch = platform.machine().lower()
        if arch in ("arm64", "aarch64"):
            osx_arch = "arm64"
        else:
            osx_arch = "x86_64"

        self.cmake_args.extend(
            [
                "-G",
                self.get_default_generator(),  # Use Xcode generator by default
                f"-DCMAKE_OSX_ARCHITECTURES={osx_arch}",  # Keep architecture stable across shells
            ]
        )

        return True
