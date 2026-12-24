#!/usr/bin/env python3
"""
Unit tests for configure.py refactored functions.
"""

import unittest
import tempfile
import argparse
import os
import sys
import subprocess
import re
from pathlib import Path
from unittest.mock import patch, MagicMock, mock_open

# Add parent directory to path to import from scripts/
sys.path.append(str(Path(__file__).parent.parent))

from utils.terminal import term
from platforms.windows import WindowsConfig, detect_visual_studio_installations
from platforms.macos import MacOSConfig
from platforms import get_platform_config
from utils.configure.types import (
    # Error handling and Result types
    ConfigureError,
    PlatformError,
    CMakeError,
    BuildError,
    ValidationError,
    Result,
    handle_error,
    # Types
    BuildType,
    GeneratorInfo,
)
from utils.configure.cmake_core import (
    get_cmake_generators,
    generator_problem,
    # Target discovery functions
    discover_cmake_targets,
    discover_build_targets,
    # Output filtering
    OutputConfig,
    filter_build_output,
    # Environment
    log_environment_info,
    # Running
    run_executable,
    print_success_instructions,
)
import configure
from utils.configure.constants import BuildConstants
from utils.configure.output_strategies import ErrorOnlyStrategy, WarningLevelStrategy
from configure import (
    create_argument_parser,
    # Command classes
    Command,
    ConfigureCommand,
    BuildCommand,
    CommandFactory,
    main,
)


class TestBuildTypeEnum(unittest.TestCase):
    """Test BuildType enum functionality."""

    def test_debug_value(self):
        self.assertEqual(BuildType.DEBUG.value, "Debug")

    def test_release_value(self):
        self.assertEqual(BuildType.RELEASE.value, "Release")

    def test_enum_members(self):
        self.assertEqual(len(BuildType), 3)
        self.assertIn(BuildType.DEBUG, BuildType)
        self.assertIn(BuildType.RELEASE, BuildType)
        self.assertIn(BuildType.RELWITHDEBINFO, BuildType)


class TestVisualStudioDetection(unittest.TestCase):
    """Test Visual Studio detection functionality."""

    def test_detect_visual_studio_no_vswhere(self):
        """Test detection when vswhere.exe doesn't exist."""
        with patch.dict(os.environ, {"ProgramFiles(x86)": "/nonexistent/path"}):
            installations = detect_visual_studio_installations()
            self.assertEqual(installations, [])

    def test_detect_visual_studio_empty_program_files(self):
        """Test detection when ProgramFiles(x86) is empty string."""
        with patch.dict(os.environ, {"ProgramFiles(x86)": ""}):
            installations = detect_visual_studio_installations()
            self.assertEqual(installations, [])

    @patch("subprocess.run")
    @patch("pathlib.Path.exists")
    def test_detect_visual_studio_single_installation(self, mock_exists, mock_run):
        """Test detection of a single VS installation."""
        mock_exists.return_value = True
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = '[{"installationVersion": "17.9.34728.136"}]'
        mock_run.return_value = mock_result

        with patch.dict(
            os.environ, {"ProgramFiles(x86)": "C:\\Program Files (x86)"}
        ):
            installations = detect_visual_studio_installations()

        self.assertEqual(installations, [(17, 2022)])

    @patch("subprocess.run")
    @patch("pathlib.Path.exists")
    def test_detect_visual_studio_multiple_installations(self, mock_exists, mock_run):
        """Test detection of multiple VS installations."""
        mock_exists.return_value = True
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = """[
            {"installationVersion": "17.9.34728.136"},
            {"installationVersion": "18.0.12345.0"}
        ]"""
        mock_run.return_value = mock_result

        with patch.dict(
            os.environ, {"ProgramFiles(x86)": "C:\\Program Files (x86)"}
        ):
            installations = detect_visual_studio_installations()

        # Should be sorted descending by major version
        self.assertEqual(installations, [(18, 2026), (17, 2022)])

    @patch("subprocess.run")
    @patch("pathlib.Path.exists")
    def test_detect_visual_studio_filters_old_versions(self, mock_exists, mock_run):
        """Test that VS versions below 2022 (major < 17) are filtered out."""
        mock_exists.return_value = True
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = """[
            {"installationVersion": "16.11.12345.0"},
            {"installationVersion": "17.9.34728.136"},
            {"installationVersion": "15.9.12345.0"}
        ]"""
        mock_run.return_value = mock_result

        with patch.dict(
            os.environ, {"ProgramFiles(x86)": "C:\\Program Files (x86)"}
        ):
            installations = detect_visual_studio_installations()

        # Only VS 17 (2022) should be included
        self.assertEqual(installations, [(17, 2022)])

    @patch("subprocess.run")
    @patch("pathlib.Path.exists")
    def test_detect_visual_studio_deduplicates_same_major(self, mock_exists, mock_run):
        """Test that multiple installations of the same major version are deduplicated."""
        mock_exists.return_value = True
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = """[
            {"installationVersion": "17.9.34728.136"},
            {"installationVersion": "17.8.12345.0"},
            {"installationVersion": "17.7.54321.0"}
        ]"""
        mock_run.return_value = mock_result

        with patch.dict(
            os.environ, {"ProgramFiles(x86)": "C:\\Program Files (x86)"}
        ):
            installations = detect_visual_studio_installations()

        # Should only have one entry for major version 17
        self.assertEqual(installations, [(17, 2022)])

    @patch("subprocess.run")
    @patch("pathlib.Path.exists")
    def test_detect_visual_studio_extrapolates_future_versions(
        self, mock_exists, mock_run
    ):
        """Test that unknown future VS versions are extrapolated correctly."""
        mock_exists.return_value = True
        mock_result = MagicMock()
        mock_result.returncode = 0
        # VS 19 would be the version after VS 18 (2026)
        mock_result.stdout = '[{"installationVersion": "19.0.12345.0"}]'
        mock_run.return_value = mock_result

        with patch.dict(
            os.environ, {"ProgramFiles(x86)": "C:\\Program Files (x86)"}
        ):
            installations = detect_visual_studio_installations()

        # VS 19 should extrapolate to 2030 (2022 + (19-17)*4)
        self.assertEqual(installations, [(19, 2030)])

    @patch("subprocess.run")
    @patch("pathlib.Path.exists")
    def test_detect_visual_studio_handles_vswhere_failure(self, mock_exists, mock_run):
        """Test handling of vswhere.exe failure."""
        mock_exists.return_value = True
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = ""
        mock_run.return_value = mock_result

        with patch.dict(
            os.environ, {"ProgramFiles(x86)": "C:\\Program Files (x86)"}
        ):
            installations = detect_visual_studio_installations()

        self.assertEqual(installations, [])

    @patch("subprocess.run")
    @patch("pathlib.Path.exists")
    def test_detect_visual_studio_handles_invalid_json(self, mock_exists, mock_run):
        """Test handling of invalid JSON from vswhere."""
        mock_exists.return_value = True
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "not valid json"
        mock_run.return_value = mock_result

        with patch.dict(
            os.environ, {"ProgramFiles(x86)": "C:\\Program Files (x86)"}
        ):
            installations = detect_visual_studio_installations()

        self.assertEqual(installations, [])

    @patch("subprocess.run")
    @patch("pathlib.Path.exists")
    def test_detect_visual_studio_handles_timeout(self, mock_exists, mock_run):
        """Test handling of vswhere.exe timeout."""
        mock_exists.return_value = True
        mock_run.side_effect = subprocess.TimeoutExpired("vswhere", 10)

        with patch.dict(
            os.environ, {"ProgramFiles(x86)": "C:\\Program Files (x86)"}
        ):
            installations = detect_visual_studio_installations()

        self.assertEqual(installations, [])

    @patch("subprocess.run")
    @patch("pathlib.Path.exists")
    def test_detect_visual_studio_handles_missing_version(self, mock_exists, mock_run):
        """Test handling of installations with missing version info."""
        mock_exists.return_value = True
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = """[
            {"displayName": "Visual Studio 2022"},
            {"installationVersion": "17.9.34728.136"}
        ]"""
        mock_run.return_value = mock_result

        with patch.dict(
            os.environ, {"ProgramFiles(x86)": "C:\\Program Files (x86)"}
        ):
            installations = detect_visual_studio_installations()

        # Should only include the one with valid version
        self.assertEqual(installations, [(17, 2022)])


class TestPlatformGenerators(unittest.TestCase):
    """Test platform-specific generator functionality."""

    @patch("platforms.windows.detect_visual_studio_installations")
    def test_windows_generators_with_detection(self, mock_detect):
        """Test Windows platform generator configuration with VS detection."""
        mock_detect.return_value = [(17, 2022)]

        config = WindowsConfig()
        self.assertEqual(config.get_default_generator(), "Visual Studio 17 2022")
        supported = config.get_supported_generators()
        self.assertIn("Visual Studio 17 2022", supported)
        self.assertIn("Ninja", supported)

    @patch(
        "platforms.windows.get_cmake_generators",
        return_value=["Visual Studio 18 2026", "Visual Studio 17 2022"],
    )
    @patch("platforms.windows.detect_visual_studio_installations")
    def test_windows_generators_vs2026_detected(self, mock_detect, _mock_generators):
        """Test Windows platform with VS 2026 as newest installation."""
        mock_detect.return_value = [(18, 2026), (17, 2022)]

        config = WindowsConfig()
        self.assertEqual(config.get_default_generator(), "Visual Studio 18 2026")
        supported = config.get_supported_generators()
        self.assertIn("Visual Studio 18 2026", supported)
        self.assertIn("Visual Studio 17 2022", supported)
        self.assertIn("Ninja", supported)

    @patch("platforms.windows.detect_visual_studio_installations")
    def test_windows_generators_fallback_when_detection_fails(self, mock_detect):
        """Test Windows platform falls back to VS 2022 when detection fails."""
        mock_detect.return_value = []

        config = WindowsConfig()
        self.assertEqual(config.get_default_generator(), "Visual Studio 17 2022")
        supported = config.get_supported_generators()
        self.assertIn("Visual Studio 17 2022", supported)
        self.assertIn("Ninja", supported)

    @patch("platforms.windows.detect_visual_studio_installations")
    def test_windows_generators_always_includes_vs2022(self, mock_detect):
        """Test that VS 2022 is always included even if not detected."""
        # Only VS 2026 detected, but VS 2022 should still be in supported list
        mock_detect.return_value = [(18, 2026)]

        config = WindowsConfig()
        supported = config.get_supported_generators()
        self.assertIn("Visual Studio 17 2022", supported)
        self.assertIn("Visual Studio 18 2026", supported)

    def default_generator(self, installed, known):
        with patch(
            "platforms.windows.detect_visual_studio_installations",
            return_value=installed,
        ), patch("platforms.windows.get_cmake_generators", return_value=known):
            return WindowsConfig().get_default_generator()

    def test_visual_studio_newer_than_cmake_is_passed_over(self):
        generator = self.default_generator(
            [(18, 2026), (17, 2022)], ["Visual Studio 17 2022", "Ninja"]
        )
        self.assertEqual(generator, "Visual Studio 17 2022")

    def test_newest_visual_studio_stays_when_cmake_knows_none(self):
        """Another one is not installed: generator_problem says what to do."""
        generator = self.default_generator([(18, 2026)], ["Visual Studio 17 2022"])
        self.assertEqual(generator, "Visual Studio 18 2026")

    def test_newest_visual_studio_when_cmake_cannot_be_asked(self):
        generator = self.default_generator([(18, 2026), (17, 2022)], [])
        self.assertEqual(generator, "Visual Studio 18 2026")

    def test_windows_generators_no_mocking(self):
        """Test Windows platform generator without mocking (actual detection)."""
        config = WindowsConfig()
        default = config.get_default_generator()
        supported = config.get_supported_generators()

        # Default should be a Visual Studio generator or the fallback
        self.assertTrue(
            default.startswith("Visual Studio") or default == "Visual Studio 17 2022"
        )

        # Ninja should always be supported
        self.assertIn("Ninja", supported)

        # VS 2022 should always be in supported list
        self.assertIn("Visual Studio 17 2022", supported)

    def test_macos_generators(self):
        """Test macOS platform generator configuration."""
        config = MacOSConfig()
        self.assertEqual(config.get_default_generator(), "Xcode")
        supported = config.get_supported_generators()
        self.assertIn("Xcode", supported)
        self.assertIn("Unix Makefiles", supported)
        self.assertIn("Ninja", supported)
        self.assertEqual(len(supported), 3)

    @patch("platforms.windows.detect_visual_studio_installations")
    def test_generator_validation(self, mock_detect):
        """Test generator validation across platforms."""
        mock_detect.return_value = [(17, 2022)]

        windows_config = WindowsConfig()
        self.assertTrue(windows_config.validate_generator("Visual Studio 17 2022"))
        self.assertTrue(windows_config.validate_generator("Ninja"))
        self.assertFalse(windows_config.validate_generator("Xcode"))

        macos_config = MacOSConfig()
        self.assertTrue(macos_config.validate_generator("Xcode"))
        self.assertTrue(macos_config.validate_generator("Unix Makefiles"))
        self.assertFalse(macos_config.validate_generator("Visual Studio 17 2022"))


class TestPlatformConfiguration(unittest.TestCase):
    """Test the CMake arguments of the platforms."""

    @patch("platform.system", return_value="Linux")
    def test_linux_is_unsupported(self, _mock_system):
        self.assertIsNone(get_platform_config())

    def test_default_backend_is_passed_explicitly(self):
        # Without it, a backend chosen earlier stays in the CMake cache
        for config, backend in [(MacOSConfig(), "metal4"), (WindowsConfig(), "d3d12")]:
            config.setup_cmake_args("Release")
            self.assertEqual(
                config.cmake_args,
                ["-DCMAKE_BUILD_TYPE=Release", f"-DROJORHI_BACKEND={backend}"],
            )

    def test_backend_sets_the_rojorhi_backend(self):
        config = MacOSConfig()
        config.setup_cmake_args("Release", "null")
        self.assertIn("-DROJORHI_BACKEND=null", config.cmake_args)

    @patch.dict(os.environ, {}, clear=True)
    def test_macos_needs_no_sdk(self):
        config = MacOSConfig()
        config.setup_cmake_args("Release")
        self.assertTrue(config.configure())
        self.assertEqual(config.env_vars, {})
        args = " ".join(config.cmake_args)
        self.assertNotRegex(args, "(?i)vulkan|moltenvk|VK_|DEPLOYMENT_TARGET")

    @patch.dict(os.environ, {}, clear=True)
    def test_windows_needs_no_sdk(self):
        config = WindowsConfig()
        config.setup_cmake_args("Release")
        self.assertTrue(config.configure())
        self.assertNotRegex(" ".join(config.cmake_args), "(?i)vulkan")


def write_generator(build_dir: Path, generator: str) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "CMakeCache.txt").write_text(
        f"CMAKE_GENERATOR:INTERNAL={generator}\nCMAKE_BUILD_TYPE:STRING=Release\n"
    )


class TestRunExecutable(unittest.TestCase):
    """Test running a built target."""

    def run_in(self, generator, exe_subdir, mock_run, system="Darwin", exe="rojo-renderer"):
        mock_run.return_value = MagicMock(returncode=0)
        with tempfile.TemporaryDirectory() as temp_dir:
            build_dir = Path(temp_dir) / "build"
            write_generator(build_dir, generator)
            exe_dir = build_dir / exe_subdir
            exe_dir.mkdir(parents=True)
            (exe_dir / exe).touch()

            with patch("platform.system", return_value=system):
                self.assertTrue(
                    run_executable(
                        build_dir, "rojo-renderer", "Release", Path(temp_dir)
                    )
                )

            self.assertEqual(mock_run.call_args.kwargs["cwd"], Path(temp_dir))
            self.assertEqual(
                Path(mock_run.call_args.args[0][0]), exe_dir.resolve() / exe
            )

    @patch("subprocess.run")
    def test_multi_config_programs_are_in_the_build_type_folder(self, mock_run):
        self.run_in("Xcode", "bin/Release", mock_run)

    @patch("subprocess.run")
    def test_single_config_programs_are_in_bin(self, mock_run):
        self.run_in("Ninja", "bin", mock_run)

    @patch("subprocess.run")
    def test_windows_programs_end_in_exe(self, mock_run):
        self.run_in("Ninja", "bin", mock_run, "Windows", "rojo-renderer.exe")


class TestGeneratorOverride(unittest.TestCase):
    """Test the arguments left after --generator."""

    def override(self, generator):
        with patch(
            "platforms.windows.detect_visual_studio_installations",
            return_value=[(17, 2022)],
        ):
            config = WindowsConfig()
            config.setup_cmake_args("Release")
            config.configure()
            args = argparse.Namespace(generator=generator)
            ConfigureCommand(args, Path("."), Path("."))._override_generator(config)
        return config.cmake_args

    def test_ninja_takes_no_platform(self):
        args = self.override("Ninja")
        self.assertNotIn("-A", args)
        self.assertNotIn("x64", args)
        self.assertEqual(args[args.index("-G") + 1], "Ninja")

    def test_visual_studio_keeps_its_platform(self):
        args = self.override("Visual Studio 17 2022")
        self.assertEqual(args[args.index("-A") + 1], "x64")


class TestCMakeGenerators(unittest.TestCase):
    """Test asking CMake for its generators."""

    @patch("subprocess.run")
    def test_generators_come_from_cmake(self, mock_run):
        mock_run.return_value = MagicMock(
            stdout='{"generators": [{"name": "Ninja"}, {"name": "Xcode"}]}'
        )
        self.assertEqual(get_cmake_generators(), ["Ninja", "Xcode"])
        self.assertEqual(mock_run.call_args.args[0][1:], ["-E", "capabilities"])

    @patch("subprocess.run", side_effect=FileNotFoundError)
    def test_no_generators_without_cmake(self, _mock_run):
        self.assertEqual(get_cmake_generators(), [])

    def problem(self, generator, known):
        config = MagicMock(cmake_args=["-G", generator])
        with patch(
            "utils.configure.cmake_core.get_cmake_generators", return_value=known
        ):
            return generator_problem(config)

    def test_unknown_generator_says_what_to_do(self):
        problem = self.problem("Visual Studio 18 2026", ["Ninja"])
        self.assertIn("4.2 or newer", problem)
        self.assertIn("--generator Ninja", problem)

    def test_known_generator_is_no_problem(self):
        self.assertIsNone(self.problem("Ninja", ["Ninja"]))

    def test_no_problem_when_cmake_cannot_be_asked(self):
        self.assertIsNone(self.problem("Ninja", []))

    @patch("configure.clean_build_dir")
    @patch("configure.generator_problem", return_value="unknown generator")
    def test_unknown_generator_leaves_the_build_folder_alone(self, _mock, mock_clean):
        with patch("sys.argv", ["configure.py", "--clean", "--build-dir", "unused"]):
            self.assertNotEqual(main(), 0)
        mock_clean.assert_not_called()


class TestUnsupportedPlatform(unittest.TestCase):
    """Test running the script where the project does not build."""

    @patch("utils.configure.types.term")
    @patch("platform.system", return_value="Linux")
    def test_main_reports_the_platform(self, _mock_system, mock_term):
        for argv in [["configure.py"], ["configure.py", "build", "--list-targets"]]:
            with self.subTest(argv=argv), patch("sys.argv", argv):
                mock_term.reset_mock()
                self.assertNotEqual(configure.main(), 0)
                mock_term.error.assert_called_once_with("Unsupported platform: Linux")


class TestPrintedCommands(unittest.TestCase):
    """Test the commands printed after configuring."""

    @patch("builtins.print")
    @patch("platform.system", return_value="Windows")
    def test_paths_are_quoted(self, _mock_system, mock_print):
        with tempfile.TemporaryDirectory() as temp_dir:
            source_dir = Path(temp_dir) / "a project"
            source_dir.mkdir()
            (source_dir / "CMakeLists.txt").write_text("project(Splats)")
            build_dir = source_dir / "build"
            write_generator(build_dir, "Visual Studio 17 2022")
            (build_dir / "Splats.sln").touch()

            args = argparse.Namespace(build_type="Release")
            print_success_instructions(args, source_dir, build_dir)

            printed = [str(c.args[0]) for c in mock_print.call_args_list if c.args]
            resolved = build_dir.resolve()
            self.assertIn(
                f'  cmake --build "{resolved}" --config Release --parallel', printed
            )
            self.assertIn(f'  start "" "{build_dir / "Splats.sln"}"', printed)


class TestGeneratorInfo(unittest.TestCase):
    """Test GeneratorInfo dataclass and detection functionality."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.build_dir = Path(self.temp_dir)

    def tearDown(self):
        import shutil

        shutil.rmtree(self.temp_dir)

    def test_detect_visual_studio(self):
        """Test detection of Visual Studio generator."""
        cache_content = """
CMAKE_GENERATOR:INTERNAL=Visual Studio 17 2022
CMAKE_BUILD_TYPE:STRING=Release
"""
        cache_file = self.build_dir / "CMakeCache.txt"
        cache_file.write_text(cache_content)

        info = GeneratorInfo.detect(self.build_dir)
        self.assertEqual(info.name, "Visual Studio 17 2022")
        self.assertTrue(info.is_multi_config)

    def test_detect_xcode(self):
        """Test detection of Xcode generator."""
        cache_content = """
CMAKE_GENERATOR:INTERNAL=Xcode
CMAKE_BUILD_TYPE:STRING=Debug
"""
        cache_file = self.build_dir / "CMakeCache.txt"
        cache_file.write_text(cache_content)

        info = GeneratorInfo.detect(self.build_dir)
        self.assertEqual(info.name, "Xcode")
        self.assertTrue(info.is_multi_config)

    def test_detect_unix_makefiles(self):
        """Test detection of Unix Makefiles generator."""
        cache_content = """
CMAKE_GENERATOR:INTERNAL=Unix Makefiles
CMAKE_BUILD_TYPE:STRING=Release
"""
        cache_file = self.build_dir / "CMakeCache.txt"
        cache_file.write_text(cache_content)

        info = GeneratorInfo.detect(self.build_dir)
        self.assertEqual(info.name, "Unix Makefiles")
        self.assertFalse(info.is_multi_config)

    def test_detect_ninja(self):
        """Test detection of Ninja generator."""
        cache_content = """
CMAKE_GENERATOR:INTERNAL=Ninja
CMAKE_BUILD_TYPE:STRING=Debug
"""
        cache_file = self.build_dir / "CMakeCache.txt"
        cache_file.write_text(cache_content)

        info = GeneratorInfo.detect(self.build_dir)
        self.assertEqual(info.name, "Ninja")
        self.assertFalse(info.is_multi_config)

    def test_detect_no_cache_file(self):
        """Test detection when CMakeCache.txt doesn't exist."""
        info = GeneratorInfo.detect(self.build_dir)
        self.assertIsNone(info.name)
        self.assertFalse(info.is_multi_config)

    def test_detect_malformed_cache(self):
        """Test detection with malformed CMakeCache.txt."""
        cache_file = self.build_dir / "CMakeCache.txt"
        cache_file.write_text("malformed content")

        info = GeneratorInfo.detect(self.build_dir)
        self.assertIsNone(info.name)
        self.assertFalse(info.is_multi_config)

    def test_detect_multi_config_detection(self):
        """Test multi-config detection logic."""
        test_cases = [
            ("Visual Studio 16 2019", True),
            ("Visual Studio 17 2022", True),
            ("Xcode", True),
            ("Some Multi-Config Generator", True),
            ("Unix Makefiles", False),
            ("Ninja", False),
            ("", False),
        ]

        for generator_name, expected_multi_config in test_cases:
            with self.subTest(generator=generator_name):
                cache_content = f"CMAKE_GENERATOR:INTERNAL={generator_name}\n"
                cache_file = self.build_dir / "CMakeCache.txt"
                cache_file.write_text(cache_content)

                info = GeneratorInfo.detect(self.build_dir)
                self.assertEqual(info.is_multi_config, expected_multi_config)


class TestCreateArgumentParser(unittest.TestCase):
    """Test argument parser creation and parsing."""

    def setUp(self):
        self.parser = create_argument_parser()

    def test_parser_creation(self):
        """Test that parser is created successfully."""
        self.assertIsInstance(self.parser, argparse.ArgumentParser)

    def test_default_arguments(self):
        """Test default argument parsing."""
        args = self.parser.parse_args([])
        self.assertEqual(args.build_type, "Release")
        self.assertFalse(args.clean)
        self.assertIsNone(args.backend)
        self.assertIsNone(args.generator)
        self.assertIsNone(args.build_dir)
        self.assertIsNone(args.command)

    def test_configure_arguments(self):
        """Test configure command arguments."""
        args = self.parser.parse_args(
            [
                "--build-type",
                "Debug",
                "--clean",
                "--backend",
                "null",
                "--generator",
                "Ninja",
                "--build-dir",
                "custom_build",
            ]
        )

        self.assertEqual(args.build_type, "Debug")
        self.assertTrue(args.clean)
        self.assertEqual(args.backend, "null")
        self.assertEqual(args.generator, "Ninja")
        self.assertEqual(args.build_dir, "custom_build")

    def test_backend_choices(self):
        for backend in ["metal4", "d3d12", "null"]:
            self.assertEqual(
                self.parser.parse_args(["--backend", backend]).backend, backend
            )

    @patch("sys.stderr", new_callable=MagicMock)
    def test_removed_arguments_are_rejected(self, _mock_stderr):
        for argv in [
            ["--backend", "vulkan"],
            ["--backend", "metal3"],
            ["--validation"],
            ["--tests"],
            ["android"],
        ]:
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                self.parser.parse_args(argv)

    def test_build_command_basic(self):
        """Test basic build command parsing."""
        args = self.parser.parse_args(["build", "--target", "rojo-renderer"])
        self.assertEqual(args.command, "build")
        self.assertEqual(args.targets, ["rojo-renderer"])
        self.assertFalse(args.tests)
        self.assertFalse(args.run)

    def test_build_command_multiple_targets(self):
        """Test build command with multiple targets."""
        args = self.parser.parse_args(
            ["build", "--target", "rojo-renderer", "--target", "unit-tests"]
        )
        self.assertEqual(args.targets, ["rojo-renderer", "unit-tests"])

    def test_build_command_tests(self):
        """Test build command with tests flag."""
        args = self.parser.parse_args(["build", "--tests", "--run"])
        self.assertTrue(args.tests)
        self.assertTrue(args.run)

    def test_build_command_all(self):
        """Test build command with all target."""
        args = self.parser.parse_args(["build", "--target", "all", "--parallel", "8"])
        self.assertEqual(args.targets, ["all"])
        self.assertEqual(args.parallel, 8)

    def test_build_command_list_targets(self):
        """Test build command with list-targets flag."""
        args = self.parser.parse_args(["build", "--list-targets"])
        self.assertTrue(args.list_targets)

    def test_invalid_build_type(self):
        """Test invalid build type raises error."""
        with self.assertRaises(SystemExit):
            self.parser.parse_args(["--build-type", "Invalid"])


# Command Pattern and Error Handling Tests
class TestErrorHandling(unittest.TestCase):
    """Test error handling and result types."""

    def test_configure_error_creation(self):
        """Test ConfigureError creation and properties."""
        error = ConfigureError("Test message", exit_code=2, details="Test details")
        self.assertEqual(error.message, "Test message")
        self.assertEqual(error.exit_code, 2)
        self.assertEqual(error.details, "Test details")

    def test_specialized_errors(self):
        """Test specialized error types."""
        platform_error = PlatformError("Platform issue")
        cmake_error = CMakeError("CMake issue")
        build_error = BuildError("Build issue")
        validation_error = ValidationError("Validation issue")

        self.assertIsInstance(platform_error, ConfigureError)
        self.assertIsInstance(cmake_error, ConfigureError)
        self.assertIsInstance(build_error, ConfigureError)
        self.assertIsInstance(validation_error, ConfigureError)

    def test_result_ok(self):
        """Test successful Result creation."""
        result = Result.ok("success_value")
        self.assertTrue(result.success)
        self.assertEqual(result.value, "success_value")
        self.assertIsNone(result.error)

    def test_result_fail(self):
        """Test failed Result creation."""
        error = ConfigureError("Test error")
        result = Result.fail(error)
        self.assertFalse(result.success)
        self.assertIsNone(result.value)
        self.assertEqual(result.error, error)

    def test_result_unwrap_success(self):
        """Test unwrapping successful result."""
        result = Result.ok(42)
        value = result.unwrap()
        self.assertEqual(value, 42)

    def test_result_unwrap_failure(self):
        """Test unwrapping failed result raises error."""
        error = ConfigureError("Test error")
        result = Result.fail(error)
        with self.assertRaises(ConfigureError):
            result.unwrap()

    @patch("utils.configure.types.term")
    def test_handle_error_basic(self, mock_term):
        """Test basic error handling."""
        error = ConfigureError("Test error", exit_code=5)
        exit_code = handle_error(error)

        mock_term.error.assert_called_once_with("Test error")
        self.assertEqual(exit_code, 5)

    @patch("utils.configure.types.term")
    def test_handle_error_with_details(self, mock_term):
        """Test error handling with details."""
        error = ConfigureError("Test error", details="Additional info")
        handle_error(error)

        mock_term.error.assert_called_once_with("Test error")
        mock_term.info.assert_called_with("Details: Additional info")


class TestCommandFactory(unittest.TestCase):
    """Test CommandFactory functionality."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.source_dir = Path(self.temp_dir) / "source"
        self.build_dir = Path(self.temp_dir) / "build"
        self.source_dir.mkdir()
        self.build_dir.mkdir()

    def tearDown(self):
        import shutil

        shutil.rmtree(self.temp_dir)

    def test_create_configure_command(self):
        """Test creating configure command."""
        args = MagicMock()
        args.command = None

        result = CommandFactory.create_command(args, self.source_dir, self.build_dir)

        self.assertTrue(result.success)
        self.assertIsInstance(result.value, ConfigureCommand)

    def test_create_build_command(self):
        """Test creating build command."""
        args = MagicMock()
        args.command = "build"

        result = CommandFactory.create_command(args, self.source_dir, self.build_dir)

        self.assertTrue(result.success)
        self.assertIsInstance(result.value, BuildCommand)


class TestConfigureCommand(unittest.TestCase):
    """Test ConfigureCommand functionality."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.source_dir = Path(self.temp_dir) / "source"
        self.build_dir = Path(self.temp_dir) / "build"
        self.source_dir.mkdir()
        self.build_dir.mkdir()

        # Create CMakeLists.txt
        (self.source_dir / "CMakeLists.txt").write_text("project(TestProject)")

        # Create mock args
        self.mock_args = MagicMock()
        self.mock_args.build_type = "Release"
        self.mock_args.backend = None
        self.mock_args.generator = None
        self.mock_args.clean = False

    def tearDown(self):
        import shutil

        shutil.rmtree(self.temp_dir)

    def test_validation_success(self):
        """Test successful validation."""
        command = ConfigureCommand(self.mock_args, self.source_dir, self.build_dir)
        result = command.validate()

        self.assertTrue(result.success)

    def test_validation_no_source_dir(self):
        """Test validation with missing source directory."""
        non_existent_dir = Path(self.temp_dir) / "nonexistent"
        command = ConfigureCommand(self.mock_args, non_existent_dir, self.build_dir)
        result = command.validate()

        self.assertFalse(result.success)
        self.assertIsInstance(result.error, ValidationError)
        self.assertIn("Source directory not found", result.error.message)

    def test_validation_no_cmake_file(self):
        """Test validation with missing CMakeLists.txt."""
        (self.source_dir / "CMakeLists.txt").unlink()
        command = ConfigureCommand(self.mock_args, self.source_dir, self.build_dir)
        result = command.validate()

        self.assertFalse(result.success)
        self.assertIsInstance(result.error, ValidationError)
        self.assertIn("CMakeLists.txt not found", result.error.message)

    def test_validation_invalid_build_type(self):
        """Test validation with invalid build type."""
        self.mock_args.build_type = "Invalid"
        command = ConfigureCommand(self.mock_args, self.source_dir, self.build_dir)
        result = command.validate()

        self.assertFalse(result.success)
        self.assertIsInstance(result.error, ValidationError)
        self.assertIn("Invalid build type", result.error.message)

    @patch("configure.get_platform_config")
    @patch("configure.run_cmake")
    @patch("configure.print_success_instructions")
    def test_execute_success(
        self, mock_print_success, mock_run_cmake, mock_get_platform_config
    ):
        """Test successful command execution."""
        mock_config = MagicMock()
        mock_config.configure.return_value = True
        mock_config.cmake_args = ["-G", "Ninja"]
        mock_config.env_vars = {}
        mock_get_platform_config.return_value = mock_config
        mock_run_cmake.return_value = True

        command = ConfigureCommand(self.mock_args, self.source_dir, self.build_dir)
        result = command.execute()

        self.assertTrue(result.success)
        self.assertEqual(result.value, 0)


class TestBuildCommand(unittest.TestCase):
    """Test BuildCommand functionality."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.source_dir = Path(self.temp_dir) / "source"
        self.build_dir = Path(self.temp_dir) / "build"
        self.source_dir.mkdir()
        self.build_dir.mkdir()

        # Create mock args
        self.mock_args = MagicMock()
        self.mock_args.targets = None
        self.mock_args.tests = False
        self.mock_args.list_targets = False
        self.mock_args.run = False
        self.mock_args.parallel = None
        self.mock_args.clean = False

    def tearDown(self):
        import shutil

        shutil.rmtree(self.temp_dir)

    def test_validation_conflicting_options(self):
        """Test validation with conflicting target options."""
        self.mock_args.targets = ["rojo-renderer"]
        self.mock_args.tests = True

        command = BuildCommand(self.mock_args, self.source_dir, self.build_dir)
        result = command.validate()

        self.assertFalse(result.success)
        self.assertIsInstance(result.error, ValidationError)
        self.assertIn("Only one target selection option", result.error.message)

    def test_validation_no_targets(self):
        """Test validation with no targets specified."""
        command = BuildCommand(self.mock_args, self.source_dir, self.build_dir)
        result = command.validate()

        self.assertFalse(result.success)
        self.assertIsInstance(result.error, ValidationError)
        self.assertIn("No targets specified", result.error.message)

    def test_validation_run_multiple_targets(self):
        """Test validation with run flag and multiple targets."""
        self.mock_args.targets = ["rojo-renderer", "unit-tests"]
        self.mock_args.run = True

        command = BuildCommand(self.mock_args, self.source_dir, self.build_dir)
        result = command.validate()

        self.assertFalse(result.success)
        self.assertIsInstance(result.error, ValidationError)
        self.assertIn(
            "--run can only be used with a single target", result.error.message
        )

    def test_validation_run_tests(self):
        """--tests --run runs every test program."""
        self.mock_args.tests = True
        self.mock_args.run = True

        command = BuildCommand(self.mock_args, self.source_dir, self.build_dir)

        self.assertTrue(command.validate().success)

    @patch("configure.build_targets", return_value=True)
    @patch("configure.run_executable")
    def test_run_tests_runs_every_program_and_reports_a_failure(
        self, mock_run, _mock_build
    ):
        self.mock_args.tests = True
        self.mock_args.run = True
        mock_run.side_effect = [True, False, True]
        targets = ["unit-tests", "perf-tests", "rojo-tests"]

        command = BuildCommand(self.mock_args, self.source_dir, self.build_dir)
        result = command._build_and_run_targets(targets)

        self.assertEqual([c.args[1] for c in mock_run.call_args_list], targets)
        self.assertFalse(result.success)
        self.assertIn("perf-tests", result.error.message)

    def test_validation_run_all_targets(self):
        """all stands for several programs."""
        self.mock_args.targets = ["all"]
        self.mock_args.run = True

        command = BuildCommand(self.mock_args, self.source_dir, self.build_dir)
        result = command.validate()

        self.assertFalse(result.success)
        self.assertIn(
            "--run can only be used with a single target", result.error.message
        )

    @patch("configure.auto_configure")
    @patch("sys.argv", ["configure.py", "build", "--list-targets"])
    def test_list_targets_needs_no_build_folder(self, mock_configure):
        with patch(
            "configure.find_existing_build_dirs",
            return_value=[Path("build/one-Debug"), Path("build/two-Release")],
        ):
            self.assertEqual(main(), 0)
        with patch("configure.find_existing_build_dirs", return_value=[]):
            self.assertEqual(main(), 0)
        mock_configure.assert_not_called()

    @patch("configure.auto_configure", return_value=True)
    def test_auto_configuration_uses_the_build_type(self, mock_auto_configure):
        for given, expected in [("Release", "Release"), (None, "Debug")]:
            with self.subTest(given=given):
                self.mock_args.build_type = given
                command = BuildCommand(self.mock_args, self.source_dir, self.build_dir)

                command._handle_auto_configuration()

                self.assertEqual(mock_auto_configure.call_args.args[2], expected)

    def test_determine_targets_all(self):
        """Test determining targets with 'all' target."""
        self.mock_args.targets = ["all"]

        with patch("configure.discover_cmake_targets") as mock_discover_targets:
            mock_discover_targets.return_value = [
                "rojo-renderer",
                "unit-tests",
                "perf-tests",
            ]

            command = BuildCommand(self.mock_args, self.source_dir, self.build_dir)
            result = command._determine_targets()

            self.assertTrue(result.success)
            # The result should match what discover_cmake_targets returns
            self.assertEqual(result.value, ["rojo-renderer", "unit-tests", "perf-tests"])
            mock_discover_targets.assert_called_once_with(self.source_dir)

    def test_determine_targets_tests(self):
        """Test determining targets with --tests flag."""
        self.mock_args.tests = True

        command = BuildCommand(self.mock_args, self.source_dir, self.build_dir)
        result = command._determine_targets()

        self.assertTrue(result.success)
        self.assertEqual(result.value, ["unit-tests", "perf-tests", "rojo-tests"])

    def test_determine_targets_specific(self):
        """Test determining specific targets."""
        self.mock_args.targets = ["rojo-renderer", "unit-tests"]

        command = BuildCommand(self.mock_args, self.source_dir, self.build_dir)
        result = command._determine_targets()

        self.assertTrue(result.success)
        self.assertEqual(result.value, ["rojo-renderer", "unit-tests"])

    def test_determine_targets_all_with_warning(self):
        """Test determining targets with 'all' plus other targets (shows warning)."""
        self.mock_args.targets = ["all", "rojo-renderer", "other"]

        with patch("configure.discover_cmake_targets") as mock_discover_targets:
            mock_discover_targets.return_value = ["rojo-renderer", "unit-tests"]
            with patch("configure.term.warn") as mock_warn:
                command = BuildCommand(self.mock_args, self.source_dir, self.build_dir)
                result = command._determine_targets()

                self.assertTrue(result.success)
                self.assertEqual(result.value, ["rojo-renderer", "unit-tests"])
                mock_warn.assert_called_once_with(
                    "When using 'all' target, other targets are ignored."
                )

    def test_determine_targets_improved_error_message(self):
        """Test improved error message when no targets specified."""
        command = BuildCommand(self.mock_args, self.source_dir, self.build_dir)
        result = command._determine_targets()

        self.assertFalse(result.success)
        self.assertIsInstance(result.error, ValidationError)
        self.assertIn(
            "No targets specified. Use '--target <name>', '--target all', or '--tests'",
            result.error.message,
        )


class TestOutputFiltering(unittest.TestCase):
    """Test output filtering functionality."""

    def test_output_config_patterns(self):
        """Test the patterns of the output levels."""
        self.assertIn("error", ErrorOnlyStrategy.ERROR_PATTERNS)
        self.assertIn("failed", ErrorOnlyStrategy.ERROR_PATTERNS)
        self.assertIn("warning", WarningLevelStrategy.WARNING_PATTERNS)
        self.assertIn("warn", WarningLevelStrategy.WARNING_PATTERNS)

    def test_filter_build_output_with_errors(self):
        """Test filtering build output with error patterns."""
        stdout = """
Building target rojo-renderer
This is an error message
This is a regular line
Another failed operation occurred
Warning: deprecated function
This is another regular line
"""
        stderr = "Critical stderr message"

        filtered_stdout, filtered_stderr = filter_build_output(stdout, stderr)

        self.assertIn("error message", filtered_stdout)
        self.assertIn("failed operation", filtered_stdout)
        self.assertIn("Warning: deprecated", filtered_stdout)
        self.assertNotIn("regular line", filtered_stdout)
        self.assertEqual(filtered_stderr, stderr)  # stderr should be preserved

    def test_filter_build_output_empty(self):
        """Test filtering with empty input."""
        filtered_stdout, filtered_stderr = filter_build_output("", "")
        self.assertEqual(filtered_stdout, "")
        self.assertEqual(filtered_stderr, "")

    def test_filter_build_output_no_matches(self):
        """Test filtering with no matching patterns."""
        stdout = "Just some regular build output\nNothing special here"
        stderr = "Some stderr"

        filtered_stdout, filtered_stderr = filter_build_output(stdout, stderr)

        self.assertEqual(filtered_stdout, "")
        self.assertEqual(filtered_stderr, stderr)

    def test_filter_build_output_line_limit(self):
        """Test output line limiting."""
        # Create output with more lines than the limit
        original_limit = BuildConstants.MAX_OUTPUT_LINES
        BuildConstants.MAX_OUTPUT_LINES = 3
        try:
            stdout = "\n".join([f"error line {i}" for i in range(10)])

            filtered_stdout, _ = filter_build_output(stdout, "")

            lines = filtered_stdout.splitlines()
            self.assertEqual(len(lines), 4)  # 3 lines + truncation message
            self.assertIn("output truncated", lines[-1])
        finally:
            BuildConstants.MAX_OUTPUT_LINES = original_limit


class TestTargetDiscovery(unittest.TestCase):
    """Test target discovery functionality."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.source_dir = Path(self.temp_dir) / "source"
        self.build_dir = Path(self.temp_dir) / "build"
        self.source_dir.mkdir()
        self.build_dir.mkdir()

    def tearDown(self):
        import shutil

        shutil.rmtree(self.temp_dir)

    def write_cmake(self, folder: str, content: str) -> None:
        path = self.source_dir / folder
        path.mkdir(parents=True, exist_ok=True)
        (path / "CMakeLists.txt").write_text(content)

    @patch("subprocess.run")
    def test_discover_cmake_targets_does_not_query_the_build_system(self, mock_run):
        """The list is the same before and after configuring, with any generator."""
        self.write_cmake("examples/one", "add_executable(rojo-renderer\n    main.cpp)")

        targets = discover_cmake_targets(self.source_dir)

        self.assertEqual(targets, ["rojo-renderer"])
        mock_run.assert_not_called()

    def test_discover_cmake_targets_in_the_order_of_the_folders(self):
        self.write_cmake("examples/two", "add_executable(second main.cpp)")
        self.write_cmake("examples/one", "add_executable(first main.cpp)")

        self.assertEqual(discover_cmake_targets(self.source_dir), ["first", "second"])

    def test_discover_cmake_targets_leaves_out_libraries(self):
        """Programs are found without a build directory, libraries are left out."""
        self.write_cmake(
            "examples/one",
            """
project(TestProject)
add_executable(my_app main.cpp)
add_library(my_lib STATIC src/lib.cpp)
""",
        )

        targets = discover_cmake_targets(self.source_dir)

        self.assertEqual(targets, ["my_app"])

    def test_discover_cmake_targets_fallback_to_defaults(self):
        """Test target discovery fallback to default targets."""
        # No CMakeLists.txt files, no cmake help - should use fallback
        targets = discover_cmake_targets(self.source_dir)

        # Should contain fallback targets
        expected_fallbacks = ["rojo-renderer", "unit-tests", "perf-tests", "rojo-tests"]
        for target in expected_fallbacks:
            self.assertIn(target, targets)

    def test_discover_cmake_targets_skips_other_folders(self):
        """Only examples/ is read: not dependencies and not build folders."""
        self.write_cmake("examples/one", "add_executable(main_target main.cpp)")
        for folder in [
            "third-party/some-lib",
            "rojo-rhi/Templates/Starter",
            "build/_deps/fetched",
        ]:
            self.write_cmake(folder, "add_executable(other_target main.cpp)")

        targets = discover_cmake_targets(self.source_dir)

        self.assertEqual(targets, ["main_target"])

    def test_discover_build_targets_backward_compatibility(self):
        """Test that discover_build_targets still works for backward compatibility."""
        # This should call discover_cmake_targets internally
        with patch("utils.configure.cmake_core.discover_cmake_targets") as mock_discover:
            mock_discover.return_value = ["test_target"]

            targets = discover_build_targets(self.build_dir)

            self.assertEqual(targets, ["test_target"])
            # Should infer source directory from build directory
            expected_source = (
                self.build_dir.parent
                if self.build_dir.name == "build"
                else self.build_dir
            )
            mock_discover.assert_called_once_with(expected_source)


if __name__ == "__main__":
    unittest.main()
