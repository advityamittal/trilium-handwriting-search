"""`--device auto` (devicecheck.resolve_device) with a stand-in for PyTorch, so these run without it installed
(CI doesn't install PyTorch). The tests with the real PyTorch are in test_devicecheck.py."""
from types import SimpleNamespace

from trilium_hwr import devicecheck


def torch_with(available):
    return SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: available)))


def mac(release):
    return lambda: (release, ("", "", ""), "arm64")


def test_auto_picks_mps_only_when_available():
    linux = lambda: "Linux"  # noqa: E731
    assert devicecheck.resolve_device(torch_with(True), "auto", system=linux) == "mps"
    assert devicecheck.resolve_device(torch_with(False), "auto", system=linux) == "cpu"
    assert devicecheck.resolve_device(torch_with(True), "cpu") == "cpu"


def test_auto_uses_the_cpu_on_macos_below_15():
    """v0.46.2: torch 2.15's MPS said "available" on macOS 14.6 and crashed on the first step (2026-12-13);
    `run` with the default --device auto picked it anyway and stopped at device-check."""
    mps = torch_with(True)
    darwin = lambda: "Darwin"  # noqa: E731
    assert devicecheck.resolve_device(mps, "auto", system=darwin, mac_ver=mac("14.6")) == "cpu"
    assert devicecheck.resolve_device(mps, "auto", system=darwin, mac_ver=mac("")) == "cpu"     # unknown: careful
    assert devicecheck.resolve_device(mps, "auto", system=darwin, mac_ver=mac("15.1")) == "mps"
    assert devicecheck.resolve_device(mps, "auto", system=darwin, mac_ver=mac("26.0")) == "mps"
    assert devicecheck.resolve_device(mps, "mps", system=darwin, mac_ver=mac("14.6")) == "mps"  # asked for: as given
