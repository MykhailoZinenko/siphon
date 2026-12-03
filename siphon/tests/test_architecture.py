"""The invariant the thesis claim rests on: core/ does not know about hardware.

The claim is that porting from (CW-Lite, STM32F3, 10->6->1) to (Husky, SAM4S,
784->1) needed new code only under devices/ and targets/, with nothing changed
under core/. That is only meaningful if the dependency actually runs one way, so
it is asserted here rather than hoped for.
"""
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "siphon"
CORE = SRC / "core"


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            # resolve "from ..devices.base import x" relative to this file
            if node.level:
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                rel = base.relative_to(SRC).as_posix().replace("/", ".")
                prefix = f"{rel}." if rel != "." else ""
                names.add(f"{prefix}{node.module}" if node.module else prefix.rstrip("."))
            else:
                names.add(node.module or "")
    return names


@pytest.mark.parametrize("path", sorted(CORE.rglob("*.py")), ids=lambda p: p.name)
def test_core_never_imports_a_device_or_target(path: Path):
    for name in _imported_modules(path):
        assert not name.startswith(("devices", "targets", "siphon.devices", "siphon.targets")), \
            f"{path.relative_to(SRC)} imports {name}: core/ must stay hardware-agnostic"


def test_core_never_imports_chipwhisperer():
    for path in CORE.rglob("*.py"):
        assert "chipwhisperer" not in path.read_text(), \
            f"{path.name} mentions chipwhisperer; analysis must run with no hardware"


def test_every_layer_is_discoverable_by_name():
    from siphon.core.methods import methods
    from siphon.devices import devices
    from siphon.targets import targets
    for registry, expected in ((devices, "husky"), (targets, "husky_mnist"),
                               (methods, "templates-sum")):
        assert expected in registry
        assert registry.summaries()[expected]          # every entry describes itself


def test_the_two_template_variants_differ_only_in_the_offset():
    from siphon.core.methods import methods
    product, summed = methods.get("templates-product"), methods.get("templates-sum")
    assert product.section == summed.section == "4.3.2.3"
    assert not product.needs_leakage_model and not summed.needs_leakage_model
    assert product.rest_mode == "product" and summed.rest_mode == "sum"
