"""Named setups, and the stamp that stops traces being scored against the wrong state.

The refusal is the point. An analysis run beside a live campaign once scored
against a patched header and reported 1/6 everywhere; a later target replacement
left older captures being compared to the wrong network. Both looked plausible.
"""
import pytest
import yaml

from siphon.core import provenance as prov
from siphon.core.provenance import Stamp, StaleData


def _stamp(**over):
    base = dict(setup="mnist", device="husky", target="husky_mnist", stage="attack",
                firmware="abc123", samples=29200, traces=1000)
    base.update(over)
    return Stamp(**base)


def test_stamp_round_trips(tmp_path):
    written = _stamp()
    written.write(tmp_path)
    back = Stamp.read(tmp_path)
    assert back.target == "husky_mnist" and back.firmware == "abc123"
    assert back.toolchain and back.host and back.captured


def test_unstamped_data_is_a_mismatch(tmp_path):
    assert Stamp.read(tmp_path) is None
    with pytest.raises(StaleData, match="predate provenance"):
        prov.require_match(tmp_path, _stamp())


def test_matching_stamp_passes(tmp_path):
    _stamp().write(tmp_path)
    assert prov.require_match(tmp_path, _stamp()) == []


def test_different_firmware_is_refused_and_named(tmp_path):
    _stamp(firmware="OLD").write(tmp_path)
    with pytest.raises(StaleData) as exc:
        prov.require_match(tmp_path, _stamp(firmware="NEW"))
    assert "firmware" in str(exc.value) and "OLD" in str(exc.value)


def test_force_allows_a_deliberate_mismatch(tmp_path):
    """Cross-model transfer is a real experiment; it just has to be explicit."""
    _stamp(firmware="OLD").write(tmp_path)
    issues = prov.require_match(tmp_path, _stamp(firmware="NEW"), force=True)
    assert len(issues) == 1


def test_capture_time_and_knobs_do_not_trigger_a_refusal(tmp_path):
    _stamp(traces=100, captured="2020-01-01T00:00:00+00:00").write(tmp_path)
    assert prov.require_match(tmp_path, _stamp(traces=999)) == []


def test_digest_follows_the_parameter_file(tmp_path):
    a, b = tmp_path / "a.h", tmp_path / "b.h"
    a.write_text("weights = {1,2,3}")
    b.write_text("weights = {1,2,4}")
    assert prov.digest(a) != prov.digest(b)
    assert prov.digest(a) == prov.digest(a)


def test_setup_saves_loads_and_activates(tmp_path, monkeypatch):
    from siphon import setup as setup_mod
    monkeypatch.setattr(setup_mod, "SETUPS", tmp_path)
    monkeypatch.setattr(setup_mod, "ACTIVE", tmp_path / ".active")

    one = setup_mod.Setup(name="one", device="husky", target="husky_mnist",
                          method="templates-sum")
    two = setup_mod.Setup(name="two", device="husky", target="husky_mnist",
                          method="templates-product")
    one.save(); two.save()
    assert setup_mod.available() == ["one", "two"]
    assert setup_mod.active_name() == "two"
    assert setup_mod.use("one").method == "templates-sum"
    assert setup_mod.Setup.active().name == "one"
    with pytest.raises(FileNotFoundError, match="no setup named"):
        setup_mod.Setup.load("three")


def test_setup_builds_the_three_layers_it_names(tmp_path, monkeypatch):
    from siphon import setup as setup_mod
    monkeypatch.setattr(setup_mod, "SETUPS", tmp_path)
    monkeypatch.setattr(setup_mod, "ACTIVE", tmp_path / ".active")
    s = setup_mod.Setup(name="m", device="husky", target="husky_mnist",
                        method="templates-sum")
    device, target, method = s.build()
    assert device.name == "husky" and target.name == "husky_mnist"
    assert method.rest_mode == "sum" and method.section == "4.3.2.3"


def test_the_committed_mnist_setup_is_valid():
    """The setup used on the board must stay loadable and resolvable."""
    from siphon.setup import Setup
    s = Setup.load("mnist")
    assert (s.device, s.target, s.method) == ("husky", "husky_mnist", "templates-sum")
    s.build()
