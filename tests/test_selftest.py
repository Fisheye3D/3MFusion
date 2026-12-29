"""The check that every packaged build has to pass."""
import pytest
from threemfusion.selftest import run


def test_self_test_splits_and_reassembles(tmp_path):
    f = tmp_path / "report.txt"
    code = run([str(f)])
    text = f.read_text("utf-8")
    assert code == 0 and text.rstrip().endswith("PASS"), text
    assert "reassembly: " in text and "0 collisions, 1 free way in" in text


@pytest.mark.gui
def test_window_test_of_the_packaged_app(qtbot, tmp_path, monkeypatch):
    """The packaged app presses its own buttons. Here the same runs from the sources."""
    from assembly_models import pegged, scatter
    from fixtures import PALETTE, painted_sphere
    from PySide6.QtWidgets import QMessageBox

    from threemfusion.app.main import main
    from threemfusion.io.write import write_3mf
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    write_3mf(scatter(pegged())[0], PALETTE, tmp_path / "a.3mf")
    write_3mf([painted_sphere(3)], PALETTE, tmp_path / "b.3mf")
    code = main(["app", "--window-test", str(tmp_path / "out"), str(tmp_path / "a.3mf"), str(tmp_path / "b.3mf")])
    text = (tmp_path / "out" / "report.txt").read_text("utf-8")
    assert code == 0 and text.strip().endswith("PASS"), text
    assert len(list((tmp_path / "out").glob("*.png"))) == 5
