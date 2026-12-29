"""The licence in an exported Cellpose package follows the weights it was trained from.

Cellpose-DINO is derived from DINOv3, whose licence has to travel with every copy. Every
package said BSD-3-Clause only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import export_worker_cellpose as ewc
import trainers

HERE = Path(ewc.__file__).parent


def test_a_model_from_Cellpose_SAM_keeps_the_name(tmp_path):
    assert ewc._license_files("cpsam", tmp_path) == []
    assert list(tmp_path.iterdir()) == []
    text = ewc._doc("m", "s", 30.0, "cpsam")
    assert "BSD-3-Clause" in text and "DINO" not in text


@pytest.mark.parametrize("model_type", ["cpdino", "cpdino-vitb"])
def test_a_model_from_Cellpose_DINO_carries_both_texts(tmp_path, model_type):
    assert ewc._license_files(model_type, tmp_path) == [{"source": "LICENSE.txt"}]
    text = (tmp_path / "LICENSE.txt").read_text()
    assert "Redistribution and use in source and binary forms" in text
    assert "you shall provide a copy of this Agreement" in text
    doc = ewc._doc("m", "s", 30.0, model_type)
    assert "DINOv3 License" in doc and "Cellpose-SAM" not in doc


def test_every_model_type_is_thought_of():
    """A new one fails here, and whoever adds it looks where its weights come from."""
    sam = {"cpsam"}
    assert set(trainers.CELLPOSE.model_types) == sam | set(ewc.DINO_MODEL_TYPES)


def test_the_package_states_what_was_found():
    source = Path(ewc.__file__).read_text()
    assert "license_files = _license_files(model_type, pkg_dir)" in source
    assert 'rdf["attachments"] = license_files' in source
    assert "_doc(name, session_id, diam_mean, model_type, grayscale)" in source
