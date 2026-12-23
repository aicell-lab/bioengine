"""What a shared run record contains is tied to ``RUN_RECORD_VERSION``.

Shared copies of a finished run are only replaced by a copy that ranks higher, and a
finished run never gets a newer time. So a change to the content reaches them only
through the version. This pins the content per version.
"""

from __future__ import annotations

import hashlib
import json

import training

#: version -> digest of the record built below. When this test fails: raise
#: ``training.RUN_RECORD_VERSION`` and ADD an entry. Editing the entry of a version
#: that has been released leaves every record already shared as it is.
CONTENT = {1: "b33bcd38e5d31b3b"}


def test_a_changed_record_comes_with_a_new_version(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "session_dir", lambda sid: tmp_path / sid)
    sid = "2026-01-02-030405-abcdef01"
    (tmp_path / sid).mkdir()
    url = "https://data.example/a.tif?X-Amz-Signature=secret"
    # Every field a record may show, and one it may not.
    params = {name: f"value of {name}" for name in training.RUN_CONFIG_FIELDS}
    params.update(train_images=[url], not_a_known_field="must not appear")
    (tmp_path / sid / "training_params.json").write_text(json.dumps(params))
    status = {"status": "COMPLETED", "updated_at": 1.0, "owner": "o", "source": url}

    record = training.run_record(sid, status)

    assert "secret" not in json.dumps(record)
    record.pop("record_version")
    text = json.dumps(record, sort_keys=True)
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    assert CONTENT.get(training.RUN_RECORD_VERSION) == digest, (
        "what a run record contains has changed. Raise RUN_RECORD_VERSION in "
        f"training.py and add {digest!r} for it to CONTENT. The record is now: {text}"
    )
