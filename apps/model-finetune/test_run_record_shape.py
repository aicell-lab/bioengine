"""What a shared run record contains is tied to ``RUN_RECORD_VERSION``.

Shared copies of a finished run are only replaced by a copy that ranks higher, and a
finished run never gets a newer time. So a change to the content reaches them only
through the version. This pins the content per version.
"""

from __future__ import annotations

import hashlib
import json

import training

#: version -> digest of the record built below, from version 2 on: version 1 is older
#: than this test and was never pinned. When this test fails: raise
#: ``training.RUN_RECORD_VERSION`` and ADD an entry. Editing the entry of a version
#: that has been released leaves every record already shared as it is.
CONTENT = {2: "6a4a550d756284ae"}

#: Fields that came later and that no run of an older app has, so no shared record is
#: wrong without them and the version stays.
ONLY_ON_NEW_RUNS = {"seed", "method"}


def test_a_changed_record_comes_with_a_new_version(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "session_dir", lambda sid: tmp_path / sid)
    sid = "2026-01-02-030405-abcdef01"
    (tmp_path / sid).mkdir()
    url = "https://data.example/a.tif?X-Amz-Signature=secret"
    # Every field a record may show, and one it may not.
    assert ONLY_ON_NEW_RUNS < set(training.RUN_CONFIG_FIELDS)
    params = {
        name: f"value of {name}"
        for name in training.RUN_CONFIG_FIELDS
        if name not in ONLY_ON_NEW_RUNS
    }
    params.update(train_images=[url], not_a_known_field="must not appear")
    (tmp_path / sid / "training_params.json").write_text(json.dumps(params))
    # The status goes into the record as the trainers write it, so this is where
    # something private would be found and taken out later: names, paths, errors.
    status = {
        "status": "FAILED",
        "updated_at": 1.0,
        "session_id": sid,
        "model_type": "cpsam",
        "backend": "cellpose",
        "owner": "github|1",
        "owner_anonymous": False,
        "dataset_id": "workspace/some-dataset",
        "message": "failed",
        "error": "ValueError: could not read /home/user/data/a.tif",
        "traceback": 'File "/home/user/app/training.py", line 1',
        "checkpoint_path": "/home/user/sessions/best.pt",
        "epochs": [{"epoch": 0, "train_loss": 0.4}],
        "source": url,
        "mirror": "https://user:password@data.example/b.tif",
        "detail": f"Client error '403 Forbidden' for url '{url}'",
    }

    record = training.run_record(sid, status)

    assert "secret" not in json.dumps(record)
    assert "password" not in json.dumps(record)
    record.pop("record_version")
    text = json.dumps(record, sort_keys=True)
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    assert CONTENT.get(training.RUN_RECORD_VERSION) == digest, (
        "what a run record contains has changed. Raise RUN_RECORD_VERSION in "
        f"training.py and add {digest!r} for it to CONTENT. The record is now: {text}"
    )
