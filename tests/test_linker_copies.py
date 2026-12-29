"""The linker of the two tracking apps is one file in two places.

An app is uploaded with its own folder only, so apps/cell-tracker and
apps/trackmate-tracker each hold a copy of tracking.py. Both must give the same tracks
for the same masks. Change both copies together; if they are meant to differ one day,
delete this test and say why.
"""

from pathlib import Path

APPS = Path(__file__).resolve().parents[1] / "apps"


def test_both_apps_hold_the_same_linker():
    copies = [
        (APPS / app / "tracking.py").read_bytes()
        for app in ("cell-tracker", "trackmate-tracker")
    ]
    assert all(b"class TrackingSession" in c for c in copies)
    assert copies[0] == copies[1], (
        "apps/cell-tracker/tracking.py and apps/trackmate-tracker/tracking.py differ; "
        "make the same change in both"
    )
