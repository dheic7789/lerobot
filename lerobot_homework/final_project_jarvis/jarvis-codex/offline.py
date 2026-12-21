"""Offline course demo with synthetic fixtures only."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from jarvis_app import check_piece_plane as pieces, check_plane_smoke as piano
from jarvis_app.fixed_round import SONGS
from jarvis_app.stage.sound import render

if __name__ == "__main__":
    for score in SONGS.values():
        if not render(score).startswith(b"RIFF"):
            raise RuntimeError("Audio rendering failed")
    loader = unittest.TestLoader()
    loader.testNamePatterns = ["*partial_piano*", "*side_piano*", "*ending_selection*",
                               "*cli_dry_run_piece_modes*", "*voice_roles_and_rejection*"]
    suite = unittest.TestSuite(loader.loadTestsFromModule(m) for m in (pieces, piano))
    with tempfile.TemporaryDirectory() as tmp:
        # Synthetic bounds for in-memory robot tests only. Never install as calibration.
        fixture = Path(tmp) / "mock.json"
        fixture.write_text(json.dumps({i: dict(min_step=0, max_step=1023)
                                       for i in range(1, 7)}), encoding="utf8")
        with patch.object(pieces, "DEFAULT_RANGES", fixture), \
             patch.object(piano, "DEFAULT_RANGES", fixture), \
             patch.object(pieces.pt, "DEFAULT_RANGES", fixture):
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            if result.testsRun < 5 or not result.wasSuccessful():
                raise SystemExit(1)
