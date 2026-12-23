"""The shared-asset loader must execute only the pinned normalization function."""

import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfd_bench.metrics import seed_text


class SharedSeedSource(unittest.TestCase):
    def test_configured_source_is_used_without_importing_ASR_or_top_level_code(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            p = root / "vendor/seed-tts-eval" / ("seed-tts-eval-" + seed_text.COMMIT) / "run_wer.py"
            p.parent.mkdir(parents=True)
            text = "raise RuntimeError('The ASR module must never be imported')\ndef process_one(hyp, ref):\n    return hyp, ref\n"
            p.write_text(text)
            with patch.dict(os.environ, HFD_METRIC_ASSETS_ROOT=str(root)):
                seed_text.source.cache_clear()
                code, checksum = seed_text.source()
                namespace = {}
                exec(code, namespace)
                self.assertEqual(
                    namespace["process_one"]("actual", "intended"), ("actual", "intended")
                )
                self.assertEqual(checksum, hashlib.sha256(text.encode()).hexdigest())
            seed_text.source.cache_clear()


if __name__ == "__main__":
    unittest.main()
