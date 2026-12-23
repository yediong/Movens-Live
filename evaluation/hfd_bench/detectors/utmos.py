"""Official UTMOSv2 inference, with strictly offline initialization."""

from pathlib import Path
import sys
import random
import numpy as np
from ..io import sha256, read_json, write_json

SOURCE_COMMIT = "cc2700db57bb83ee13dc31ebe1b868c254e15d09"


class UTMOSv2:
    def __init__(self, root=None, device="cpu"):
        from unittest.mock import patch
        import timm
        from transformers import AutoFeatureExtractor, AutoModel

        self.root = Path(root or Path(__file__).resolve().parents[2])
        self.device = device
        source = self.root / "vendor/UTMOSv2" / ("UTMOSv2-" + SOURCE_COMMIT)
        checkpoint = self.root / "vendor/models/UTMOSv2/fold0_s42_best_model.pth"
        ssl = self.root / "vendor/models/wav2vec2-base"
        if not checkpoint.is_file() or not ssl.is_dir():
            raise FileNotFoundError("Pinned UTMOSv2 / SSL artifacts absent")
        sys.path.insert(0, str(source))
        import utmosv2

        old_timm = timm.create_model
        old_extractor = AutoFeatureExtractor.from_pretrained
        old_model = AutoModel.from_pretrained

        def init_backbone(*a, **kw):

            kw["pretrained"] = False
            return old_timm(*a, **kw)

        def local_extractor(name, *a, **kw):
            if name != "facebook/wav2vec2-base":
                raise ValueError("Unexpected SSL extractor")
            return old_extractor(str(ssl), *a, local_files_only=True, **kw)

        def local_model(name, *a, **kw):
            if name != "facebook/wav2vec2-base":
                raise ValueError("Unexpected SSL model")
            return old_model(str(ssl), *a, local_files_only=True, **kw)

        with (
            patch.object(timm, "create_model", init_backbone),
            patch.object(AutoFeatureExtractor, "from_pretrained", local_extractor),
            patch.object(AutoModel, "from_pretrained", local_model),
        ):
            self.model = utmosv2.create_model(
                pretrained=True,
                config="fusion_stage3",
                fold=0,
                seed=42,
                checkpoint_path=str(checkpoint),
                device=device,
            )
        self.model.eval()
        self.identity = dict(
            version=SOURCE_COMMIT,
            checkpoint_sha256=sha256(checkpoint),
            config="fusion_stage3",
            fold=0,
            seed=42,
            sample_rate=16000,
            predict_dataset="sarulab",
            num_repetitions=1,
            remove_silent_section=True,
            full_checkpoint_strict_load=True,
            offline_architecture_initialization=True,
            protocol="official predict defaults; deterministic seed 42 per audio",
            timm_version=timm.__version__,
        )

    def score(self, path):
        import torch

        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        with torch.inference_mode():
            value = float(
                self.model.predict(
                    input_path=str(path),
                    device=self.device,
                    num_workers=0,
                    batch_size=16,
                    num_repetitions=1,
                    remove_silent_section=True,
                    predict_dataset="sarulab",
                    verbose=False,
                )
            )
        if not np.isfinite(value):
            raise ValueError("Non-finite official UTMOSv2 prediction")
        return dict(value=value, audio_sha256=sha256(path), **self.identity)


def score_run(config, args):
    backend = UTMOSv2(device=args.device)
    run = Path(args.run)
    done = 0
    failed = []
    for folder in sorted((run / "sessions").glob("*")):
        p = folder / "detections.json"
        if not p.is_file():
            continue
        data = read_json(p)
        for s in data.get("speech_segments", []):
            if not s.get("complete") or not s.get("audio_present"):
                continue
            previous = s.get("utmosv2")
            if (
                previous
                and previous.get("audio_sha256") == sha256(s["audio_path"])
                and previous.get("checkpoint_sha256") == backend.identity["checkpoint_sha256"]
            ):
                done += 1
                continue
            try:
                s["utmosv2"] = backend.score(s["audio_path"])
                done += 1
            except Exception as e:
                s["utmosv2_na_reason"] = type(e).__name() + ":" + str(e)
                failed.append(dict(utterance_id=s["utterance_id"], reason=s["utmosv2_na_reason"]))
            write_json(p, data)
        write_json(
            run / "utmos_status.json",
            dict(state="running", scored=done, failed=failed, scorer=backend.identity),
        )
    status = dict(
        state="complete" if not failed else "partial",
        scored=done,
        failed=failed,
        scorer=backend.identity,
    )
    write_json(run / "utmos_status.json", status)
    return status
