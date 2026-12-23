"""Direct reuse of Seed-TTS-eval process_one; jiwer API compatibility only.
ASR is provided separately. No models are imported/downloaded by this loader.
"""

from pathlib import Path
from functools import lru_cache
import ast
import os
import string
from ..io import sha256

COMMIT = "752f4297f090c46bb1a55a1f7439e5944ddefe8d"


@lru_cache(maxsize=1)
def source():
    root = Path(os.environ.get("HFD_METRIC_ASSETS_ROOT", Path(__file__).resolve().parents[2]))
    p = root / "vendor/seed-tts-eval" / ("seed-tts-eval-" + COMMIT) / "run_wer.py"
    tree = ast.parse(p.read_text())
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "process_one"
    )
    code = compile(
        ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(p), "exec"
    )
    return code, sha256(p)


def edits(reference, hypothesis, language):
    import jiwer
    import zhconv
    from zhon.hanzi import punctuation

    if language not in ("zh", "en"):
        raise ValueError("Supported rendering languages: zh/en")
    observed = {}

    def compute_measures(truth, hypo):
        r = jiwer.process_words(truth, hypo)
        result = dict(
            wer=r.wer,
            hits=r.hits,
            substitutions=r.substitutions,
            deletions=r.deletions,
            insertions=r.insertions,
        )
        observed.update(result)
        return result

    code, checksum = source()
    namespace = dict(
        punctuation_all=punctuation + string.punctuation,
        lang=language,
        compute_measures=compute_measures,
    )
    exec(code, namespace)
    hyp = zhconv.convert(hypothesis, "zh-cn") if language == "zh" else hypothesis
    namespace["process_one"](hyp, reference)
    n = observed["hits"] + observed["substitutions"] + observed["deletions"]
    return dict(
        value=(observed["substitutions"] + observed["deletions"] + observed["insertions"]) / n
        if n
        else None,
        S=observed["substitutions"],
        D=observed["deletions"],
        I=observed["insertions"],
        N=n,
        metric="CER" if language == "zh" else "WER",
        normalization="seed-tts-eval:" + COMMIT + ":process_one",
        normalization_source_sha256=checksum,
        jiwer_version="4.0.0",
        asr_zh_hypothesis_conversion="zhconv==1.4.3 zh-cn" if language == "zh" else None,
    )
