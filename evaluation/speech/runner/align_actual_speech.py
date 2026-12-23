import hashlib

import json


import difflib

from align_split import non_acoustic, digest, sha, timed_words


def force_cached(work, aligner, audio, text, language):
    identity = dict(
        audio_sha256=sha(audio),
        transcript_sha256=hashlib.sha256(text.encode()).hexdigest(),
        language=language,
        method="Whisper-large-v3_teacher_forced_attention_DTW_v1",
    )
    folder = work / "forced_alignment_cache"
    folder.mkdir(exist_ok=True)
    path = folder / (digest(identity) + ".json")
    if path.exists():
        value = json.loads(path.read_text())
        assert value["identity"] == identity
        return value["result"]
    result = aligner.align(audio, text, language)
    if result.get("provenance"):
        result["provenance"]["text_source"] = "actual_scoring_transcript_bound_to_audio_hash"
    temp = path.with_suffix(".partial")
    temp.write_text(
        json.dumps(dict(identity=identity, result=result), ensure_ascii=False, allow_nan=False)
    )
    temp.replace(path)
    return result


def language_for(text, default):
    if any("\u4e00" <= c <= "\u9fff" for c in text):
        return "zh"
    if any(c.isascii() and c.isalpha() for c in text):
        return "en"
    return default


def grouped_tokens(text, tokens):
    groups = []
    for t in tokens:
        a, b = t["char_start"], t["char_end"]
        if a == b:
            continue
        if groups and a < groups[-1]["char_end"]:
            g = groups[-1]
            g["char_end"] = max(b, g["char_end"])
            g["relative_end"] = max(t["relative_end"], g["relative_end"])
        else:
            groups.append(dict(t))
    cursor = 0
    for g in groups:
        if text[cursor : g["char_start"]].strip():
            raise ValueError("DTW token offsets omit actual speech text")
        g["char_start"] = cursor
        cursor = g["char_end"]
    if text[cursor:].strip():
        raise ValueError("DTW token offsets omit transcript suffix")
    if groups:
        groups[-1]["char_end"] = len(text)
    return groups


def boundary(text, groups, pos, side):
    if side == "start":
        while pos < len(text) and non_acoustic(text[pos]):
            pos += 1
        for g in groups:
            if g["char_start"] <= pos < g["char_end"]:
                return g["relative_start"] if non_acoustic(text[g["char_start"] : pos]) else None
    else:
        while pos > 0 and non_acoustic(text[pos - 1]):
            pos -= 1
        for g in reversed(groups):
            if g["char_start"] < pos <= g["char_end"]:
                return g["relative_end"] if non_acoustic(text[pos : g["char_end"]]) else None
    return None


def unchanged_phrase_anchors(det, text, duration):
    """Reuse only exact, unique phrase anchors; never interpolate new words."""
    old = det["asr"]
    words = timed_words(old, det, duration)
    output = []
    blocks = difflib.SequenceMatcher(None, old, text, autojunk=False).get_matching_blocks()
    for block in blocks:
        phrase = old[block.a : block.a + block.size]
        threshold = 4 if any("\u4e00" <= c <= "\u9fff" for c in phrase) else 12
        if block.size < threshold or old.count(phrase) != 1 or text.count(phrase) != 1:
            continue
        for word in words:
            lo, hi = word["char_start"], word["char_end"]
            while lo < hi and non_acoustic(old[lo]):
                lo += 1
            while hi > lo and non_acoustic(old[hi - 1]):
                hi -= 1
            if (
                block.a <= lo < hi <= block.a + block.size
                and word["relative_start"] is not None
                and word["relative_end"] is not None
            ):
                output.append(
                    dict(
                        char_start=block.b + lo - block.a,
                        char_end=block.b + hi - block.a,
                        relative_start=word["relative_start"],
                        relative_end=word["relative_end"],
                        source="exact_unique_unchanged_phrase_frozen_Whisper_word",
                    )
                )

    def lexical(value):
        chars = []
        positions = []
        for i, c in enumerate(value):
            if non_acoustic(c):
                continue
            folded = c.casefold()
            chars.extend(folded)
            positions.extend([i] * len(folded))
        return "".join(chars), positions

    left, lpos = lexical(old)
    right, rpos = lexical(text)
    lookup = {p: i for i, p in enumerate(lpos)}
    for block in difflib.SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks():
        phrase = left[block.a : block.a + block.size]
        threshold = 4 if any("\u4e00" <= c <= "\u9fff" for c in phrase) else 12
        if block.size < threshold or left.count(phrase) != 1 or right.count(phrase) != 1:
            continue
        for word in words:
            lo, hi = word["char_start"], word["char_end"]
            while lo < hi and non_acoustic(old[lo]):
                lo += 1
            while hi > lo and non_acoustic(old[hi - 1]):
                hi -= 1
            if lo >= hi or lo not in lookup or hi - 1 not in lookup:
                continue
            a, b = lookup[lo], lookup[hi - 1] + 1
            if (
                not block.a <= a < b <= block.a + block.size
                or word["relative_start"] is None
                or word["relative_end"] is None
            ):
                continue
            c, d = block.b + a - block.a, block.b + b - block.a
            output.append(
                dict(
                    char_start=rpos[c],
                    char_end=rpos[d - 1] + 1,
                    relative_start=word["relative_start"],
                    relative_end=word["relative_end"],
                    source="case_punctuation_normalized_exact_unique_phrase_frozen_Whisper_word",
                )
            )
    unique = {(r["char_start"], r["char_end"]): r for r in output}
    return sorted(unique.values(), key=lambda w: (w["char_start"], w["char_end"]))
