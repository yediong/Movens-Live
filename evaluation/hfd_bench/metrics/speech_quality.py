"""Spoken answer semantics and rendering quality have separate references."""
from collections import Counter
import re, unicodedata
import numpy as np

NORMALIZATION_VERSION="hfd-zh-en-nfkc-1"
def normalize(text,language):
    text=unicodedata.normalize("NFKC",text or "").lower()
    # No answer or video knowledge is used for ASR normalization.
    text="".join(" " if unicodedata.category(c)[0] in ("P","S") else c for c in text)
    text=" ".join(text.split())
    return text.replace(" ","") if language in ("zh","Chinese") else text

def error_rate(reference,hypothesis,language):
    """jiwer standard edit accounting; corpus aggregation sums S/D/I and N."""
    from .seed_text import edits
    if not normalize(reference,language):
        return dict(value=None,reason="empty_intended_reference",S=0,D=0,I=0,N=0)
    return edits(reference,hypothesis,"zh" if language in ("zh","Chinese") else "en")

COLORS={"white":"white","白色":"white","白":"white","black":"black","黑色":"black","黑":"black",
        "blue":"blue","蓝色":"blue","蓝":"blue","red":"red","红色":"red","红":"red",
        "green":"green","绿色":"green","绿":"green","yellow":"yellow","黄色":"yellow","黄":"yellow",
        "pink":"pink","粉色":"pink","purple":"purple","紫色":"purple","orange":"orange","橙色":"orange",
        "gray":"gray","grey":"gray","灰色":"gray","brown":"brown","棕色":"brown","褐色":"brown"}
def closed_match(question,gt,candidate,language,aliases=()):
    """Conservative whole-answer equivalence; unresolved paraphrases go to judge."""
    g=normalize(gt,language);c=normalize(candidate,language)
    if not c:return dict(correct=False,method="empty_spoken_answer")
    if c in {g,*[normalize(a,language) for a in aliases]}:
        return dict(correct=True,method="normalized_exact")
    # No substring/keyword-only success: it can reward a wrong subject, negation,
    # or simultaneous conflicting attributes. Such cases require fixed judge.
    return dict(correct=None,method="requires_fixed_semantic_judge")

def score_answer(event,actual,reference, *, protocol="A",judge=None):
    row=dict(event_id=event["event_id"],session_id=event["session_id"],
             language=reference["language"],AnswerAcc=None,CER=None,WER=None,UTMOSv2=None,
             expected=True,coverage=False,na_reasons={})
    if not actual or not actual.get("audio_present"):
        row["AnswerAcc"]=0. if protocol=="A" else None
        row["na_reasons"]["audio"]="missing_complete_spoken_response"
        return row
    if not actual.get("complete",False):
        row["AnswerAcc"]=0. if protocol=="A" else None
        row["na_reasons"]["audio"]="incomplete_audio_not_in_quality_window"
        return row
    row["coverage"]=True
    asr=actual.get("asr")
    if asr is None:
        row["na_reasons"]["AnswerAcc"]="fixed_asr_unavailable"
        row["na_reasons"]["CER/WER"]="fixed_asr_unavailable"
    else:
        result=closed_match(reference["question"],reference["answer"],asr,reference["language"],reference.get("aliases",()))
        if result["correct"] is None and judge is not None:
            result=judge(reference["question"],reference["answer"],asr)
        row["answer_decision"]=result
        row["AnswerAcc"]=None if result["correct"] is None else float(result["correct"])
        if result["correct"] is None:row["na_reasons"]["AnswerAcc"]="semantic_judge_not_calibrated_or_available"
        if actual.get("intended_text") is None:
            row["na_reasons"]["CER/WER"]="model_does_not_expose_intended_text"
        else:
            er=error_rate(actual["intended_text"],asr,reference["language"])
            row[er.get("metric","CER" if reference["language"]=="zh" else "WER")]=er["value"]
            row["edits"]=er
    if actual.get("utmosv2") is not None:
        score=actual["utmosv2"]
        if not score.get("version") or score.get("audio_sha256")!=actual.get("audio_sha256"):
            raise ValueError("UTMOSv2 provenance/audio mismatch")
        row["UTMOSv2"]=float(score["value"]);row["utmos_provenance"]=score
    else:row["na_reasons"]["UTMOSv2"]="official_scorer_or_weights_unavailable"
    return row

def summarize_speech(rows, *, bootstrap=0,seed=0):
    n=len(rows)
    result={"expected":n,"Coverage":100*sum(r["coverage"] for r in rows)/n if n else None,"metrics":{}}
    for key in ("AnswerAcc","CER","WER","UTMOSv2"):
        pool=rows if key=="AnswerAcc" else [a for r in rows for a in r.get("audio_rows",[r])]
        observed=[r for r in pool if r.get(key) is not None]
        values=[r[key] for r in observed]
        if key in ("CER","WER"):
            edits=[r["edits"] for r in observed]
            denom=sum(e["N"] for e in edits)
            value=100*sum(e["S"]+e["D"]+e["I"] for e in edits)/denom if denom else None
        else:
            denom=len(observed);value=float(np.mean(values))*(100 if key=="AnswerAcc" else 1) if values else None
        if key=="AnswerAcc" and len(observed)<n:
            value=None
        expected=(sum(r.get("language")=="zh" for r in rows) if key=="CER" else sum(r.get("language")=="en" for r in rows) if key=="WER" else n)
        if not any(r.get("language") for r in rows):expected=n
        covered=sum(any(a.get(key) is not None for a in r.get("audio_rows",[r])) for r in rows) if key!="AnswerAcc" else len(observed)
        result["metrics"][key]=dict(value=value,n_observed=len(observed),denominator=(n if key=="AnswerAcc" else denom),n_expected=expected,
                                  covered_requests=covered,observation_unit="QA" if key=="AnswerAcc" else "complete audio clip",
                                  coverage_percent=100*covered/expected if expected else None)
    known=[r["AnswerAcc"] for r in rows if r.get("AnswerAcc") is not None]
    result["AnswerAcc_bounds_percent"]=[100*sum(known)/n,100*(sum(known)+n-len(known))/n] if n else None
    if bootstrap:
        groups={}
        for row in rows:groups.setdefault(row.get("source_group",row.get("session_id",row["event_id"])),[]).append(row)
        names=list(groups);rng=np.random.default_rng(seed);estimates={k:[] for k in (*result["metrics"],"Coverage")}
        if len(names)>1:
            for _ in range(bootstrap):
                sample=[r for index in rng.integers(0,len(names),len(names)) for r in groups[names[index]]]
                point=summarize_speech(sample,bootstrap=0)
                for name in estimates:
                    v=point["Coverage"] if name=="Coverage" else point["metrics"][name]["value"]
                    if v is not None:estimates[name].append(v)
        for name,values in estimates.items():
            ci=list(map(float,np.quantile(values,[.025,.975]))) if values else None
            # Unresolved QA labels make the population point unidentified.
            # Bootstrap draws that happened to omit every unresolved source
            # cannot supply a CI for that unidentified population parameter.
            if name!="Coverage" and result["metrics"][name]["value"] is None:ci=None
            if name=="Coverage":result["Coverage_ci95"]=ci
            else:result["metrics"][name].update(ci95=ci,bootstrap_clusters=len(names),bootstrap_repeats=bootstrap,bootstrap_seed=seed)
    return result

def human_mos(scores, listeners, *, seed=0, repeats=2000):
    """Optional listener-cluster bootstrap. UTMOS is never called human MOS."""
    if len(scores)!=len(listeners) or not scores or min(scores)<1 or max(scores)>5:
        raise ValueError("MOS requires aligned 1..5 listener ratings")
    groups={}
    for v,l in zip(scores,listeners):groups.setdefault(l,[]).append(v)
    rng=np.random.default_rng(seed);g=list(groups.values());means=[]
    if len(g)<2:return dict(mean=float(np.mean(scores)),ci95=None,listeners=len(g),ratings=len(scores))
    for _ in range(repeats):
        means.append(float(np.mean(np.concatenate([g[i] for i in rng.integers(len(g),size=len(g))]))))
    return dict(mean=float(np.mean(scores)),ci95=list(map(float,np.quantile(means,[.025,.975]))),
                listeners=len(g),ratings=len(scores),seed=seed)
