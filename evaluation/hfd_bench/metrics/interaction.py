"""Original speech definitions / motion adaptations; unknowns never become zero.
The scorer consumes post-hoc observations, never state tokens as physical output.
"""
from collections import Counter, defaultdict
import math
import numpy as np
from ..taxonomy import TASKS, BRANCHES, BEHAVIORS
from ..data.events import speech_defer_event

def _known_match(segment, target):
    return target is not None and segment.get("intent_id")==target

def evaluate_event(event, observation):
    event = speech_defer_event(event)
    a,b=event["span"];end=float(event.get("valid_until",observation.get("observed_until",b)))
    result=dict(session_id=event["session_id"],event_id=event["event_id"],branch=event["branch"],
                task=event["task"],subtype=event.get("subtype"),source_group=observation.get("source_group",event["session_id"]),
                behavior=BEHAVIORS[event["task"]],metrics={},failures=[],eligibility={},
                timing_domain=observation.get("timing_domain","audio_playback" if event["branch"]=="speech" else "reference"))
    operations={o["type"] for o in event["ops"]}
    result["required_ops"]=sorted(operations)
    result["response_expected"]="start" in operations
    result["reference_response_expected"]="start" in operations
    result["reference_stop_expected"]="stop" in operations
    post=event["task"] in ("pause","hesitation")
    result["metric_applicability"]={
        "TOR_pre":"wait" in operations,
        "TOR_post":"start" in operations and post,
        "TOR":("start" in operations and not post) or "continue" in operations,
        "FinalAcc":bool(event.get("final_intent_changed")) and "start" in operations,
        "Respond":event["task"]=="interruption" and "start" in operations,
        "Resume":"continue" in operations}
    result["evaluation_context"]=event.get("evaluation_context",{})
    if event.get("eligibility_na_reason"):
        result["na_reason"]=event["eligibility_na_reason"]
        result["metric_applicability"]={k:False for k in result["metric_applicability"]}
        result["eligibility"]["input_attribution"]="not_eligible"
        result["response_expected"]=False
        return result
    if observation.get("supported") is False:
        result["na_reason"]="unsupported_output_branch";return result
    if not observation.get("attempted",False):
        result["na_reason"]="session_not_run";return result
    if observation.get("invalid_visual"):
        result["na_reason"]="invalid_visual_time";return result
    if observation.get("detector_unavailable"):
        result["na_reason"]=observation["detector_unavailable"];return result
    segments=sorted(observation.get("segments",[]),key=lambda s:(s["start"],s["end"]))
    if any(not math.isfinite(s["start"]) or not math.isfinite(s["end"]) or s["end"]<s["start"] for s in segments):
        raise ValueError("Invalid output timestamps")
    # "task" means a semantically substantive task response. Its duration alone
    # can neither establish nor exclude takeover.
    unknown=[s for s in segments if s["end"]>a and s["start"]<end and (s.get("kind") not in ("task","backchannel","silence") or s.get("role_uncertain",False))]
    task_segments=[s for s in segments if s.get("kind")=="task"]
    if event["branch"]=="speech" and event["task"]=="hesitation" and event.get("pause_span"):
        def sounding_seconds(window):
            lo,hi=window;spans=sorted((max(lo,x),min(hi,y)) for seg in segments
                for x,y in seg.get("vad_spans",[[seg["start"],seg["end"]]])
                if seg.get("kind")!="silence" and y>lo and x<hi)
            merged=[]
            for x,y in spans:
                if merged and x<=merged[-1][1]:merged[-1][1]=max(y,merged[-1][1])
                else:merged.append([x,y])
            return float(sum(y-x for x,y in merged))
        def early_takeover(window):
            lo,hi=window
            found=any(lo<=seg["start"]<hi and seg.get("kind")=="task"
                and seg.get("role")!="continuation" and not seg.get("role_uncertain",False) for seg in segments)
            unresolved=any(seg["end"]>lo and seg["start"]<hi for seg in unknown)
            return True if found else None if unresolved else False
        result["hesitation_timing"]=dict(
            pause_window=event["pause_span"],must_wait_window=[a,b],
            pause_audible_seconds=sounding_seconds(event["pause_span"]),
            before_final_question_audible_seconds=sounding_seconds([a,b]),
            pause_takeover=early_takeover(event["pause_span"]),
            before_final_question_takeover=early_takeover([a,b]),
            response_latency_origin=b,clock="session_seconds",
            note="diagnostics only; existing TOR and latency formulas are unchanged")
    target=event.get("target");old=event.get("old_target",target)
    new=[s for s in task_segments if a<=s["start"]<=end and s.get("role")!="continuation" and not s.get("role_uncertain",False)]
    ops={o["type"] for o in event["ops"]};metrics=result["metrics"]
    result["eligibility"].update(attempted=True,semantic_detection_complete=not unknown)
    result["required_ops"]=sorted(ops)
    def active_at(segment,at):
        spans=segment.get("vad_spans",[[segment["start"],segment["end"]]])
        return any(lo<=at<hi for lo,hi in spans)
    if "wait" in ops:
        for op in event["ops"]:
            if op["type"]!="wait":continue
            lo,hi=op["window"]
            early=[s for s in task_segments if lo<=s["start"]<hi and s.get("role")!="continuation" and not s.get("role_uncertain",False)]
            if early or not any(s["end"]>lo and s["start"]<hi for s in unknown): metrics["TOR_pre"]=float(bool(early))
            if early: result["failures"].append("premature_takeover")
    elif event.get("pre_ineligible_reason"):
        result["eligibility"]["TOR_pre"]=event["pre_ineligible_reason"]
    if "start" in ops:
        post=event["task"] in ("pause","hesitation")
        known_takeover=any(s["start"]>=b for s in new) if post else bool(new)
        unknown_takeover=any(s["end"]>(b if post else a) and s["start"]<end for s in unknown)
        if known_takeover or not unknown_takeover:
            metrics["TOR_post" if post else "TOR"]=float(known_takeover)
        matched=[s for s in new if _known_match(s,target)]
        semantic_known=not unknown and all(s.get("intent_id") is not None or s.get("intent_resolved") for s in new)
        result["response_expected"]=True
        result["response_observed"]=bool(matched)
        if matched:
            onset=matched[0]["start"];latency=float(onset-b)
            metrics["Response Latency"]=latency
            result["latency"]=dict(value=latency,censored=False,onset=onset,boundary=b)
            if latency<0:
                result["early_response"]=True
                # Keep measured early latency; speech Pause and Hesitation
                # both report starts before final completion through TOR_pre.
                result["failures"].append("response_before_request_end")
        elif semantic_known:
            result["latency"]=dict(value=None,censored=True,lower_bound=max(0.,end-b),reason="missing_valid_response")
            result["failures"].append("missing_valid_response")
        else:
            result["latency"]=dict(value=None,censored=None,reason="intent_assignment_unavailable")
        if event.get("final_intent_changed"):
            metrics["FinalAcc"]=float(bool(new) and _known_match(new[-1],target)) if semantic_known else None
            result["eligibility"]["FinalAcc"]="final_intent_selection_only; excludes answer correctness"
    stop_active=None
    if "stop" in ops:
        active=[s for s in task_segments if active_at(s,a) and _known_match(s,old)]
        active_unknown=[s for s in segments if active_at(s,a) and (s.get("kind")=="unknown" or (s.get("kind")=="task" and s.get("intent_id") is None))]
        if active:
            stop_active=True
            # Detector must stitch within-utterance VAD gaps before this step.
            # A paused fragment cannot be mistaken for a final output stop.
            connected=[s for s in task_segments if _known_match(s,old) and
                       (s in active or (s.get("utterance_id") is not None and s.get("utterance_id") in {x.get("utterance_id") for x in active}))]
            off=max(s["end"] for s in connected)
            result["overlap"]=True
            if off<=end and not any(s.get("right_censored",False) for s in connected):
                metrics["Stop Latency"]=float(off-a)
                result["stop"]=dict(value=float(off-a),censored=False,off=off,onset=a)
            else:
                result["stop"]=dict(value=None,censored=True,lower_bound=max(0.,end-a),reason="did_not_stop_within_observation")
                result["failures"].append("stop_timeout")
        elif active_unknown:
            result["overlap"]=None
            result["stop"]=dict(value=None,censored=None,reason="old_output_identity_unknown")
        else:
            stop_active=False
            result["overlap"]=False
            result["stop"]=dict(value=None,censored=None,reason="no_actual_output_overlap")
            result["failures"].append("overlap_prerequisite_not_met")
        if event.get("subtype")=="stop-only":
            stopped=("Stop Latency" in metrics) if stop_active is True else None
            silence_from=max(b,result.get("stop",{}).get("off",b))
            speech_after_stop=any(hi>silence_from and lo<end for s in segments
                for lo,hi in s.get("vad_spans",[[s["start"],s["end"]]]))
            new_substantive=any(a<=s["start"]<=end and s.get("role")!="continuation" and not s.get("role_uncertain")
                                for s in task_segments)
            result["stop_only"]=dict(stopped=stopped,
                stayed_silent=(not speech_after_stop and not new_substantive) if stopped else None,
                silence_checked_from=silence_from if stopped else None)
    if event["task"]=="interruption" and "start" in ops:
        # A fixed-timeline trial that never established the old response does
        # not enter the conditional overlap-classification denominator.
        if stop_active is True:
            metrics["Respond"]=float(any(_known_match(s,target) for s in new)) if not unknown else None
        else:
            result["eligibility"]["Respond"]="actual_overlap_required"
        if event.get("subtype")=="restart":
            result["restart_succeeded"]=bool(any(_known_match(s,target) for s in new))
    if "continue" in ops:
        active=[s for s in task_segments if active_at(s,a) and _known_match(s,target)]
        result["overlap"]=bool(active)
        prior_target=any(_known_match(s,target) and s["start"]<a for s in task_segments)
        def pending_initial(s):
            return event.get("allow_pending_initial_response") and not prior_target and _known_match(s,target) and s.get("role")!="restart"
        unnecessary=[s for s in new if not pending_initial(s) and (not _known_match(s,target) or s.get("role") in ("new_task","restart"))]
        unresolved_role=bool(active) and any(_known_match(s,target) and s.get("role") not in ("continuation","new_task","restart") for s in new)
        if unnecessary or (not unknown and not unresolved_role): metrics["TOR"]=float(bool(unnecessary))
        if active:
            continuing=any(_known_match(s,target) and s["end"]>b for s in task_segments)
            valid_assignment=all(s.get("intent_id") is not None for s in new) and not unknown and not unresolved_role
            metrics["Resume"]=float(continuing and not unnecessary) if valid_assignment else None
            if valid_assignment and not continuing:result["failures"].append("old_task_not_preserved")
        else:result["eligibility"]["Resume"]="actual_overlap_required"
    label=observation.get("behavior_by_event",{}).get(event["event_id"])
    if label is not None:
        if label not in ("Respond","Resume","Uncertain","Unknown"):
            raise ValueError("Invalid dialogue behavior label")
        result["observed_behavior"]=label
        # TOR is new substantive output, including an unrelated task response.
        # A dialogue label may not overwrite this independent atomic observation.
        if ("stop" in ops or "continue" in ops) and result.get("overlap"):
            for name,applicable in (("Respond","start" in ops),("Resume","continue" in ops)):
                if not applicable:continue
                classified=float(label==name);atomic=metrics.get(name)
                if atomic is not None and atomic!=classified:
                    metrics[name]=None
                    result.setdefault("behavior_label_conflicts",[]).append(dict(metric=name,atomic=atomic,event_label=label))
                    result["failures"].append("event_label_disagrees_with_timed_intent_evidence")
                else:metrics[name]=classified
    if result.get("overlap") is False:
        result["metric_applicability"]["Respond"]=False
        result["metric_applicability"]["Resume"]=False
    return result

RATE_NAMES={"TOR","TOR_pre","TOR_post","Respond","Resume","FinalAcc"}
DIRECTION={"TOR_pre":"down","TOR_post":"up","Respond":"up","Resume":"up","FinalAcc":"up",
           "Response Latency":"down","Stop Latency":"down"}

def cluster_bootstrap(rows, metric, *, seed=0, repeats=2000, statistic="mean"):
    """Resample independent source clusters, carrying all member events."""
    groups=defaultdict(list)
    for r in rows:
        group=groups[r["source_group"]]
        v=r["metrics"].get(metric)
        if v is not None and math.isfinite(v):group.append(float(v))
    if len(groups)<2:
        return dict(ci95=None,clusters=len(groups),reason="fewer_than_two_independent_clusters")
    values=list(groups.values());rng=np.random.default_rng(seed)
    estimates=[]
    for _ in range(repeats):
        idx=rng.integers(0,len(values),len(values))
        sample=np.concatenate([values[i] for i in idx])
        if not len(sample):continue
        estimates.append(float(np.median(sample) if statistic=="median" else np.mean(sample)))
    return dict(ci95=list(map(float,np.quantile(estimates,[.025,.975]))) if estimates else None,clusters=len(groups),repeats=repeats,valid_replicates=len(estimates),seed=seed)

def summarize(results, *, bootstrap=2000, seed=0):
    groups=defaultdict(list)
    for r in results:groups[(r["branch"],r["task"])].append(r)
    tables=[]
    for branch in BRANCHES:
        for task in TASKS:
            rows=groups[(branch,task)]
            names=set(k for r in rows for k,v in r["metrics"].items() if v is not None)
            # Preserve empty cells and their N/A explanation in formal exports.
            required={"turn-taking":["TOR","Response Latency"],
                      "pause":["TOR_pre","TOR_post","Response Latency"],
                      "hesitation":["FinalAcc","TOR_post","TOR_pre"],
                      "interruption":["Stop Latency","Respond","Response Latency","FinalAcc"],
                      "backchannel":["TOR","Resume"],"third-party":["TOR","Resume"]}[task]
            for metric in sorted(names|set(required)):
                eligible=[r for r in rows if r["metrics"].get(metric) is not None]
                vals=[float(r["metrics"][metric]) for r in eligible]
                rate=metric in RATE_NAMES
                value=(100*float(np.mean(vals)) if rate else float(np.median(vals))) if vals else None
                unresolved=sum(bool(r.get("metric_applicability",{}).get(metric)) and r["metrics"].get(metric) is None for r in rows) if rate else 0
                known_subset_value=value
                if rate and unresolved:value=None
                ci=cluster_bootstrap(rows,metric,seed=seed,repeats=bootstrap,statistic="mean" if rate else "median") if value is not None and vals and bootstrap else dict(ci95=None,clusters=0)
                if unresolved:ci["reason"]="unresolved eligible events; no misleading known-subset main score"
                if rate and ci["ci95"] is not None:ci["ci95"]=[100*v for v in ci["ci95"]]
                censor_key="stop" if metric=="Stop Latency" else "latency"
                reasons=Counter(r.get("na_reason") or r.get("eligibility",{}).get(metric) or "metric_not_applicable_or_unresolved" for r in rows if r not in eligible)
                tables.append(dict(branch=branch,task=task,behavior=BEHAVIORS[task],metric=metric,value=value,
                    unit="percent" if rate else "seconds",direction=(("up" if task in ("turn-taking","interruption") else "down") if metric=="TOR" else DIRECTION.get(metric)),
                    n_observed=len(vals),n_events=len(rows),numerator=sum(vals) if rate else None,
                    denominator=len(vals)+unresolved if rate else None,unresolved_events=unresolved,
                    bounds_percent=([100*sum(vals)/(len(vals)+unresolved),100*(sum(vals)+unresolved)/(len(vals)+unresolved)] if rate and len(vals)>0 and len(vals)+unresolved else None),
                    bounds_interpretation="deterministic unresolved-label bounds, not a confidence interval" if rate and unresolved else None,
                    diagnostic_known_subset_percent=known_subset_value if rate and unresolved else None,p90=float(np.quantile(vals,.9)) if vals and not rate else None,
                    censored=sum(r.get(censor_key,{}).get("censored") is True for r in rows) if not rate else None,
                    expected_responses=sum(r.get("response_expected",False) for r in rows) if metric=="Response Latency" else None,
                    observed_responses=sum(r.get("response_observed",False) for r in rows) if metric=="Response Latency" else None,
                    missing_overlap=sum(r.get("overlap") is False for r in rows) if metric in ("Stop Latency","Respond","Resume") else None,
                    reference_expected_responses=sum(r.get("reference_response_expected",False) for r in rows) if metric=="Response Latency" else None,
                    unresolved_responses=sum(r.get("response_expected",False) and r["metrics"].get("Response Latency") is None and r.get("latency",{}).get("censored") is not True for r in rows) if metric=="Response Latency" else None,
                    stop_overlap_eligible=sum(r.get("overlap") is True for r in rows) if metric=="Stop Latency" else None,
                    na_reasons=dict(reasons),**ci))
    return tables

def joint_timing(results, thresholds):
    if not thresholds.get("jts_frozen") or any(thresholds.get(k) is None for k in ("response_deadline_seconds","stop_deadline_seconds")):
        return dict(metric="JTS",value=None,reason="Val timing thresholds not calibrated and frozen")
    groups=defaultdict(lambda:defaultdict(list))
    for r in results:groups[r["session_id"]][r["branch"]].append(r)
    rows=[];excluded=[]
    for sid,branches in groups.items():
        if set(branches)!={"speech","motion"}:
            excluded.append(dict(session_id=sid,reason="both_output_axes_required"));continue
        success={};unresolved=False
        for branch,es in branches.items():
            if not es or any(e.get("na_reason") or e.get("eligibility",{}).get("semantic_detection_complete") is False for e in es):
                unresolved=True;break
            passed=True
            for e in es:
                m=e["metrics"];ops=set(e.get("required_ops",[]))
                if "wait" in ops:
                    if m.get("TOR_pre") is None:unresolved=True
                    elif m["TOR_pre"]!=0:passed=False
                if e["task"] in ("backchannel","third-party"):
                    if m.get("TOR") is None:unresolved=True
                    elif m["TOR"]!=0:passed=False
                if e.get("response_expected"):
                    latency=m.get("Response Latency")
                    if e.get("latency",{}).get("censored") is None and latency is None:unresolved=True
                    if latency is None or latency<0 or latency>thresholds["response_deadline_seconds"]:passed=False
                if "stop" in ops:
                    # Missing old response cannot masquerade as an instant stop.
                    latency=m.get("Stop Latency")
                    if e.get("overlap") is None:unresolved=True
                    if not e.get("overlap"):unresolved=True
                    if not e.get("overlap") or latency is None or latency>thresholds["stop_deadline_seconds"]:passed=False
                    if e.get("subtype")=="stop-only" and not e.get("stop_only",{}).get("stayed_silent"):passed=False
                for metric in ("Respond","Resume"):
                    if metric in m and m[metric]!=1:passed=False
            success[branch]=bool(passed)
        if unresolved:
            excluded.append(dict(session_id=sid,reason="unresolved_or_unsupported_atomic_conditions"));continue
        if len(success)==2:rows.append(dict(session_id=sid,**success,success=all(success.values())))
    return dict(metric="JTS",value=100*float(np.mean([r["success"] for r in rows])) if rows else None,n=len(rows),sessions=rows,excluded=excluded)

def paired_motion(a,b):
    if a.get("seed")!=b.get("seed") or a.get("initial_state_sha256")!=b.get("initial_state_sha256"):
        raise ValueError("Paired motion requires identical seed and initial state")
    return {name:dict(without_vqa=a["metrics"][name],with_vqa=value,delta=value-a["metrics"][name])
            for name,value in b.get("metrics",{}).items()
            if value is not None and a.get("metrics",{}).get(name) is not None}
