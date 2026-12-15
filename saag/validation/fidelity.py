"""
Simulator fidelity: does the simulated system behave like the observed one?

Every oracle in this package (I*, I_comp, I_dyn and the runtime labels) is
scored against something the framework itself computed. This report is the
first comparison against *observed* behaviour -- the emulated DDS testbed
(``saag/testbed/``) or, later, a real deployment -- i.e. the "Link 2" that the
validation chain otherwise leaves unmeasured.

Two parts, both computed from traces in the format of
`saag.simulation.calibration` (`MessageFlowSimulator(record_events=True)`
writes the same format, so simulated and observed runs compare like for like):

``steady_state``    per-topic publication rate, per-(reader, topic) delivery
                    rate, per-topic p50/p95 latency and the deadline-miss share,
                    each as a relative (or, for the miss share, absolute) error
                    against a declared tolerance.
``fault_response``  rank agreement between simulated and observed per-component
                    impact (Spearman, top-K Jaccard) and agreement of the sets of
                    components that stalled.

It is a Tier-2 report: it never decides a pass/fail gate and never blocks a
build (CLAUDE.md, "Two-Tiered Triage Protocol"). Every comparison says how many
items it rested on, so an empty or tiny comparison is visibly not a result.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Set

from saag.simulation._stats import percentile
from saag.simulation.calibration import TelemetryTrace

#: Declared tolerances. Relative for rates and latencies, absolute for the share.
DEFAULT_TOLERANCES: Dict[str, float] = {
    "topic_rate": 0.05,
    "delivery_rate": 0.10,
    "latency_p50": 0.25,
    "latency_p95": 0.35,
    "deadline_miss_share": 0.05,
}


def summarize(trace: TelemetryTrace) -> Dict[str, Any]:
    dur = trace.duration_s or 1.0
    pubs: Dict[str, int] = defaultdict(int)
    deliv: Dict[str, int] = defaultdict(int)
    lat: Dict[str, list] = defaultdict(list)
    miss = got = 0
    for e in trace.events:
        if e["kind"] == "publish":
            pubs[e["topic"]] += 1
        elif e["kind"] == "deliver":
            deliv[f"{e['app']}|{e['topic']}"] += 1
            got += 1
            if e["latency_ms"] is not None:
                lat[e["topic"]].append(float(e["latency_ms"]))
        elif e["kind"] == "deadline_miss":
            miss += 1
    return {
        "duration_s": trace.duration_s,
        "topic_rate": {t: n / dur for t, n in pubs.items()},
        "delivery_rate": {k: n / dur for k, n in deliv.items()},
        "latency_p50": {t: percentile(v, 50) for t, v in lat.items()},
        "latency_p95": {t: percentile(v, 95) for t, v in lat.items()},
        "deadline_miss_share": miss / (miss + got) if (miss + got) else None,
    }


def _rel_errors(sim: Mapping[str, float], obs: Mapping[str, float]) -> Dict[str, float]:
    out = {}
    for k in sorted(set(sim) & set(obs)):
        o, s = obs[k], sim[k]
        if o is None or s is None:
            continue
        out[k] = abs(s - o) / abs(o) if o else (0.0 if s == 0 else math.inf)
    return out


def compare_steady_state(
    simulated: TelemetryTrace, observed: TelemetryTrace,
    tolerances: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    tol = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    s, o = summarize(simulated), summarize(observed)
    report: Dict[str, Any] = {"tolerances": tol, "metrics": {}}
    for metric in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95"):
        errs = _rel_errors(s[metric], o[metric])
        only_sim = sorted(set(s[metric]) - set(o[metric]))
        only_obs = sorted(set(o[metric]) - set(s[metric]))
        vals = list(errs.values())
        report["metrics"][metric] = {
            "n_compared": len(vals),
            "median_rel_error": statistics.median(vals) if vals else None,
            "max_rel_error": max(vals) if vals else None,
            "share_within_tolerance": (sum(1 for v in vals if v <= tol[metric]) / len(vals)
                                       if vals else None),
            "worst": sorted(errs.items(), key=lambda kv: -kv[1])[:5],
            "only_in_simulation": only_sim,
            "only_observed": only_obs,
        }
    ms, mo = s["deadline_miss_share"], o["deadline_miss_share"]
    report["metrics"]["deadline_miss_share"] = {
        "simulated": ms, "observed": mo,
        "abs_error": abs(ms - mo) if ms is not None and mo is not None else None,
        "within_tolerance": (abs(ms - mo) <= tol["deadline_miss_share"]
                             if ms is not None and mo is not None else None),
    }
    return report


def compare_fault_response(
    simulated_impact: Mapping[str, float],
    observed_impact: Mapping[str, float],
    simulated_stalled: Optional[Iterable[str]] = None,
    observed_stalled: Optional[Iterable[str]] = None,
    k_frac: float = 0.2,
) -> Dict[str, Any]:
    """Rank agreement of per-component impact, and stall-set agreement."""
    from scipy.stats import spearmanr

    common = sorted(set(simulated_impact) & set(observed_impact))
    out: Dict[str, Any] = {"n_common": len(common)}
    if len(common) >= 3:
        a = [simulated_impact[c] for c in common]
        b = [observed_impact[c] for c in common]
        rho = spearmanr(a, b).correlation
        out["spearman"] = None if math.isnan(rho) else float(rho)
        k = max(1, int(round(len(common) * k_frac)))
        top = lambda xs: set(sorted(range(len(xs)), key=lambda i: (-xs[i], i))[:k])  # noqa: E731
        ta, tb = top(a), top(b)
        out["topk_jaccard"] = len(ta & tb) / len(ta | tb)
        out["k"] = k
    else:
        out["spearman"] = out["topk_jaccard"] = None
    if simulated_stalled is not None and observed_stalled is not None:
        ss: Set[str] = set(simulated_stalled)
        so: Set[str] = set(observed_stalled)
        out["stall_jaccard"] = (len(ss & so) / len(ss | so)) if (ss | so) else 1.0
        out["stalled_only_in_simulation"] = sorted(ss - so)
        out["stalled_only_observed"] = sorted(so - ss)
    return out


def stalled_in_trace(trace: TelemetryTrace, after: float, min_silence_s: float = 1.0,
                     periods: float = 3.0) -> Set[str]:
    """Apps that emitted before *after* and then fell silent until the end of the trace.

    "Silent" means no emission for the last ``max(min_silence_s, periods / r, 1.5 * max_pre_gap)``
    seconds, with r the app's own pre-*after* emission rate and ``max_pre_gap`` its largest
    observed pre-fault inter-emission gap (preventing multi-topic synchronized sub-1 Hz
    publishers from being falsely flagged as stalled during a normal inter-tick gap). The
    observed counterpart of `FaultEventRecord.stalled_apps`; callers drop the
    faulted component itself.
    """
    last: Dict[str, float] = {}
    pre_times: Dict[str, List[float]] = defaultdict(list)
    for e in trace.events:
        if e["kind"] == "publish":
            app = e["app"]
            t = e["t"]
            if app not in last or t > last[app]:
                last[app] = t
            if t < after:
                pre_times[app].append(t)
    span = max(after - trace.start_s, 1e-9)
    out = set()
    for a, ts in pre_times.items():
        n = len(ts)
        ts_sorted = sorted(ts)
        max_gap = max((b - x for x, b in zip(ts_sorted, ts_sorted[1:])), default=0.0)
        window = max(min_silence_s, periods * span / n, 1.5 * max_gap)
        if last[a] < trace.end_s - window:
            out.add(a)
    return out


def observed_impact(
    trace: TelemetryTrace, subscribers: Mapping[str, Iterable[str]], fault_node: str,
    fault_time: float, warmup_s: float = 0.0, guard_band_s: float = 0.0,
    failed: Optional[Iterable[str]] = None,
) -> float:
    """I_dyn computed from a trace: delivery rate before the fault minus after it.

    The engine's definition: samples are bucketed by creation time, expected
    deliveries are publications times the surviving readers, including what a
    dead publisher would have sent, the faulted component's own receipts are excluded, and the result is unclamped. *failed*
    widens "faulted" to everything the fault removes (a host's residents).
    """
    gone = set(failed) if failed is not None else {fault_node}

    def bucket(t: float) -> Optional[str]:
        if t < warmup_s or abs(t - fault_time) < guard_band_s:
            return None
        return "pre" if t < fault_time else "post"

    readers = {t: sum(1 for s in subs if s not in gone) for t, subs in subscribers.items()}
    expected = {"pre": 0.0, "post": 0.0}
    delivered = {"pre": 0, "post": 0}
    silenced = 0.0
    for e in trace.events:
        if e["kind"] == "publish":
            w = bucket(e["t"])
            if w:
                expected[w] += readers.get(e["topic"], 0)
                if w == "pre" and e["app"] in gone:
                    silenced += readers.get(e["topic"], 0)
        elif e["kind"] == "deliver" and e["app"] not in gone and e["latency_ms"] is not None:
            w = bucket(e["t"] - float(e["latency_ms"]) / 1000.0)
            if w:
                delivered[w] += 1
    # A dead publisher emits nothing, yet its readers still lost those samples: its
    # post-fault demand is its pre-fault rate, as the engine counts lost publications.
    pre_span = fault_time - guard_band_s - warmup_s
    post_span = trace.end_s - fault_time - guard_band_s
    if pre_span > 0 and post_span > 0:
        expected["post"] += silenced * post_span / pre_span
    rate = {w: (delivered[w] / expected[w] if expected[w] else 0.0) for w in expected}
    return rate["pre"] - rate["post"]


def compare_dds_status(
    simulated: TelemetryTrace, observed: TelemetryTrace, split_at: Optional[float] = None,
    end_margin_s: float = 1.5, dead_instances: Iterable[str] = (),
    restrict_to_simulated: bool = True,
) -> Dict[str, Any]:
    """Compare DDS standard status counts (saag.simulation.runtime.dds_status).

    For each status: the entities where it fired on each side and their
    Jaccard, and per-entity count error over the common entities -- for the
    whole run and, when *split_at* (the first fault) is given, for the window
    after it. Counts are taken *end_margin_s* before each trace's end, so the
    shutdown of the testbed's own processes (writers going away as each
    container exits) is not read as an outage. Gauges skip *dead_instances*
    (components or ``"app@host"`` instances that died during the run): their
    last report is a stale pre-crash value. Counters keep them -- a dead
    entity's count up to its death is valid history.

    With *restrict_to_simulated* (default) observed entities of components the
    simulator does not model as DDS endpoints -- the testbed's broker relays,
    whose ingress readers and egress writers exist only there -- are left out,
    and their number is reported, so an unmodelled entity does not read as a
    disagreement.
    """
    from saag.simulation.runtime.dds_status import STATUSES

    dead = set(dead_instances)

    def counts(tr: TelemetryTrace, t: Optional[float]) -> Dict[str, Dict[str, int]]:
        out = tr.status_counts(until=t)
        live = tr.status_counts(until=t, exclude_instances=dead)
        for status, (_, kind, _) in STATUSES.items():
            if kind == "gauge" and status in out:
                out[status] = live.get(status, {})
        return out

    # The simulator has no shutdown to exclude and reports its totals at the end.
    s_end, o_end = counts(simulated, None), counts(observed, observed.end_s - end_margin_s)
    s_pre = counts(simulated, split_at) if split_at is not None else {}
    o_pre = counts(observed, split_at) if split_at is not None else {}
    excluded: Set[str] = set()
    if restrict_to_simulated:
        modelled = {k.split("|", 2)[2] for by_key in s_end.values() for k in by_key}

        def scope(c: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, int]]:
            out = {}
            for status, by_key in c.items():
                keep = {k: v for k, v in by_key.items() if k.split("|", 2)[2] in modelled}
                excluded.update(set(by_key) - set(keep))
                out[status] = keep
            return out
        o_end, o_pre = scope(o_end), scope(o_pre)
    report: Dict[str, Any] = {"excluded_observed_entities": 0, "statuses": {},
                              "only_in_simulation": sorted(set(s_end) - set(o_end)),
                              "only_observed": sorted(set(o_end) - set(s_end))}
    for status in sorted(set(s_end) | set(o_end)):
        _, kind, alias = STATUSES.get(status, ("?", "counter", None))

        def window(end, pre):
            if split_at is None or kind == "gauge":
                return dict(end.get(status, {}))
            p = pre.get(status, {})
            return {k: v - p.get(k, 0) for k, v in end.get(status, {}).items()}

        entry: Dict[str, Any] = {"rti_alias": alias, "kind": kind}
        for label, (sv, ov) in {"run": (s_end.get(status, {}), o_end.get(status, {})),
                                "after_split": (window(s_end, s_pre), window(o_end, o_pre))}.items():
            if label == "after_split" and split_at is None:
                continue
            fired_s = {k for k, v in sv.items() if v}
            fired_o = {k for k, v in ov.items() if v}
            union = fired_s | fired_o
            common = sorted(fired_s & fired_o)
            errs = [abs(sv[k] - ov[k]) / ov[k] for k in common if ov[k]]
            entry[label] = {
                "fired_simulated": len(fired_s), "fired_observed": len(fired_o),
                "fired_jaccard": (len(fired_s & fired_o) / len(union)) if union else None,
                "median_rel_error_common": statistics.median(errs) if errs else None,
                "only_simulated": sorted(fired_s - fired_o)[:10],
                "only_observed": sorted(fired_o - fired_s)[:10],
            }
        report["statuses"][status] = entry
    report["excluded_observed_entities"] = len(excluded)
    return report


# ── Closed-loop drift detection & Tier-2 residual feedback ───────────────────

DELIVERY_METRICS = frozenset({"topic_rate", "delivery_rate", "deadline_miss_share"})
LATENCY_METRICS = frozenset({"latency_p50", "latency_p95"})


def _summarize_reference(simulated: Any) -> Dict[str, Any]:
    """Summarize either a single simulated trace or a sequence of seed traces (per-entity median)."""
    if isinstance(simulated, TelemetryTrace):
        return summarize(simulated)
    summaries = [summarize(tr) for tr in simulated]
    if len(summaries) == 1:
        return summaries[0]
    return _baseline_reference_summary(summaries)


def calibrate_tolerances(
    simulated: Any,
    baseline_traces: Iterable[TelemetryTrace],
    margin: float = 1.25,
    quantile: float = 0.85,
    min_tolerances: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    """Derive noise-calibrated steady-state tolerances from nominal baseline traces.

    For each metric, collects all per-entity relative errors (or absolute error
    for ``deadline_miss_share``) across *baseline_traces* vs *simulated* (a
    single trace or a sequence of multi-seed traces aggregated by per-entity
    median), takes the *quantile* of the observed error distribution multiplied
    by *margin*, and floors it at ``min_tolerances`` (default ``DEFAULT_TOLERANCES``).
    """
    floors = {**DEFAULT_TOLERANCES, **(min_tolerances or {})}
    s = _summarize_reference(simulated)
    pooled: Dict[str, list] = {m: [] for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")}
    dm_errs: list = []
    for tr in baseline_traces:
        o = summarize(tr)
        for m in pooled:
            pooled[m].extend(v for v in _rel_errors(s[m], o[m]).values() if math.isfinite(v))
        ms, mo = s["deadline_miss_share"], o["deadline_miss_share"]
        if ms is not None and mo is not None:
            dm_errs.append(abs(ms - mo))

    out = dict(floors)
    q_pct = max(0.0, min(100.0, quantile * 100.0))
    for m, vals in pooled.items():
        if vals:
            q_val = percentile(vals, q_pct)
            if q_val is not None:
                out[m] = max(floors[m], round(margin * float(q_val), 4))
    if dm_errs:
        q_dm = percentile(dm_errs, q_pct)
        if q_dm is not None:
            out["deadline_miss_share"] = max(floors["deadline_miss_share"], round(margin * float(q_dm), 4))
    return out


def detect_drift(
    simulated: Any,
    observed: TelemetryTrace,
    tolerances: Optional[Mapping[str, float]] = None,
    min_within_tolerance: float = 0.8,
) -> Dict[str, Any]:
    """Compare a live/staging trace against the digital twin and flag model drift.

    *simulated* may be either a single `TelemetryTrace` or a sequence of
    multi-seed simulated traces (aggregated by per-entity median).
    Tier-2 advisory report: never decides a blocking CI gate. Flags drift when
    any compared steady-state metric has fewer than *min_within_tolerance* of
    its entities within tolerance, or when deadline-miss share exceeds tolerance.
    """
    tol = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    if isinstance(simulated, TelemetryTrace):
        ss = compare_steady_state(simulated, observed, tol)
        s = summarize(simulated)
    else:
        s = _summarize_reference(simulated)
        o_sum = summarize(observed)
        metrics_rep: Dict[str, Any] = {}
        for metric in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95"):
            errs = _rel_errors(s[metric], o_sum[metric])
            vals = list(errs.values())
            metrics_rep[metric] = {
                "n_compared": len(vals),
                "median_rel_error": statistics.median(vals) if vals else None,
                "max_rel_error": max(vals) if vals else None,
                "share_within_tolerance": (sum(1 for v in vals if v <= tol[metric]) / len(vals)
                                           if vals else None),
                "worst": sorted(errs.items(), key=lambda kv: -kv[1])[:5],
                "only_in_simulation": sorted(set(s[metric]) - set(o_sum[metric])),
                "only_observed": sorted(set(o_sum[metric]) - set(s[metric])),
            }
        ms, mo = s["deadline_miss_share"], o_sum["deadline_miss_share"]
        metrics_rep["deadline_miss_share"] = {
            "simulated": ms, "observed": mo,
            "abs_error": abs(ms - mo) if ms is not None and mo is not None else None,
            "within_tolerance": (abs(ms - mo) <= tol["deadline_miss_share"]
                                 if ms is not None and mo is not None else None),
        }
        ss = {"tolerances": tol, "metrics": metrics_rep}
    o = summarize(observed)

    drifted_metrics: list[str] = []
    drifted_topics: Set[str] = set()
    drifted_components: Set[str] = set()

    for metric in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95"):
        m = ss["metrics"][metric]
        share = m.get("share_within_tolerance")
        if share is not None and share < min_within_tolerance:
            drifted_metrics.append(metric)
        errs = _rel_errors(s[metric], o[metric])
        for key, err in errs.items():
            if err > tol[metric]:
                if metric == "delivery_rate" and "|" in key:
                    comp, topic = key.split("|", 1)
                    drifted_components.add(comp)
                    drifted_topics.add(topic)
                else:
                    drifted_topics.add(key)

    dm = ss["metrics"]["deadline_miss_share"]
    if dm.get("within_tolerance") is False:
        drifted_metrics.append("deadline_miss_share")

    mset = set(drifted_metrics)
    return {
        "drifted": bool(drifted_metrics),
        "delivery_drifted": bool(mset & DELIVERY_METRICS),
        "latency_drifted": bool(mset & LATENCY_METRICS),
        "min_within_tolerance": min_within_tolerance,
        "tolerances_used": tol,
        "drifted_metrics": drifted_metrics,
        "drifted_topics": sorted(drifted_topics),
        "drifted_components": sorted(drifted_components),
        "steady_state": ss,
    }


def _baseline_reference_summary(
    summaries: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute per-entity median observed baseline across nominal summaries."""
    ref: Dict[str, Any] = {}
    for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95"):
        by_key: Dict[str, list] = defaultdict(list)
        for s in summaries:
            for k, v in s[m].items():
                if v is not None and math.isfinite(float(v)):
                    by_key[k].append(float(v))
        ref[m] = {k: statistics.median(vs) for k, vs in sorted(by_key.items()) if vs}
    dms = [float(s["deadline_miss_share"]) for s in summaries if s["deadline_miss_share"] is not None]
    ref["deadline_miss_share"] = statistics.median(dms) if dms else None
    return ref


def calibrate_baseline_relative_tolerances(
    baseline_traces: Iterable[TelemetryTrace],
    margin: float = 1.25,
    quantile: float = 0.85,
    min_tolerances: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    """Calibrate steady-state drift tolerances against nominal observed baseline variance.

    Unlike ``calibrate_tolerances`` (which pools raw simulator-vs-observed errors and
    therefore inflates latency tolerances whenever the simulator carries constant
    transport-floor bias), this estimator computes leave-one-out relative errors of
    each nominal baseline run against the median of the remaining baseline runs.
    """
    floors = {**DEFAULT_TOLERANCES, **(min_tolerances or {})}
    summaries = [summarize(tr) for tr in baseline_traces]
    if len(summaries) < 2:
        return dict(floors)

    pooled: Dict[str, list] = {m: [] for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")}
    dm_errs: list = []
    for idx, obs_s in enumerate(summaries):
        others = [s for j, s in enumerate(summaries) if j != idx]
        ref = _baseline_reference_summary(others)
        for m in pooled:
            pooled[m].extend(v for v in _rel_errors(obs_s[m], ref[m]).values() if math.isfinite(v))
        if obs_s["deadline_miss_share"] is not None and ref["deadline_miss_share"] is not None:
            dm_errs.append(abs(obs_s["deadline_miss_share"] - ref["deadline_miss_share"]))

    out = dict(floors)
    q_pct = max(0.0, min(100.0, quantile * 100.0))
    for m, vals in pooled.items():
        if vals:
            q_val = percentile(vals, q_pct)
            if q_val is not None:
                out[m] = max(floors[m], round(margin * float(q_val), 4))
    if dm_errs:
        q_dm = percentile(dm_errs, q_pct)
        if q_dm is not None:
            out["deadline_miss_share"] = max(floors["deadline_miss_share"], round(margin * float(q_dm), 4))
    return out


def detect_baseline_relative_drift(
    baseline_traces: Iterable[TelemetryTrace],
    observed: TelemetryTrace,
    tolerances: Optional[Mapping[str, float]] = None,
    min_within_tolerance: float = 0.8,
) -> Dict[str, Any]:
    """Flag steady-state drift relative to the nominal observed baseline reference.

    Algebraically equivalent to comparing *observed* against a per-entity
    bias-corrected simulator prediction (eliminating constant simulator-to-counterpart
    transport-floor offset while preserving the Eq. (3) 0.80 quorum and family split).
    """
    summaries = [summarize(tr) for tr in baseline_traces]
    ref = _baseline_reference_summary(summaries)
    o = summarize(observed)
    tol = {**DEFAULT_TOLERANCES, **(tolerances or {})}

    drifted_metrics: list[str] = []
    drifted_topics: Set[str] = set()
    drifted_components: Set[str] = set()
    metrics_report: Dict[str, Any] = {}

    for metric in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95"):
        errs = _rel_errors(o[metric], ref[metric])
        vals = list(errs.values())
        share = (sum(1 for v in vals if v <= tol[metric]) / len(vals)) if vals else None
        metrics_report[metric] = {
            "n_compared": len(vals),
            "median_rel_error": statistics.median(vals) if vals else None,
            "max_rel_error": max(vals) if vals else None,
            "share_within_tolerance": share,
            "worst": sorted(errs.items(), key=lambda kv: -kv[1])[:5],
        }
        if share is not None and share < min_within_tolerance:
            drifted_metrics.append(metric)
        for key, err in errs.items():
            if err > tol[metric]:
                if metric == "delivery_rate" and "|" in key:
                    comp, topic = key.split("|", 1)
                    drifted_components.add(comp)
                    drifted_topics.add(topic)
                else:
                    drifted_topics.add(key)

    mr, mo = ref["deadline_miss_share"], o["deadline_miss_share"]
    dm_err = abs(mo - mr) if mr is not None and mo is not None else None
    dm_ok = (dm_err <= tol["deadline_miss_share"]) if dm_err is not None else None
    metrics_report["deadline_miss_share"] = {
        "reference": mr, "observed": mo, "abs_error": dm_err, "within_tolerance": dm_ok,
    }
    if dm_ok is False:
        drifted_metrics.append("deadline_miss_share")

    mset = set(drifted_metrics)
    return {
        "drifted": bool(drifted_metrics),
        "delivery_drifted": bool(mset & DELIVERY_METRICS),
        "latency_drifted": bool(mset & LATENCY_METRICS),
        "min_within_tolerance": min_within_tolerance,
        "tolerances_used": tol,
        "drifted_metrics": drifted_metrics,
        "drifted_topics": sorted(drifted_topics),
        "drifted_components": sorted(drifted_components),
        "steady_state": {"tolerances": tol, "metrics": metrics_report},
    }


def diagnose_fault_residuals(
    simulated_impact: Mapping[str, float],
    observed_impact: Mapping[str, float],
    simulated_stalled: Optional[Iterable[str]] = None,
    observed_stalled: Optional[Iterable[str]] = None,
    observed_trace: Optional[TelemetryTrace] = None,
    current_profile: Optional[Any] = None,
    impact_tol: float = 0.15,
) -> Dict[str, Any]:
    """Diagnose Tier-1 vs Tier-2 fault-response residuals and propose profile updates.

    Inspects stall-set mismatches (re-inferring trigger policies from
    *observed_trace* when available) and large per-component impact residuals.
    """
    from saag.simulation.calibration import infer_trigger_policy

    fr = compare_fault_response(
        simulated_impact, observed_impact, simulated_stalled, observed_stalled
    )
    common = sorted(set(simulated_impact) & set(observed_impact))
    residuals = {c: round(float(simulated_impact[c]) - float(observed_impact[c]), 6) for c in common}
    large = {c: r for c, r in residuals.items() if abs(r) > impact_tol}
    mean_res = statistics.fmean(residuals.values()) if residuals else None

    suspect_policies = sorted(
        set(fr.get("stalled_only_in_simulation", ()))
        | set(fr.get("stalled_only_observed", ()))
    )
    existing_policies = getattr(current_profile, "trigger_policy", None) or {}
    policy_updates: Dict[str, str] = {}
    if observed_trace is not None and suspect_policies:
        for app in suspect_policies:
            inferred, _ = infer_trigger_policy(observed_trace, app)
            if inferred is not None and existing_policies.get(app) != inferred:
                policy_updates[app] = inferred

    needs_recal = bool(policy_updates or suspect_policies or large)
    return {
        "needs_recalibration": needs_recal,
        "policy_updates": policy_updates,
        "suspect_policies": suspect_policies,
        "large_impact_residuals": large,
        "mean_impact_residual": round(mean_res, 6) if mean_res is not None else None,
        "fault_response": fr,
    }


def apply_residual_feedback(profile: Any, diagnosis: Mapping[str, Any]) -> Any:
    """Return a copy of *profile* with Tier-2 diagnosed policy updates applied."""
    import copy

    updated = copy.deepcopy(profile)
    updates = diagnosis.get("policy_updates") or {}
    for app, policy in sorted(updates.items()):
        updated.trigger_policy[app] = policy
    prov = dict(getattr(updated, "provenance", None) or {})
    history = list(prov.get("residual_feedback_updates", []))
    if updates:
        history.append(dict(updates))
    prov["residual_feedback_updates"] = history
    updated.provenance = prov
    return updated

