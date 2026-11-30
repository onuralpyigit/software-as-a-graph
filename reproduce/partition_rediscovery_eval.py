#!/usr/bin/env python3
"""
Experiment E1: Multi-scenario Cyclone DDS partition rediscovery lag & closed-loop I_dyn fix.

Addresses two open gaps from PEER_REVIEW.md (M3) and Study 2's unexecuted descriptive analysis:
  1. Measures post-partition Cyclone DDS peer rediscovery lag across 7 Docker topologies
     (including ``data/network/atm_two_tier_system.json``, which exercises NetworkDevice
     switch crashes and Rule 7) with archived traces.
  2. Verifies the lease-expiry mechanism on 2 topologies (tiny_system, atm) by comparing
     a 10 s partition under a 1 s liveliness lease (peers expire -> rediscovery lag) against
     a 3 s partition under a 10 s liveliness lease (peers stay live -> immediate resume).
  3. Closes the twin loop out-of-sample: calibrates ``rediscovery_delay_s`` strictly from
     2 training topologies (tiny_system, atm) and evaluates unpatched I_dyn (tau=0) vs.
     closed-loop I_dyn (tau=tau_hat) on the 5 held-out topologies for post-partition
     delivery-loss error |I_dyn - I_obs| and post-heal recovery-time error.

Usage:
    python3 reproduce/partition_rediscovery_eval.py --mode docker
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reproduce.calibration_drift_eval import resolve_scenario_path  # noqa: E402
from saag.core.graph_io import load_graph  # noqa: E402
from saag.simulation.calibration import (  # noqa: E402
    TelemetryCalibrator,
    TelemetryTrace,
    estimate_rediscovery_lag,
)
from saag.simulation.message_flow_simulator import MessageFlowSimulator  # noqa: E402
from saag.simulation.runtime.faults import FaultSpec, RuntimeFaultMode  # noqa: E402
from saag.testbed import orchestrate, study  # noqa: E402
from saag.testbed.collect import load_run  # noqa: E402
from saag.testbed.compose import write_testbed  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402
from saag.validation.fidelity import observed_impact  # noqa: E402

logging.disable(logging.WARNING)

TRAIN_SCENARIOS = ("tiny_system", "atm")
HELDOUT_SCENARIOS = (
    "atm_two_tier",
    "healthcare",
    "realworld_autoware_ros2",
    "realworld_edgex",
    "realworld_homeassistant",
)
LEASE_CHECK_SCENARIOS = ("tiny_system", "atm")
BASE_SEED = 20261130


def _scenario_path(name: str) -> Path:
    if name == "atm_two_tier":
        return ROOT / "data" / "network" / "atm_two_tier_system.json"
    return resolve_scenario_path(name)


def _pick_partition_spec(
    name: str, plan: Dict[str, Any], start_s: float, dur_s: float
) -> Tuple[List[FaultSpec], List[str], bool, str]:
    """Return (faults, isolated_hosts, network_gating, target_label)."""
    if name == "atm_two_tier":
        # Transient crash of switch SW0 isolates its attached hosts via NetworkDevice gating.
        graph = load_graph(_scenario_path(name))
        iso = sorted(
            nbr for nbr in set(graph.predecessors("SW0")) | set(graph.successors("SW0"))
            if graph.nodes[nbr].get("type") == "Node"
        )
        return (
            [FaultSpec("SW0", RuntimeFaultMode.TRANSIENT_CRASH, start_s=start_s, duration_s=dur_s)],
            iso,
            True,
            "SW0",
        )
    # Isolate the highest-traffic host that has cross-host traffic.
    loads = study.host_loads(plan)
    hosts_ranked = sorted(loads.keys(), key=lambda h: (-loads[h], h))
    target_host = hosts_ranked[0]
    for h in hosts_ranked:
        # Ensure at least one cross-host topic exists involving h
        h_apps = set(plan["hosts"][h]["apps"])
        has_cross = False
        for t, tspec in plan["topics"].items():
            pubs = set(tspec.get("publishers", []))
            subs = {a for a, aspec in plan["apps"].items() if t in aspec.get("subscribes", [])}
            if (pubs & h_apps and subs - h_apps) or (subs & h_apps and pubs - h_apps):
                has_cross = True
                break
        if has_cross:
            target_host = h
            break
    other_hosts = [h for h in sorted(plan["hosts"]) if h != target_host]
    faults = [
        FaultSpec(
            f"{target_host}|{oh}",
            RuntimeFaultMode.LINK_FLAP,
            start_s=start_s,
            duration_s=dur_s,
            params={"deterministic": True},
        )
        for oh in other_hosts
    ]
    return faults, [target_host], False, target_host


def _archive_telemetry(tb_dir: Path, archive_dir: Path) -> None:
    archive_dir.mkdir(parents=True, exist_ok=True)
    for f in (tb_dir / "telemetry").glob("*.jsonl"):
        shutil.copy2(f, archive_dir / f.name)
    if (tb_dir / "run.json").exists():
        shutil.copy2(tb_dir / "run.json", archive_dir / "run.json")


def _run_sim_partition(
    graph: Any,
    plan: Dict[str, Any],
    faults: List[FaultSpec],
    duration_s: float,
    liveliness_lease_s: float,
    network_gating: bool,
    rediscovery_delay_s: float,
    seed: int = 42,
) -> TelemetryTrace:
    res = MessageFlowSimulator(
        graph,
        duration=duration_s,
        seed=seed,
        faults=faults,
        behavior_model="open_loop",
        deployment_model="stations",
        qos_semantics="dds",
        rng_streams="per_process",
        replica_aware=True,
        target_utilization=plan["target_utilization"],
        liveliness_lease_s=liveliness_lease_s,
        network_gating=network_gating,
        rediscovery_delay_s=rediscovery_delay_s,
        record_events=True,
    ).run()
    return TelemetryTrace.from_records(res.events, start_s=0.0, end_s=duration_s)


def _post_partition_delivery_loss(
    trace: TelemetryTrace,
    plan: Dict[str, Any],
    isolated_hosts: List[str],
    warmup_s: float,
    part_start_s: float,
    part_end_s: float,
) -> Dict[str, float]:
    """Compute cross-partition delivery rate before partition vs. in [part_start, end] window."""
    iso = set(isolated_hosts)
    hosts_of = {a: set(spec.get("hosts") or ()) for a, spec in plan["apps"].items()}
    pre_deliv = post_deliv = 0
    for e in trace.events:
        if e["kind"] != "deliver":
            continue
        pub, app = e.get("publisher"), e.get("app")
        if not pub or not app:
            continue
        ph, sh = hosts_of.get(pub, set()), hosts_of.get(app, set())
        if not ph or not sh:
            continue
        p_iso = bool(ph & iso) and ph <= iso
        s_iso = bool(sh & iso) and sh <= iso
        if p_iso == s_iso:
            continue
        t = float(e["t"])
        if warmup_s <= t < part_start_s:
            pre_deliv += 1
        elif t >= part_start_s:
            post_deliv += 1
    pre_span = max(part_start_s - warmup_s, 1e-9)
    post_span = max(trace.end_s - part_start_s, 1e-9)
    pre_rate = pre_deliv / pre_span
    post_rate = post_deliv / post_span
    rel_loss = (pre_rate - post_rate) / pre_rate if pre_rate > 0 else 0.0
    # Effective outage duration inferred from missing cross-partition deliveries
    eff_outage_s = rel_loss * post_span
    return {
        "pre_rate_hz": round(pre_rate, 3),
        "post_rate_hz": round(post_rate, 3),
        "cross_rel_loss": round(rel_loss, 5),
        "effective_outage_s": round(eff_outage_s, 3),
    }


def run_partition_condition(
    name: str,
    mode: str,
    duration_s: float,
    warmup_s: float,
    part_start_s: float,
    part_dur_s: float,
    liveliness_lease_s: float,
    reps: int,
    out_dir: Path,
    tag: str,
) -> Dict[str, Any]:
    src = _scenario_path(name)
    graph = load_graph(src)
    plan_probe = build_deployment(src, open_loop=True, qos_semantics="dds", liveliness_lease_s=liveliness_lease_s)
    faults, isolated_hosts, net_gating, target_label = _pick_partition_spec(
        name, plan_probe, part_start_s, part_dur_s
    )
    plan = build_deployment(
        src,
        open_loop=True,
        qos_semantics="dds",
        liveliness_lease_s=liveliness_lease_s,
        network_gating=net_gating,
    )
    plan["source_scenario"] = str(src)
    tb_dir = write_testbed(plan, out_dir / name / f"tb_{tag}", duration_s, seed=BASE_SEED)
    part_end_s = part_start_s + part_dur_s
    subs = study.subscribers_of(plan)

    rep_rows = []
    for r in range(reps):
        orchestrate.run(tb_dir, duration_s, faults, mode=mode, seed=BASE_SEED + 10 * r)
        _archive_telemetry(tb_dir, out_dir / name / f"archive_{tag}_rep{r}")
        obs = load_run(tb_dir)
        lag_est = estimate_rediscovery_lag(
            obs, part_start_s, part_end_s, isolated_hosts, plan, warmup_s=warmup_s
        )
        cross = _post_partition_delivery_loss(obs, plan, isolated_hosts, warmup_s, part_start_s, part_end_s)
        # Overall impact (no failed components, since hosts stay alive)
        i_obs = observed_impact(obs, subs, target_label, part_start_s, warmup_s=warmup_s, failed=[])
        rep_rows.append({
            "rep": r,
            "rediscovery_lag_s": lag_est["rediscovery_delay_s"],
            "n_cross_streams_pre": lag_est["n_cross_streams_pre"],
            "n_resumed": lag_est["n_resumed"],
            "min_lag_s": lag_est["min_lag_s"],
            "max_lag_s": lag_est["max_lag_s"],
            "i_obs": round(i_obs, 5),
            **cross,
        })

    lags = [x["rediscovery_lag_s"] for x in rep_rows if x["rediscovery_lag_s"] is not None]
    eff_outs = [x["effective_outage_s"] for x in rep_rows]
    rel_losses = [x["cross_rel_loss"] for x in rep_rows]
    i_obs_vals = [x["i_obs"] for x in rep_rows]

    return {
        "scenario": name,
        "tag": tag,
        "target": target_label,
        "isolated_hosts": isolated_hosts,
        "network_gating": net_gating,
        "liveliness_lease_s": liveliness_lease_s,
        "partition_start_s": part_start_s,
        "partition_dur_s": part_dur_s,
        "partition_end_s": part_end_s,
        "duration_s": duration_s,
        "reps": rep_rows,
        "median_lag_s": round(statistics.median(lags), 3) if lags else None,
        "median_cross_rel_loss": round(statistics.median(rel_losses), 5),
        "median_effective_outage_s": round(statistics.median(eff_outs), 3),
        "median_i_obs": round(statistics.median(i_obs_vals), 5),
    }


def evaluate_closed_loop(
    row: Dict[str, Any], tau_hat: float, warmup_s: float
) -> Dict[str, Any]:
    name = row["scenario"]
    src = _scenario_path(name)
    graph = load_graph(src)
    plan = build_deployment(
        src,
        open_loop=True,
        qos_semantics="dds",
        liveliness_lease_s=row["liveliness_lease_s"],
        network_gating=row["network_gating"],
    )
    faults, isolated_hosts, net_gating, target_label = _pick_partition_spec(
        name, plan, row["partition_start_s"], row["partition_dur_s"]
    )
    subs = study.subscribers_of(plan)

    def _sim_metrics(redisc_s: float) -> Dict[str, float]:
        tr = _run_sim_partition(
            graph, plan, faults, row["duration_s"], row["liveliness_lease_s"],
            net_gating, rediscovery_delay_s=redisc_s, seed=42,
        )
        lag = estimate_rediscovery_lag(
            tr, row["partition_start_s"], row["partition_end_s"],
            isolated_hosts, plan, warmup_s=warmup_s,
        )["rediscovery_delay_s"]
        cross = _post_partition_delivery_loss(
            tr, plan, isolated_hosts, warmup_s, row["partition_start_s"], row["partition_end_s"]
        )
        imp = observed_impact(tr, subs, target_label, row["partition_start_s"], warmup_s=warmup_s, failed=[])
        return {
            "sim_lag_s": round(lag, 3) if lag is not None else None,
            "sim_cross_rel_loss": cross["cross_rel_loss"],
            "sim_effective_outage_s": cross["effective_outage_s"],
            "sim_i_dyn": round(imp, 5),
            "abs_cross_loss_err": round(abs(cross["cross_rel_loss"] - row["median_cross_rel_loss"]), 5),
            "abs_outage_err_s": round(abs(cross["effective_outage_s"] - row["median_effective_outage_s"]), 3),
            "abs_i_dyn_err": round(abs(imp - row["median_i_obs"]), 5),
        }

    unpatched = _sim_metrics(0.0)
    patched = _sim_metrics(tau_hat)
    return {"unpatched_tau0": unpatched, "closed_loop_tau_hat": patched}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("docker", "local"), default="docker")
    ap.add_argument("--duration", type=float, default=55.0)
    ap.add_argument("--warmup", type=float, default=5.0)
    ap.add_argument("--part-start", type=float, default=20.0)
    ap.add_argument("--part-dur", type=float, default=10.0)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "partition_rediscovery")
    args = ap.parse_args()

    t0 = time.time()
    args.output.mkdir(parents=True, exist_ok=True)

    # 1. Long partition (10 s > 1 s lease) across train + held-out topologies
    long_results: Dict[str, Any] = {}
    for name in TRAIN_SCENARIOS + HELDOUT_SCENARIOS:
        row = run_partition_condition(
            name, args.mode, args.duration, args.warmup,
            args.part_start, args.part_dur, liveliness_lease_s=1.0,
            reps=args.reps, out_dir=args.output, tag="long_lease1s",
        )
        long_results[name] = row
        print(
            f"[E1 long] {name}: lag={row['median_lag_s']} s, "
            f"eff_outage={row['median_effective_outage_s']} s, "
            f"cross_loss={row['median_cross_rel_loss']:.4f}",
            flush=True,
        )

    # 2. Lease-expiry mechanism check: short partition (3 s) < 10 s lease
    lease_check: Dict[str, Any] = {}
    for name in LEASE_CHECK_SCENARIOS:
        row = run_partition_condition(
            name, args.mode, args.duration, args.warmup,
            args.part_start, part_dur_s=3.0, liveliness_lease_s=10.0,
            reps=args.reps, out_dir=args.output, tag="short3s_lease10s",
        )
        lease_check[name] = row
        print(
            f"[E1 lease-check] {name}: 3s cut / 10s lease -> lag={row['median_lag_s']} s "
            f"(vs 10s cut / 1s lease: {long_results[name]['median_lag_s']} s)",
            flush=True,
        )

    # 3. Calibrate tau_hat strictly from TRAIN_SCENARIOS (no leakage into HELDOUT)
    train_lags = [
        long_results[n]["median_lag_s"]
        for n in TRAIN_SCENARIOS
        if long_results[n]["median_lag_s"] is not None
    ]
    tau_hat = round(statistics.median(train_lags), 3) if train_lags else 0.0

    closed_loop: Dict[str, Any] = {}
    for name in TRAIN_SCENARIOS + HELDOUT_SCENARIOS:
        cl = evaluate_closed_loop(long_results[name], tau_hat, args.warmup)
        closed_loop[name] = cl
        u_err = cl["unpatched_tau0"]["abs_cross_loss_err"]
        p_err = cl["closed_loop_tau_hat"]["abs_cross_loss_err"]
        u_out = cl["unpatched_tau0"]["abs_outage_err_s"]
        p_out = cl["closed_loop_tau_hat"]["abs_outage_err_s"]
        split = "TRAIN" if name in TRAIN_SCENARIOS else "HELDOUT"
        print(
            f"[E1 closed-loop {split}] {name}: cross_loss_err {u_err:.4f} -> {p_err:.4f} | "
            f"outage_err {u_out:.2f}s -> {p_out:.2f}s",
            flush=True,
        )

    heldout_u_loss = [closed_loop[n]["unpatched_tau0"]["abs_cross_loss_err"] for n in HELDOUT_SCENARIOS]
    heldout_p_loss = [closed_loop[n]["closed_loop_tau_hat"]["abs_cross_loss_err"] for n in HELDOUT_SCENARIOS]
    heldout_u_out = [closed_loop[n]["unpatched_tau0"]["abs_outage_err_s"] for n in HELDOUT_SCENARIOS]
    heldout_p_out = [closed_loop[n]["closed_loop_tau_hat"]["abs_outage_err_s"] for n in HELDOUT_SCENARIOS]
    all_lags = [long_results[n]["median_lag_s"] for n in TRAIN_SCENARIOS + HELDOUT_SCENARIOS if long_results[n]["median_lag_s"] is not None]

    summary = {
        "wall_s": round(time.time() - t0, 2),
        "train_scenarios": list(TRAIN_SCENARIOS),
        "heldout_scenarios": list(HELDOUT_SCENARIOS),
        "tau_hat_s": tau_hat,
        "all_scenarios_median_lag_s": round(statistics.median(all_lags), 3) if all_lags else None,
        "all_scenarios_lag_range_s": [min(all_lags), max(all_lags)] if all_lags else None,
        "heldout_summary": {
            "n_heldout": len(HELDOUT_SCENARIOS),
            "improved_cross_loss": sum(p < u for p, u in zip(heldout_p_loss, heldout_u_loss)),
            "median_cross_loss_err_unpatched": round(statistics.median(heldout_u_loss), 5),
            "median_cross_loss_err_closed_loop": round(statistics.median(heldout_p_loss), 5),
            "median_outage_err_s_unpatched": round(statistics.median(heldout_u_out), 3),
            "median_outage_err_s_closed_loop": round(statistics.median(heldout_p_out), 3),
        },
        "long_partition": long_results,
        "lease_mechanism_check": lease_check,
        "closed_loop_eval": closed_loop,
    }
    out_file = args.output / "results.json"
    out_file.write_text(json.dumps(summary, indent=2))
    print(f"Saved E1 results to {out_file} (wall={summary['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
