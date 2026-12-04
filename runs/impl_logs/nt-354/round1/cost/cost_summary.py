"""Summarise the CPU cost runs of NT-354 repair round 1 (cost_runs.sh) into a table: per run and per arm, the trace time,
the first step (graph build), the probed steps (3, 6, 9) and the unprobed steps after the first."""
import glob
import json
import statistics as st

rows, arms = [], {}
for path in sorted(glob.glob("cost_*.json")):
    tag = path[5:-5]
    d = json.load(open(path))
    s = d["step_s"]
    probed = set(d["probed_steps"])
    pr = [s[k - 1] for k in sorted(probed)]
    un = [s[k] for k in range(1, len(s)) if (k + 1) not in probed]
    arm = tag.rstrip("0123456789")
    arms.setdefault(arm, {"trace": [], "first": [], "probed": [], "unprobed": []})
    a = arms[arm]
    a["trace"].append(d["trace_s"]); a["first"].append(s[0]); a["probed"] += pr; a["unprobed"] += un
    rows.append(f"| {tag} | {d['trace_s']:.1f} | {s[0]:.1f} | {', '.join(f'{x:.2f}' for x in pr) or '-'} | "
                f"{st.median(un):.3f} ({min(un):.3f}-{max(un):.3f}) |")
print("gru_attention, batch 64, 10 steps, PROBE_EVERY 3 (probed steps 3, 6, 9); CPU (CUDA_VISIBLE_DEVICES=-1), runs in the")
print("order old1, new1, off1, old2, new2 on a machine shared with other sessions' suites: indicative, not a D-018 number.")
print("old = e3c679a5 (tape.jacobian: one forward pass, gather rows); new = nt-354c (one forward pass and one VJP per row);")
print("off = nt-354c with PROBE_GRADIENTS off. Seconds.\n")
print("| run | trace | first step | probed steps | unprobed steps, median (min-max) |")
print("|---|---|---|---|---|")
print("\n".join(rows))
print("\n| arm | trace, median | first step, median | probed, median (n) | unprobed, median (n) |")
print("|---|---|---|---|---|")
for arm, a in arms.items():
    pm = f"{st.median(a['probed']):.2f} ({len(a['probed'])})" if a["probed"] else "-"
    print(f"| {arm} | {st.median(a['trace']):.1f} | {st.median(a['first']):.1f} | {pm} | "
          f"{st.median(a['unprobed']):.3f} ({len(a['unprobed'])}) |")
