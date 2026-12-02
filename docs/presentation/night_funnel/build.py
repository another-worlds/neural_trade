"""Build presentations/7_night_funnel.html: the first night under the funnel (D-072), for the owner (Russian).

Reads runs/experiments/funnel_night_v1/cpu/summary_*.json (the CPU branch) and, when present, the GPU branch's
result_stage2.json, result_stage3.json, rejudge_nt032.json, baselines_setB.json, result_attrib.json, and the lead's
checks after the night, speed_cells.json and let_delta_raw.json. Style and chart helpers come from
../strategy_vision/template.html at build time.

    C:/Users/Step/miniforge3/envs/nt/python docs/presentation/night_funnel/build.py
"""
import json
import re
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SV = HERE.parent / "strategy_vision"
EXP = REPO / "runs" / "experiments" / "funnel_night_v1"
OUT = REPO / "presentations" / "7_night_funnel.html"


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def gpu_data():
    """The GPU branch, straight from the analysis outputs (REPORT.md cites the same files): stage 2 and 3 paired
    differences (analyze.py), the NT-032 re-judgement (rejudge_nt032.py: the lead's correction of the experimenter's
    verdict rule), the set-B baselines (baselines_setB.py) and, once it exists, the attribution screen."""
    need = [EXP / n for n in ("result_stage2.json", "result_stage3.json", "rejudge_nt032.json", "baselines_setB.json")]
    if not all(p.exists() for p in need):
        return None
    s2, s3, rj, base = (load(p) for p in need)
    opt = {k: (load(EXP / f) if (EXP / f).exists() else None)
           for k, f in (("attrib", "result_attrib.json"), ("speed", "speed_cells.json"), ("let", "let_delta_raw.json"))}
    hours = {k: driver_hours(EXP / f"driver_{k}.log") for k in ("stage2", "stage3")}
    if (EXP / "driver_attrib.log").exists():
        hours["attrib"] = driver_hours(EXP / "driver_attrib.log", r"^(\S+) (?:fold \S+ launching|attrib finished)")
    return {"stage2": {a: s2[a] for a in ("skipfix", "hygiene")}, "finalist": s2["finalist"], "stage3": s3["hygiene"],
            "rejudge": rj["gpu"], "baselines": base, **opt, "gpu_hours": hours}


def driver_hours(path, pattern=r"^(\S+) \S+ (?:launching cell|done)"):
    """GPU hours from a driver log: the first launch line to the last line ('done' or 'finished')."""
    stamps = re.findall(pattern, path.read_text(encoding="utf-8"), re.M)
    t0, t1 = (datetime.fromisoformat(s) for s in (stamps[0], stamps[-1]))
    return round((t1 - t0).total_seconds() / 3600, 2)


def main():
    page_sv = (SV / "template.html").read_text(encoding="utf-8")
    style = re.search(r"<style>(.*?)</style>", page_sv, re.S).group(1)
    helpers = page_sv[page_sv.index('const NS = "http://www.w3.org/2000/svg";'):page_sv.index("const RENDER = {};")]
    c = EXP / "cpu"
    rj = EXP / "rejudge_nt032.json"
    confirm = load(c / "summary_confirm.json")["hypotheses"]
    if rj.exists():  # the NT-032 rule (lower bound >= minimum effect) replaces the CPU SPEC's weaker rule (REPORT.md)
        for h, v in load(rj)["cpu"].items():
            confirm[h]["verdict_spec"] = confirm[h]["verdict"]
            confirm[h]["verdict"] = v["verdict"]
    data = {"screen": load(c / "summary_cpu.json")["paired"],            # model -> target -> group -> stats
            "attribution": load(c / "summary_attribution.json")["paired"],  # target -> comparison -> stats
            "confirm": confirm,                                              # H1..H4 -> stats and verdict
            "families": load(c / "summary_families.json"),                   # alone / drop / reach
            "gpu": gpu_data()}
    page = (HERE / "template.html").read_text(encoding="utf-8")
    for marker in ("/*__STYLE__*/", "/*__HELPERS__*/", "/*__DATA__*/{}"):
        if page.count(marker) != 1:
            raise SystemExit(f"template.html must contain {marker} exactly once")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    OUT.write_text(page.replace("/*__STYLE__*/", style).replace("/*__HELPERS__*/", helpers).replace("/*__DATA__*/{}", blob),
                   encoding="utf-8")
    print(f"{OUT.relative_to(REPO)}: {OUT.stat().st_size / 1024:.0f} KB; gpu part {'present' if data['gpu'] else 'pending'}")


if __name__ == "__main__":
    main()
