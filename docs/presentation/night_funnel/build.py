"""Build presentations/7_night_funnel.html: the first night under the funnel (D-072), for the owner (Russian).

Reads runs/experiments/funnel_night_v1/cpu/summary_*.json (the CPU branch) and, when present,
runs/experiments/funnel_night_v1/gpu_summary.json (the GPU branch, written by the lead from the experimenter's
REPORT). Style and chart helpers come from ../strategy_vision/template.html at build time.

    C:/Users/Step/miniforge3/envs/nt/python docs/presentation/night_funnel/build.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SV = HERE.parent / "strategy_vision"
EXP = REPO / "runs" / "experiments" / "funnel_night_v1"
OUT = REPO / "presentations" / "7_night_funnel.html"


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    page_sv = (SV / "template.html").read_text(encoding="utf-8")
    style = re.search(r"<style>(.*?)</style>", page_sv, re.S).group(1)
    helpers = page_sv[page_sv.index('const NS = "http://www.w3.org/2000/svg";'):page_sv.index("const RENDER = {};")]
    c = EXP / "cpu"
    gpu_path = EXP / "gpu_summary.json"
    data = {"screen": load(c / "summary_cpu.json")["paired"],            # model -> target -> group -> stats
            "attribution": load(c / "summary_attribution.json")["paired"],  # target -> comparison -> stats
            "confirm": load(c / "summary_confirm.json")["hypotheses"],       # H1..H4 -> stats and verdict
            "families": load(c / "summary_families.json"),                   # alone / drop / reach
            "gpu": load(gpu_path) if gpu_path.exists() else None}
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
