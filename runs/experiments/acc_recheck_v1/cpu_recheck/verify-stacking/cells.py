import glob
import os

CAP = "D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1"
LP = "D:/Разобрать/nt/neural_trade/runs/scenarios/loss_prune_v1"


def cap_cells(arm="control"):
    out = {}
    for f in (-96, -95, -94, -93, -92):
        ds = sorted(glob.glob(f"{CAP}/*-{arm}__f{f}__s0"))
        ds = [d for d in ds if os.path.exists(os.path.join(d, "predictions_oos.npz"))]
        out[f"cap{f}"] = ds[0]   # gru_small f-93 has two; first one (earliest)
    return out


LP_CONTROL = {
    "lp-39": f"{LP}/20260930T225637Z-fb840fd-6fc821bd-control__f-39__s0",
    "lp-38": f"{LP}/20260930T230540Z-fb840fd-9bd6073c-control__f-38__s0",
    "lp-37": f"{LP}/20260930T231622Z-fb840fd-3ee2ce56-control__f-37__s0",
    "lp-36": f"{LP}/20260930T232532Z-fb840fd-f2ddc1ec-control__f-36__s0",
    "lp-35": f"{LP}/20260930T234243Z-fb840fd-f1fd90cf-control__f-35__s0",
}


def lp_cells(arm="control"):
    if arm == "control":
        return dict(LP_CONTROL)
    out = {}
    rerun = "D:/Разобрать/nt/neural_trade/runs/loss_prune_v1_ece0_f39_rerun/scenarios/loss_prune_v1"
    for f in (-39, -38, -37, -36, -35):
        ds = glob.glob(f"{LP}/*-{arm}__f{f}__s0") + glob.glob(f"{rerun}/*-{arm}__f{f}__s0")
        ds = sorted(ds, key=os.path.basename)
        ds = [d for d in ds if os.path.exists(os.path.join(d, "predictions_oos.npz"))]
        out[f"lp{f}"] = ds[-1]  # latest (re-run replaces the suspect/missing cell)
    return out


def control_cells():
    d = cap_cells("control")
    d.update(LP_CONTROL)
    return d
