# usage: run.sh <worktree-src> <mode> <nseq> <epochs> <outdir> [json] 
export PYTHONPATH="$1" PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
shift
C:/Users/Step/miniforge3/envs/nt/python D:/Разобрать/nt/nt_340/runs/impl_logs/nt-340/profile_probe.py "$@"
