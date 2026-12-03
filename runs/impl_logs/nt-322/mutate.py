"""NT-322: apply one of qa-deep's NT-307 mutations (D:/Разобрать/nt/nt_qa/nt307q/mutate.py, same strings) to a
worktree. Exact-once string replace; revert with ``git checkout -- src``.

    python mutate.py <worktree> <name>      # names: c2_batch_stats_not_frozen, a3_trainer_lastclose_shift,
                                            #        a5_screen_prepare_val_closes
"""
import sys
from pathlib import Path

DS = "src/neural_trade/models/layers/direction_skip.py"
TR = "src/neural_trade/training/trainer.py"
SC = "src/neural_trade/experiments/screen.py"

M = {
    "c2_batch_stats_not_frozen": (DS, "        return (inputs - self.mean) / self.std\n",
                                  "        m = tf.reduce_mean(inputs, axis=0)\n"
                                  "        s = tf.maximum(tf.math.reduce_std(inputs, axis=0), 1e-3)\n"
                                  "        return (inputs - m) / s\n"),
    "a3_trainer_lastclose_shift": (TR, "    fit_direction_skip(base_model, cfg, X_train_seq, y_train, last_close_train)\n",
                                   "    fit_direction_skip(base_model, cfg, X_train_seq, y_train,\n"
                                   "                       np.roll(last_close_train, -5))\n"),
    "a5_screen_prepare_val_closes": (SC, "X_train=X_train_seq, last_close_train=last_close_train)",
                                     "X_train=X_train_seq, last_close_train=np.resize(val_block['last_close'], "
                                     "last_close_train.shape))"),
}

wt = Path(sys.argv[1])
for name in sys.argv[2:]:
    rel, old, new = M[name]
    p = wt / rel
    s = p.read_text(encoding="utf-8")
    assert s.count(old) == 1, (name, s.count(old))
    p.write_bytes(s.replace(old, new).encode("utf-8"))
    print("applied", name, "->", rel)
