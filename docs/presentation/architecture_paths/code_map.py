"""Section 4.1's code panel (owner request 2026-12-02): for every block of the original network and every depth level,
pseudocode plus real code snippets, a preliminary code-level analysis of levels 0-4.

``SNIPS`` names code fragments by anchors, never by line numbers: ``start`` and ``end`` are regexes (``end`` inclusive,
searched from the start line on) or ``n`` lines from the start. ``ref`` is a git revision (the original network is
``model.py`` on master 7002a716) or None for the working tree; ``cell`` picks the first code cell of a notebook whose
source matches it. ``mark`` regexes highlight lines: the original's defects, today's fixes, the lines that matter.
The builder (build.py ``code_data``) extracts them at build time and stops with an error when an anchor is missing,
so the page cannot quote code that is no longer there.

``ENTRIES[block]`` lists the levels at which a block has content (level 0 is the original and today). ``code`` says
what exists: ``src`` (in the package), ``part`` (part of it in the package), ``proto`` (a prototype or a CPU research
script, not in the package) or ``none``. ``ADDS[(level, i)]`` gives the same for the i-th new component that 4.1's
side panel lists at that level. Pseudocode is in Russian, for the owner.
"""
ORIG = "7002a716"
NIGHT = "runs/experiments/funnel_night_v1/cpu"
WF = "docs/research/2026-09-29-window-free-plan/A"
L_ORIG, L_TODAY, L_NIGHT, L_PROTO = "исходная · master 7002a71", "сегодня", "ночной CPU-отсев", "прототип безоконной модели"


def S(label, path, start, *, end=None, n=None, ref=None, mark=(), cell=None):
    return dict(label=label, path=path, start=start, end=end, n=n, ref=ref, mark=list(mark), cell=cell)


SNIPS = {
    # --- input
    "in_orig": S(L_ORIG, "model.py", r"# Scale input sequences for better normalization", ref=ORIG,
                 end=r"X_test_seq_scaled = input_scaler\.transform", mark=[r"input_scaler = StandardScaler\(\)"]),
    "in_today": S(L_TODAY, "src/neural_trade/data/scaling.py", r"for j, name in enumerate\(self\.input_series\):",
                  end=r"out\[\.\.\., j\] = \(X\[\.\.\., j\] - lc\) / self\.scale", mark=[r"- lc\) / self\.scale"]),
    "in_scalefree": S(L_NIGHT, f"{NIGHT}/night_cpu_screens.py", r"^stretch = ", n=1, mark=[r"^stretch"]),
    # --- indicators
    "ind_orig": S(L_ORIG, "model.py", r"        for logit in self\.alpha_vars_ma:", ref=ORIG, end=r"            idx \+= 1",
                  mark=[r"logit_boosted = logit \+ tf\.stop_gradient"]),
    "ind_today": S(L_TODAY, "src/neural_trade/models/layers/learnable_indicators.py", r"# Correct STE gradient trick",
                   end=r"combined = logit_for_alpha \+ meta_adjust", mark=[r"logit_for_alpha = \(self\.grad_multiplier",
                                                                          r"tf\.stop_gradient\(\(self\.grad_multiplier"]),
    "ind_stretch": S(L_NIGHT, f"{NIGHT}/night_cpu_screens.py", r"^stretch = ", end=r"^rng60 = ", mark=[r"^stretch"]),
    "ind_fitlr": S(L_NIGHT, f"{NIGHT}/night_cpu_screens.py", r"^def fit_lr", end=r"return lambda Z: lr\.decision_function"),
    "ind_kernel_doc": S(L_PROTO, f"{WF}/kernel.py", r'^"""Series indicator kernel prototype', n=7, mark=[r"h_t = exp\(la_t\)"]),
    "ind_linrec": S(L_PROTO, f"{WF}/kernel.py", r"^def linrec\(", end=r"    return h, h\[:, -1\]"),
    # --- meta branch
    "meta_orig": S(L_ORIG, "model.py", r"# Compute meta_adjust from raw input stats", ref=ORIG,
                   end=r"meta_adjust = layers\.Dense\(num_logits, activation='tanh'\)\(meta_inp\)", mark=[r"meta_adjust = layers\.Dense"]),
    "meta_today": S(L_TODAY, "src/neural_trade/models/gru_attention.py", r"    num_logits = num_learnable_logits\(config\)",
                    end=r"name='meta_adjust'\)\(meta_inp\)", mark=[r"meta_adjust = layers\.Dense"]),
    "meta_switch": S(L_TODAY, "src/neural_trade/models/layers/learnable_indicators.py", r"        if not self\.adaptive:", n=4,
                     mark=[r"meta_adjust = meta_adjust \* 0\.0"]),
    "meta_ctx": S(L_PROTO, f"{WF}/a2layer.py", r"^def context_features", end=r"return np\.stack\(\[\(mean - x\) / scale"),
    # --- trunk
    "gru_orig": S(L_ORIG, "model.py", r"# Memory-Supplemented Layers", ref=ORIG, end=r"memory = layers\.Dropout\(0\.1\)\(memory\)",
                  mark=[r"layers\.Bidirectional\(layers\.GRU\(64"]),
    "gru_today": S(L_TODAY, "src/neural_trade/models/gru_attention.py", r"    # Memory-Supplemented Layers",
                   end=r"    memory = layers\.Dropout\(0\.1\)\(memory\)", mark=[r"ind_seq = apply_trunk_input_norm"]),
    "gru_tin_layer": S(L_TODAY, "src/neural_trade/models/layers/trunk_input_norm.py", r"^class TrunkInputNorm",
                       end=r"        return \(inputs - self\.mean\) / self\.std", mark=[r"return \(inputs - self\.mean\) / self\.std"]),
    "gru_tin_fit": S(L_TODAY, "src/neural_trade/models/layers/trunk_input_norm.py", r"    std = np\.where\(count > 0, np\.sqrt",
                     end=r"    norm\.set_statistics\(mean, std, std_floor=std_floor\)"),
    "small_enc": S(L_TODAY, "src/neural_trade/models/gru_small.py", r"^def build_gru_small",
                   end=r"perp_magnitude, vacuum_overflow, regime_gate = build_side_path", mark=[r"layers\.GRU\(GRU_UNITS"]),
    # --- attention, convolutions, positional encoding, transformer, pooling
    "mt_orig": S(L_ORIG, "model.py", r"# Interconnection Attention", ref=ORIG, end=r"x = layers\.LayerNormalization\(\)\(x\)"),
    "mt_today": S(L_TODAY, "src/neural_trade/models/gru_attention.py", r"    # Interconnection Attention",
                  end=r"    x = layers\.LayerNormalization\(\)\(x\)"),
    "mc_orig": S(L_ORIG, "model.py", r"# Graph-like view: Attend across indicators", ref=ORIG,
                 end=r"x = layers\.Permute\(\(2, 1\)\)\(layers\.LayerNormalization", mark=[r"layers\.Permute\(\(2, 1\)\)\(x\)"]),
    "mc_today": S(L_TODAY, "src/neural_trade/models/gru_attention.py", r"    if attention_mode == 'time':",
                  end=r"x = layers\.Permute\(\(2, 1\)\)\(layers\.LayerNormalization", mark=[r"this is NOT attention across"]),
    "conv_orig": S(L_ORIG, "model.py", r"# Multi-scale Conv feature extractor", ref=ORIG,
                   end=r"x = layers\.Concatenate\(\)\(\[x_short, x_med, x_long\]\)"),
    "conv_today": S(L_TODAY, "src/neural_trade/models/gru_attention.py", r"    # Multi-scale Conv feature extractor",
                    end=r"    x = layers\.LayerNormalization\(\)\(x\)", mark=[r"Layers\.for_role\(config, 'energy_gate'"]),
    "conv_gate": S(L_TODAY, "src/neural_trade/models/layers/energy_gate.py", r"    def call\(self, inputs\):", end=r"        return out",
                   mark=[r"g = self\.gate\("]),
    "pe_orig": S(L_ORIG, "model.py", r"^class PositionalEncodingLayer", ref=ORIG, end=r"        return pe"),
    "pe_today": S(L_TODAY, "src/neural_trade/models/layers/positional_encoding.py", r"^class PositionalEncodingLayer",
                  end=r"        return pe"),
    "tr_orig": S(L_ORIG, "model.py", r"# Transformer-style blocks", ref=ORIG, n=10),
    "tr_today": S(L_TODAY, "src/neural_trade/models/gru_attention.py", r"    # Transformer-style blocks", n=10),
    "pool_orig": S(L_ORIG, "model.py", r"# Global context vector", ref=ORIG,
                   end=r"shared_dense = layers\.Concatenate\(\)\(\[shared_dense, context\]\)", mark=[r"seq_flat = layers\.Flatten\(\)\(x\)"]),
    "pool_today": S(L_TODAY, "src/neural_trade/models/gru_attention.py", r"    # Sequence summary for regression\. HEAD_POOL",
                    end=r"    shared_dense = layers\.Concatenate\(\)\(\[shared_dense, context\]\)", mark=[r"seq_summary = layers\.Flatten\(\)\(x\)"]),
    # --- towers and heads
    "tower_orig": S(L_ORIG, "model.py", r"# ---- TOWER 0 \(1-minute horizon\) ----", ref=ORIG, end=r"variance_h0 = layers\.Dense"),
    "tower_today": S(L_TODAY, "src/neural_trade/models/gru_attention.py", r"    for h in horizon_keys\(n_horizons\(config\)\):",
                     end=r"        price = layers\.Dense\(1, name=f'price_\{h\}'\)\(tower\)"),
    "tower_dir": S(L_TODAY, "src/neural_trade/models/gru_attention.py", r"^def _direction_head",
                   end=r"    return layers\.Activation\('sigmoid', name=name\)", mark=[r"skip_logit = layers\.Dense"]),
    "tower_var": S(L_TODAY, "src/neural_trade/models/gru_attention.py", r"        # Variance head conditioned on T_⊥ and regime gate:",
                   end=r"            variance = _variance_head_with_context", mark=[r"var_input = layers\.Concatenate"]),
    "tower_skipfit": S(L_TODAY, "src/neural_trade/models/layers/direction_skip.py", r'    if skip_init\(config\) == "logistic":',
                       end=r"            bias\.assign\(", mark=[r"w, b = fit_l2_logistic"]),
    "tower_varctx": S(L_TODAY, "src/neural_trade/models/gru_attention.py", r"^def _variance_head_with_context",
                      end=r"layers\.Add\(name=f'variance_\{h\}_preactivation'\)", mark=[r"kernel_initializer='zeros'"]),
    "tower_ctxfeat": S(L_TODAY, "src/neural_trade/data/variance_context.py", r"^def bar_context", end=r"^    return out",
                       mark=[r"out\[ok, k\] = np\.log", r"dayofweek"]),
    "tower_targets": S(L_NIGHT, f"{NIGHT}/night_cpu_screens.py", r"^fh, fl = np\.full", end=r"^TARG = ", mark=[r"^TARG = "]),
    "tower_anchor": S(L_NIGHT, f"{NIGHT}/night_cpu_confirm.py", r"^pr = ", end=r"^R = ", mark=[r"^R = "]),
    "tower_harx": S(L_NIGHT, f"{NIGHT}/night_cpu_screens.py", r"^HARX = ", n=2),
    # --- losses
    "loss_orig_trend": S(L_ORIG, "model.py", r"# Step 3: Compute trend losses", ref=ORIG, n=4,
                         mark=[r"prepared\['targets_raw'\], extended_trends"]),
    "loss_orig_total": S(L_ORIG, "model.py", r"# Step 8: Sum all losses", ref=ORIG, end=r"reg_and_vol\['vol_loss'\]$"),
    "loss_today": S(L_TODAY, "src/neural_trade/losses/functions.py", r"^    total = \($", end=r"vac_overflow_val "),
    "loss_let": S(L_TODAY, "src/neural_trade/core/config.py", r"    LAMBDA_EXTENDED_TREND: float = _f", n=2,
                  mark=[r"LAMBDA_EXTENDED_TREND"]),
    "loss_crps": S(L_TODAY, "src/neural_trade/losses/functions.py", r"^def crps_gaussian_loss", end=r"^    return tf\.reduce_mean\(crps_per_sample\)",
                   mark=[r"crps_per_sample = sigma \*"]),
    # --- loss-weight calibration
    "cal_orig": S(L_ORIG, "model.py", r"new_point = orig_lambda_point \*", ref=ORIG, end=r"custom_model\.lambda_var = float\(np\.clip",
                  mark=[r"max_lambda = 1000\.0"]),
    "cal_today": S(L_TODAY, "src/neural_trade/training/lambda_calibration.py", r"    if damping == 0\.0 or measured <= eps:",
                   end=r"    out = float\(np\.clip\(raw, lam_min, lam_max\)\)", mark=[r"out = float\(np\.clip"]),
    "cal_bounds": S(L_TODAY, "src/neural_trade/training/lambda_calibration.py", r"lam_min    = float\(getattr\(cfg, 'CALIB_LAMBDA_MIN'", n=2,
                    mark=[r"CALIB_LAMBDA_M"]),
    "cal_gradmode": S(L_TODAY, "src/neural_trade/training/lambda_calibration.py", r"# NT-101: 'value' \(default\) measures each term",
                      n=3, mark=[r"calib_mode = "]),
    # --- training
    "fit_orig": S(L_ORIG, "model.py", r"    BATCH_SIZE = 144 \* 4", ref=ORIG, end=r"    MAX_SEQUENCE_COUNT = 144 \* 20",
                  mark=[r"BATCH_SIZE", r"EPOCHS = 8", r"MAX_SEQUENCE_COUNT"]),
    "fit_today": S(L_TODAY, "src/neural_trade/training/trainer.py", r"        history = custom_model\.fit\(",
                   end=r"weights_epoch, weights_val_loss, weights_source = _serve_best_weights", mark=[r"_serve_best_weights"]),
    "fit_det": S(L_TODAY, "src/neural_trade/models/gru_attention.py", r"    # DETERMINISTIC_GRU \(NT-114\)", n=3,
                 mark=[r"_deterministic_gru = bool"]),
    # --- splits and the verdict rule
    "val_orig_split": S(L_ORIG, "model.py", r"        tscv = TimeSeriesSplit\(n_splits=5\)", ref=ORIG,
                        end=r"X_train_seq, X_test_seq = X_seq\[train_indices\]", mark=[r"train_indices, test_indices = list"]),
    "val_orig_ds": S(L_ORIG, "model.py", r"        val_ds = make_tf_dataset\(X_test, y_test", ref=ORIG, n=2,
                     mark=[r"val_ds = make_tf_dataset\(X_test"]),
    "val_today": S(L_TODAY, "src/neural_trade/data/splits.py", r"^    folds = \[\]$", end=r"cal=np\.arange\(cal0, cal1\), test=np\.arange\(t0, t1\),",
                   mark=[r"cal1 = t0 - seq_gap", r"val1 = cal0 - seq_gap", r"train1 = val0 - seq_gap"]),
    "val_funnel": S(L_TODAY, "src/neural_trade/experiments/comparator.py", r"^def _verdict_from_ci", n=8, mark=[r"if lo >= min_effect:"]),
    # --- backtest
    "nb_orig_lookahead": S(L_ORIG, "inference.ipynb", r"^var_std = pd\.Series\(variance_raw\)\.rolling", ref=ORIG, n=1,
                           cell=r"center=True", mark=[r"center=True"]),
    "nb_orig_entry": S(L_ORIG, "inference.ipynb", r"^    if position is None:", ref=ORIG, n=8, cell=r"center=True",
                       mark=[r"position = \('LONG', bar, curr_price\)", r"position = \('SHORT', bar, curr_price\)"]),
    "nb_today": S(L_TODAY, "src/neural_trade/strategy/backtest.py", r"^    for t in range\(n\):", end=r"^        pending_entry = None",
                  mark=[r"close_position\(t, o, pending_exit\)", r"qty = notional / o"]),
    # --- new components
    "ctx_all": S(L_NIGHT, f"{NIGHT}/night_cpu_screens.py", r"^HARX = ", end=r"^stretch = ", mark=[r"^hw\[", r"^stretch"]),
}

E = dict  # one level entry: lv, state, title, pseudo, snips, code, note

ENC4 = E(lv=4, state="replace", title="малый кодировщик вместо этого блока",
         pseudo="""# уровень 4: малый кодировщик вместо BiGRU + внимания + свёрток + трансформера
h = GRU(32)(каналы)                 # или TCN; размер выбирает воронка (capacity_v1)
context = mean_t(h)
выходы = башни(context, T⊥, режим)  # те же головы, что сегодня""",
         snips=["small_enc"], code="src",
         note="Код есть: gru_small (NT-104). В capacity_v1 он не обогнал логистику, поэтому размер решает воронка.")

FUNNEL = E(lv=2, state="replace", title="воронка вместо одиночной проверки",
           pseudo="""# уровень 2: воронка (D-072)
отсев CPU (минуты) → отсев GPU (1 seed × 9 фолдов)
  → подтверждение (3 seed × ≥ 5 свежих фолдов, Холм) → сейф (смотрим один раз)
подтверждено, если нижняя граница интервала ≥ минимального эффекта   # правило NT-032""",
           snips=["val_funnel"], code="src",
           note="Правило вердикта — в пакете (comparator.py); ступени воронки описаны в OPERATING_MODEL, ночью они прошли впервые.")

TOWER2 = E(lv=2, state="add", title="головы без знака",
           pseudo="""# уровень 2: головы без знака (NT-320)
P_кас[h]  = sigmoid(Dense(1)(z))     # цена коснётся ±1σ за h минут
P_боль[h] = sigmoid(Dense(1)(z))     # |движение| > 20 б.п.
loss += BCE(касание, P_кас) + BCE(большое, P_боль)
# направление — вспомогательная голова: в знаке почти нет информации""",
           snips=["tower_targets"], code="proto",
           note="В пакете кода нет (NT-320). Цели уже определены в ночном CPU-отсеве: на касании ±1σ индикаторы дали +0,011.")

TOWER3 = E(lv=3, state="replace", title="голова = якорь + поправка",
           pseudo="""# уровень 3: каждая голова = якорь + поправка сети
якорь_σ²  = линейно(log RV 15/60/240/1440, Паркинсон, размах 15/60, ATR, ширина полос)   # на train
якорь_кас = логистика(те же + час × выходные)
log σ²[h]    = якорь_σ²  + Δσ(z)     # Δ стартует с нуля: сеть начинает с уровня базы
logit_кас[h] = якорь_кас + Δк(z)
logit_up[h]  = lr13      + Δu(z)""",
           snips=["tower_anchor", "tower_harx"], code="proto",
           note="В пакете кода нет. Признаки якоря — из ночного CPU-отсева (якорь с размахом: +0,024 к касанию, подтверждено).")

ENTRIES = {
    "in": [
        E(lv=0, state="done", title="исходная → сегодня",
          pseudo="""# исходная: окно 60 закрытий в $, у каждой позиции окна свой StandardScaler
x = close[t-59 : t+1]
x = (x - μ[позиция]) / σ[позиция]        # 60 разных нормировок, обучены на train
# сегодня: OHLCV — 5 рядов (D-047); окно относительно последней цены
x[ряд]   = (ряд[t-59 : t+1] - close[t]) / scale    # scale — σ целей на train
x[объём] = объём / средний_объём_train""",
          snips=["in_orig", "in_today"], code="src"),
        E(lv=1, state="fix", title="безразмерные единицы (NT-107)",
          pseudo="""# уровень 1: окно в единицах своей σ, выдача — снова в $ (D-022)
σ_окна = std(diff(log close[окно]))
x  = (log ряд[окно] - log close[t]) / σ_окна
ŷ  = сеть(x)                      # безразмерный прогноз
Δ$ = ŷ · σ_окна · close[t]         # на выдаче""",
          snips=["in_scalefree"], code="none",
          note="В пакете кода нет (NT-107). Ниже — безразмерный признак ночного CPU-отсева: он тоже делится на σ."),
        E(lv=3, state="replace", title="поток баров вместо окон",
          pseudo="""# уровень 3: поток баров вместо окон (NT-064…NT-068, после MVP — D-039)
состояние = 0
for бар in поток:                          # каждый бар считается один раз
    состояние = обновить(состояние, бар)    # тёплые индикаторы, без холодного старта
    if бар — точка прогноза:
        выход = головы(состояние)""",
          snips=["ind_kernel_doc"], code="proto",
          note="Прототип ядра — из плана безоконной модели (NT-053); в пакет он не перенесён."),
    ],
    "ind": [
        E(lv=0, state="done", title="исходная → сегодня",
          pseudo="""for семейство, k in индикаторы:       # исходная: 30 периодов → 43 канала; сегодня: 14 семейств × 3
    logit = θ[семейство, k] + 0.5 · meta[k]   # мета-ветка сдвигает период под окно
    α = sigmoid(logit)                         # α = 2 / (период + 1)
    ema = EWMA(α, x[окно])                     # с первого бара окна: холодный старт
    каналы += семейство.выходы(ema)
# исходная ошибка (множитель 20): θ + stop_gradient(θ)·19 → в прямом проходе 20·θ, α ≈ 0, индикатор — константа
# сегодня: m·θ − stop_gradient((m − 1)·θ), m = INDICATOR_GRAD_MULT = 5 → прямой проход = θ, градиент ×5""",
          snips=["ind_orig", "ind_today"], code="src"),
        E(lv=2, state="check", title="CPU: что индикаторы дают сверх HAR",
          pseudo="""# уровень 2: сначала CPU — что индикаторы дают сверх HAR (ночь 1–2 декабря)
X = [HAR, |растяжение|, час × выходные, 14 учебных семейств]   # тёплые, безразмерные
for цель in (знак, касание ±1σ, движение > 20 б.п.):
    прирост = AUC(логистика(X)) − AUC(логистика(HAR))
# итог: касание +0,011 поверх якоря с размахом (подтверждено); знак ≈ 0; тёплые длинные EMA ≈ 0""",
          snips=["ind_stretch", "ind_fitlr"], code="proto"),
        E(lv=3, state="replace", title="серийный движок",
          pseudo="""# уровень 3: состояние EMA идёт от бара к бару (NT-064…NT-068)
h[t] = exp(la[t]) · h[t-1] + b[t]     # la = log(1 − α) = −softplus(logit)
# считается блоками по C баров в матричной форме; градиент к периоду сохраняется
# NT-060: новый слой — 0,72× времени старого, расхождение ≤ 1e-6""",
          snips=["ind_kernel_doc", "ind_linrec"], code="proto",
          note="Прототип из плана безоконной модели. Банк EMA (4.9) показал: тёплые длинные EMA информации не добавляют, движок нужен ради скорости."),
    ],
    "meta": [
        E(lv=0, state="keep", title="как было",
          pseudo="""z = [mean(x[окно]), max(x[окно])]     # две статистики окна (сегодня — по всем рядам)
meta = tanh(W·z + c)                   # по числу на каждый обучаемый период
logit[k] = θ[k] + 0.5 · meta[k]        # период подстраивается под окно""",
          snips=["meta_orig", "meta_today"], code="src"),
        E(lv=2, state="check", title="измерить вклад",
          pseudo="""# уровень 2: вклад мета-ветки отдельно не измерен
A = сеть как есть
B = сеть, где meta · 0          # переключатель уже есть: adaptive = False
вклад = метрика(A) − метрика(B)  # отсев: 1 seed × 9 фолдов, затем подтверждение""",
          snips=["meta_switch"], code="part",
          note="Переключатель в пакете есть, само измерение не проводилось."),
        E(lv=3, state="replace", title="адаптация периода по барам (NT-065)",
          pseudo="""# уровень 3: те же статистики, но для каждого бара потока
z[t] = [mean, max за последние L баров] / scale
logit[k, t] = θ[k] + 0.5 · tanh(W·z[t] + c)""",
          snips=["meta_ctx"], code="proto"),
    ],
    "gru": [
        E(lv=0, state="keep", title="как было",
          pseudo="""h = BiGRU(64)(каналы)        # 60 шагов × 128
h = Dropout(0.1)(h)
# каналы разного масштаба идут в GRU без нормировки: ~92% гейтов насыщены""",
          snips=["gru_orig", "gru_today"], code="src"),
        E(lv=1, state="fix", title="нормировка входа (NT-305)",
          pseudo="""# уровень 1: нормировка входа ствола (TRUNK_INPUT_NORM = standardize)
μ, σ = статистики каждого канала на окнах train   # один раз, до первого шага
x = (каналы − μ) / max(σ, 1e-6)                    # слой заморожен
h = BiGRU(64)(x)""",
          snips=["gru_tin_layer", "gru_tin_fit"], code="src",
          note="В пакете (NT-305), входит в гигиену; ночной разбор: вклад +0,008 по размеру, не доказан."),
        dict(ENC4),
    ],
    "mt": [
        E(lv=0, state="keep", title="как было",
          pseudo="""a = MultiHeadAttention(8 голов, key 32)(h, h)   # внимание между 60 шагами окна
x = LayerNorm(h + a)""",
          snips=["mt_orig", "mt_today"], code="src"),
        dict(ENC4),
    ],
    "mc": [
        E(lv=0, state="done", title="исходная → сегодня",
          pseudo="""xT = transpose(x)                      # [128 единиц GRU × 60 шагов]
a = MultiHeadAttention(4 головы, key 32)(xT, xT)
x = transpose(LayerNorm(xT + a))
# это внимание между 128 единицами GRU, а не между индикаторами; параметры растут с окном
# сегодня: переключатель ATTENTION_MODE = time | channels | none, по умолчанию как было (NT-105)""",
          snips=["mc_orig", "mc_today"], code="src"),
        dict(ENC4),
    ],
    "conv": [
        E(lv=0, state="done", title="исходная → сегодня",
          pseudo="""k3, k7, k15 = Conv1D(16, ядро, gelu)(x) для ядер 3, 7, 15
# исходная: concat → 48 каналов
# сегодня: энергетический ворот смешивает ветки по волатильности окна
g = softmax(Dense([var(окно), max(окно)]))
x = LayerNorm(g₀·k3 + g₁·k7 + g₂·k15)      # 16 каналов""",
          snips=["conv_orig", "conv_today", "conv_gate"], code="src"),
        dict(ENC4),
    ],
    "pe": [
        E(lv=0, state="keep", title="как было",
          pseudo="""w[i] = 10000^(−2i/d),  i = 0 … d/2 − 1
pe[pos] = [sin(pos · w), cos(pos · w)]   # первая половина — синусы, вторая — косинусы
x = x + pe                               # без параметров; код перенесён без изменений""",
          snips=["pe_orig", "pe_today"], code="src"),
        dict(ENC4),
    ],
    "tr": [
        E(lv=0, state="keep", title="как было",
          pseudo="""for _ in range(2):
    x = LayerNorm(x + MultiHeadAttention(4 головы, key 16, dropout 0.1)(x, x))
    x = LayerNorm(x + Dense(d)(Dropout(0.1)(Dense(32, gelu)(x))))""",
          snips=["tr_orig", "tr_today"], code="src"),
        dict(ENC4),
    ],
    "pool": [
        E(lv=0, state="done", title="исходная → сегодня",
          pseudo="""context = mean_t(x)                    # исходная: 48 каналов; сегодня: 16 (после ворота)
s = Dense(32, gelu)(Flatten(x))        # Flatten тянет 60 × каналы входов: параметры растут с окном
shared = concat(s, context)            # вход всех башен
# сегодня: HEAD_POOL = flatten | mean | attention, по умолчанию flatten (NT-105)""",
          snips=["pool_orig", "pool_today"], code="src"),
        dict(ENC4),
    ],
    "tower": [
        E(lv=0, state="done", title="исходная → сегодня",
          pseudo="""for h in горизонты:                      # исходная: 1, 5, 15 мин; сегодня: 10, 15, 20 мин (D-022)
    z = Dense(16, gelu)(shared)
    цена[h] = Dense(1)(z)                  # Δ цены в единицах σ целей; на выдаче × β (D-007)
    P_up[h] = sigmoid(Dense(1)(z))         # сегодня: + skip — линейный логит прошлых доходностей (D-006)
    σ²[h]   = softplus(Dense(1)(z))        # сегодня: видит ещё T⊥ и ворота режима""",
          snips=["tower_orig", "tower_today", "tower_dir", "tower_var"], code="src"),
        E(lv=1, state="fix", title="гигиена: skip-ветка и контекст σ",
          pseudo="""# уровень 1 — гигиена (ночь: размер +0,055 подтверждён; знак +0,020 — неопределённо)
f = признаки прошлых доходностей (6 лагов, всё окно, log σ)
f = (f − μ_train) / σ_train               # DIRECTION_SKIP_STANDARDIZE
w, b = логистика(f_train, знак_train)      # DIRECTION_SKIP_INIT = logistic: старт с линейной базы
deep = Dense(1, kernel = 0)                # DIRECTION_DEEP_ZERO_INIT: сеть стартует ровно с логистики
σ²[h] = softplus(Dense([z, T⊥, режим]) + context · w_h)   # VARIANCE_CONTEXT: log RV, время, выходные""",
          snips=["tower_skipfit", "tower_varctx", "tower_ctxfeat"], code="src",
          note="В пакете: NT-307, NT-306. Безразмерные цели (NT-107) — ещё нет."),
        dict(TOWER2),
        dict(TOWER3),
        E(lv=4, state="check", title="цена из головы распределения",
          pseudo="""# уровень 4: цена из головы распределения (проверить)
μ[h]  = среднее предсказанного распределения   # вместо отдельной головы цены и β-сжатия (D-007)
Δ$[h] = μ[h] · σ_окна · close[t]               # выдача в $ (D-022)""",
          snips=[], code="none", note="Кода нет: это проверка уровня 4."),
    ],
    "loss": [
        E(lv=0, state="done", title="исходная → сегодня",
          pseudo="""# исходная, 7 членов
L = pinball(цена, τ 0,4) + тренд + focal(направление, α 0,7, γ 1)
  + Student-t NLL(σ²) + согласие направлений + L2 + совпадение std
# тренд считался по целям, без прогноза → нулевой градиент
# сегодня: BCE вместо focal (D-006), CRPS, физические члены (D-003); soft ECE и vol выключены (D-057)""",
          snips=["loss_orig_trend", "loss_orig_total", "loss_today"], code="src"),
        E(lv=1, state="fix", title="без импульсного приора (NT-311)",
          pseudo="""# уровень 1: λ_extended_trend = 0 (было 0,1)
# приор тянул головы цены к моментуму
# ночь: без него Спирмен с прошлым ходом −0,23 против −0,08; метрики не меняются""",
          snips=["loss_let"], code="src", note="Это значение настройки; D-073 переводит его в умолчания (NT-323)."),
        E(lv=2, state="replace", title="4–6 членов по строгим правилам оценки",
          pseudo="""# уровень 2: строгие правила оценки, всё безразмерно
L = BCE(касание) + BCE(направление) + гауссово NLL(σ²) + CRPS(μ, σ²)
  [+ физические члены по итогу абляции NT-006]
# приоров импульса нет""",
          snips=["loss_crps"], code="part",
          note="CRPS и BCE в пакете уже есть; новой сборки потерь и головы касания ещё нет."),
    ],
    "cal": [
        E(lv=0, state="done", title="исходная → сегодня",
          pseudo="""m[i] = median(член i) по батчам до обучения
ref  = mean(m[i] > 0)
λ[i] = clip(λ[i] · (ref / m[i])^d, мин, макс)
# исходная: пределы [1e-3; 1000]; тренд в $² (48 294,6) → три веса упирались в 1000
# сегодня: пределы [0,1; 20] (CALIB_LAMBDA_MIN / MAX); режим по нормам градиента (NT-101)""",
          snips=["cal_orig", "cal_today", "cal_bounds"], code="src"),
        E(lv=2, state="replace", title="выровнять масштабы, затем GradNorm или FAMO (NT-039)",
          pseudo="""# уровень 2: веса по градиентам во время обучения
for шаг in обучение:
    g[i] = ||∇ствол (λ[i] · L[i])||
    λ[i] ← λ[i] · (mean(g) / g[i])^α      # GradNorm: равные нормы; FAMO — равный прогресс""",
          snips=["cal_gradmode"], code="part",
          note="Разовая калибровка по нормам градиента в пакете есть (NT-101); обновления весов на каждом шаге нет."),
    ],
    "fit": [
        E(lv=0, state="done", title="исходная → сегодня",
          pseudo="""# исходная: последние 2 880 окон (2 400 обучение + 480 тест), batch 576, 8 эпох × 5 шагов = 40 шагов
# сегодня: batch 256, до 20 эпох (D-010)
history = model.fit(train, validation_data=val, epochs=E,
                    callbacks=[EarlyStopping(val_loss, restore_best)])
weights = веса лучшей эпохи по val_loss      # D-011""",
          snips=["fit_orig", "fit_today"], code="src"),
        E(lv=1, state="fix", title="детерминизм и ансамбль",
          pseudo="""# уровень 1: детерминизм в вердиктах (NT-312) и ансамбль на выдаче (NT-315)
GRU(unroll = True) при DETERMINISTIC_GRU      # уже есть (NT-114): мимо ядра cuDNN
for s in (0, 1, 2): модели[s] = обучить(seed = s)
P_up = mean_s P_up[s];  σ² = mean_s σ²[s]     # ансамбль: +0,016 AUC при h1 (часть S)""",
          snips=["fit_det"], code="part", note="Детерминированный GRU есть; ансамбля на выдаче нет (NT-315)."),
    ],
    "val": [
        E(lv=0, state="done", title="исходная → сегодня",
          pseudo="""# исходная: TimeSeriesSplit(5), последний фолд — train | test без зазора;
# ранняя остановка, чекпойнт и LR смотрят на тест → выбор по тестовым данным
# сегодня (D-005): train | зазор | val | зазор | cal | зазор | test
for fold in TimeSeriesSplit(5):
    test = блок фолда;  cal = перед ним;  val = перед cal;  train = всё до val
    зазор = окно + max(горизонт)   # метка train не попадает во вход проверки""",
          snips=["val_orig_split", "val_orig_ds", "val_today"], code="src"),
        dict(FUNNEL),
    ],
    "nb": [
        E(lv=0, state="done", title="исходная → сегодня",
          pseudo="""# исходная: вход по close того же бара, без комиссий;
# var_std = rolling(окно, center=True) → в сигнал попадает будущее
# сегодня (strategy/backtest.py): next-open, стопы по high/low, случайный ноль
for t in бары:
    исполнить заявку прошлого бара по open[t]
    проверить стоп и тейк по high[t], low[t]
    сигнал по close[t] → заявка исполнится в t + 1""",
          snips=["nb_orig_lookahead", "nb_orig_entry", "nb_today"], code="src"),
        dict(FUNNEL),
    ],
}
for _b in ("t1", "t5", "t15"):
    ENTRIES[_b] = ENTRIES["tower"]

ADDS = {
    (1, 0): E(lv=1, state="add", title="контекст σ в голову дисперсии (NT-306)",
              pseudo="""# 7 признаков на баре t: log RV за 15/60/240/1440 мин, sin и cos часа, выходные
context = стандартизовать(признаки[t])          # статистики — по train
σ²[h] = softplus(Dense([z, T⊥, режим]) + context · w_h)   # w_h стартует с нуля
# ночь: несёт около половины прироста по размеру (+0,023 из +0,046)""",
              snips=["tower_ctxfeat", "tower_varctx"], code="src"),
    (1, 1): E(lv=1, state="add", title="ансамбль 3 seed (NT-315)",
              pseudo="""for s in (0, 1, 2): модели[s] = обучить(seed = s)
P_up = mean_s P_up[s];  σ² = mean_s σ²[s]   # часть S: +0,016 AUC при h1""",
              snips=[], code="none", note="Кода нет (NT-315)."),
    (2, 0): E(lv=2, state="add", title="контекст режима во все головы",
              pseudo="""# HAR + час × выходные + |растяжение| — во все головы, не только в σ²
ключи = [log RV 15/60/240/1440, sin/cos часа, выходные,
         one-hot(час × выходные), |log close − log EMA_p| / (σ·√p) для p = 60, 240, 1440]
вход_голов = concat(z, ключи)""",
              snips=["ctx_all"], code="proto",
              note="В пакете есть только контекст для σ² (NT-306); признаки для всех голов — в ночном CPU-отсеве."),
    (2, 1): E(lv=2, state="add", title="сводки 15 мин и 1 ч",
              pseudo="""rv_15[t], rv_60[t] = реализованная волатильность за 15 и 60 мин
наклон_15[t] = (EMA_15мин[t] − EMA_15мин[t − 1]) / σ   # тактика F7: главный коэффициент прогноза σ
контекст += [rv_15, rv_60, наклон_15]""",
              snips=[], code="none", note="В этой ветке кода нет; на CPU эти признаки ещё не проверялись."),
    (2, 2): dict(TOWER2),
    (3, 0): dict(TOWER3),
    (3, 1): E(lv=3, state="check", title="эксперты по режиму",
              pseudo="""g = softmax(Dense(ключи режима))     # ворота: час × выходные, RV-режим, растяжение
выход = Σ_e g[e] · эксперт_e(z)       # 2–4 малые головы""",
              snips=[], code="none", note="Кода нет; сначала CPU-отсев (H97: нелинейность по ключам есть)."),
    (4, 0): dict(ENC4),
    (4, 1): E(lv=4, state="add", title="отчёт: вклад индикаторов как Δ над якорем",
              pseudo="""for индикатор in банк:
    вклад = метрика(якорь + Δ) − метрика(якорь + Δ без индикатора)   # пермутационная важность
# прямая мера VISION: «обученные индикаторы лучше учебника»""",
              snips=[], code="none", note="Кода нет."),
}
