# Architecture paths page (2026-12-01)

`presentations/6_architecture_paths.html`, in Russian. The owner asked for reasoning on how to rework or modernise
the original attention-GRU, "в формате секции №3". The page has eight parts:

- 4.1 a depth slider over the original network (levels 0-4);
- 4.2 a warm-indicator demo (pure arithmetic: the weight of the start value in a windowed EMA);
- 4.3 anchor plus correction;
- 4.4 expected effects and cost per level (labelled estimates, with the measured references);
- 4.5 the reworked network;
- 4.6 the component × level map;
- 4.7 take / check / do-not-take cards;
- 4.8 the recommended path with gates, followed by the owner's question D.

## Rebuild

```bash
C:/Users/Step/miniforge3/envs/nt/python docs/presentation/architecture_paths/build.py
```

`build.py` holds the content and names a source for every claim. Three things come from
`../strategy_vision/` at build time, so that both reports share one look:

- the `<style>` block of `template.html`;
- the chart helpers of `template.html`, from `const NS` up to `const RENDER`;
- the original architecture, `ARCH` in `build.py`.

If those boundaries move in the strategy template, the builder stops with an error instead of producing a broken
page.
