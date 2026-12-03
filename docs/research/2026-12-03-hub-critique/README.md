# Hub critique and the practice of comparable systems (2026-12-03)

The owner's request, the viewpoints and the acceptance criteria are in [SCOPE.md](SCOPE.md), committed before any agent ran (1e8ac5b9). The run: workflow `wf_ea525545-5c7` (`/research`, D-061). The owner's page is `presentations/9_hub_critique.html` (Russian; builder `docs/presentation/hub_critique/`). The decision it asks for is question H in STATUS. This README is generated from the run's JSON files in this folder.

## The answer

The hub is built the right way: statuses come from BACKLOG, the questions are checked against STATUS, the stack numbers are checked against their sources, and the published page is the same as the built one. But at a glance it misleads its main reader, the owner as CEO. It counts finished activities and shows blocked or paused work as «в работе» (only 1 of the 5 such features is really in progress). It paints «Точность прогноза» 75% green while that goal is not met, and it never says how far the MVP milestones or VISION's yardstick are. It also misses the core of the D-075 brief: none of the owner's report pages is linked. On top of that it keeps no decision trail, freezes between sessions, shows a broken architecture diagram, and carries a hand-copied Stack Doc that has drifted from the page. The surveyed practice points one way: derive goal states and blocked states instead of counting activity, put the bottom line and the open decisions first, link the evidence, show each number with its noise, and reconcile or remove hand-kept copies (sources: portal scorecards, defined status markers and the watermelon warning, MADR and DACI decision records, model cards and the NeurIPS checklist, docs-as-tests and living documentation). Of the 14 ranked recommendations, three need the owner (recs 2, 4 and 11). D-077 defers the hub to the owner's discussion, so only the defect fixes (recs 7 and 8) are proposed to go first. The research meets five of the six SCOPE criteria. Verification is partial: 12 of the 40 cited tools and practices were opened only by the gatherers, and the ranks of five merged recommendations had no adversarial check.

## Cost

- 8 agents, 2,273,790 tokens, 419 tool calls, about 61 minutes.
- The scope stated a ceiling of about 1M tokens. The run used about 2.3 times that: the estimate was wrong. The lesson is recorded in the `/research` skill.

| agent | tokens | minutes | tool calls |
|---|---|---|---|
| gather:hub-audit | 309,234 | 14 | 74 |
| gather:portals-docs | 225,121 | 11 | 50 |
| gather:decisions-roadmaps-status | 324,797 | 14 | 55 |
| gather:ml-and-ai-docs | 203,154 | 10 | 50 |
| analyse:user-value | 291,124 | 13 | 40 |
| analyse:maintainability | 309,223 | 16 | 60 |
| verify:adversarial | 313,076 | 11 | 81 |
| synthesise | 298,061 | 20 | 9 |

## Acceptance criteria

| # | met | note |
|---|---|---|
| 1 | yes | Each of the 8 strengths and 14 weaknesses cites file:line, a screenshot or the Stack Doc snapshot. Each of the 34 practice entries cites a URL: official documentation or the primary source, with Living Documentation through its publisher's page. Three external references were never opened: the WCAG 4.5:1 threshold, BLUF's AR 25-50 and Amplitude's North Star chapter. All three are listed as unverif |
| 2 | yes | - **Findings per viewpoint** (strengths plus weaknesses; a finding counts for each viewpoint it touches): CEO 15, CTO 10, newcomer 6, decider 13, maintainer 14. - **Named tools or practices per area:** - internal developer portals: 4 (Backstage Software Catalog, Tech Insights, Port, Cortex); - docs-as-code and frameworks: 8, including three frameworks (Diataxis, C4, arc42), so the frameworks count |
| 3 | yes | - **Ranking:** 14 recommendations, ranked by impact (4 high, 2 medium-high, 8 medium) and then by effort, stated as S, M or L. Where a cheaper core exists, it is named. - **Contents:** each states its risks and viewpoints. Each decision check covers D-013/D-028, D-014, D-074 point 4, D-075 (content rules and the republish permission) and D-077. - **Needs the owner:** three are labelled: - rec 2: p |
| 4 | partly | Partly met. - **Done:** the verify stage re-opened 27 external sources (25 confirmed, Doc Detective corrected, Amplitude unverifiable). It checked 22 hub facts (19 confirmed, some refined, 3 corrected), re-ranked 10 of the 20 analysis recommendations and checked 12 decision conflicts. Its 2 refutations and all its corrections are applied here and listed under 'refuted'. - **Missing:** - (a) 12 cit |
| 5 | yes | The 'unverified' list names 12 open points: - sources that were not re-opened or never opened; - tool and platform behaviour (Artifact supporting-file links, the lang wrapper, the Docs connector, Vale on Russian, lychee on private links); - a likely capture artifact in the screenshots; - the owner's usual device; - unmeasured costs; - the unchecked ranks. |
| 6 | yes | - **Repository:** at synthesis time, `git status -sb` shows no change under docs/hub and no new file from the run. The only changes are the owner's modified .claude/settings.json and two old untracked logs that STATUS lists as not ours. The branch is one commit ahead of origin, with the lead's SCOPE commit 1e8ac5b9, made before the run. - **Agents:** the stages report writing only scratchpad files |

## Recommendations (ranked)

| rank | recommendation | impact | effort | needs the owner |
|---|---|---|---|---|
| 1 | Show the real state of work: «стоит» with its reason, derived, never hand-set | high | M (core S: blocked and idle work becomes «стоит») | no |
| 2 | Gather the owner's report pages and a short decision trail | high | M (linking and carrying the pages alone: S-M) | yes |
| 3 | Put the bottom line on the first screen | high | M | no |
| 4 | Measure goals and MVP milestones, not activity | high | L (the MVP strip alone: M) | yes |
| 5 | Make the live question cards ready for a decision, and every card match its source | medium-high | M (the contrast fix alone: S) | no |
| 6 | Make the number check meaningful, and show the noise | medium-high | M | no |
| 7 | Fix the live defects now | medium | S | no |
| 8 | Tie the Sheet push to the final build | medium (latent: no owner edit yet, and the file is gitignored) | S | no |
| 9 | Freshness you can trust: ages at view time, honest stamps, a board read at session start | medium | S | no |
| 10 | One source for the Stack Doc: link to the page instead of copying it | medium | S (generated tables instead: M-L) | no |
| 11 | The co-edited Sheet: generated columns, an owner-notes column and a dated review of its use | medium | S | yes |
| 12 | Checks that run at every build, not only when someone remembers | medium | M (the containment assertion alone: S) | no |
| 13 | A plain-words card for health, risks and spend, and a short card for the default network | medium | M | no |
| 14 | A newcomer path that works in half an hour | medium | M | no |

The full text of each (what, why, risks, the decision check, sources) is in `wf_synth.json`.

## Weaknesses

- [high] The overview counts activity, not outcome
- [high] Blocked, paused and hand-set work shows as «в работе»
- [high] The owner's report pages and the decision trail are missing
- [medium] The first screen has no bottom line
- [medium] Question cards are thin on reasons and partly unchecked
- [medium] Numbers without their noise, and a source check that proves little
- [medium] The architecture diagram is broken on desktop and cut on a phone
- [medium] No view of health, risks or spend
- [medium] The newcomer path stops before 'how do I run it'
- [medium] The page freezes between sessions, and its stamp names the wrong commit
- [medium] The Stack Doc is an unchecked copy that has drifted
- [medium] A long manual routine with failure modes nobody would notice
- [low] The Холст tab promises a read that does not happen and mirrors frozen counts
- [low] Small traps in hand-set content and a hidden style dependency

## Strengths

- Statuses and questions are derived, and the build fails on drift
- The «Вопросы» tab puts the owner's open decisions in one place
- Comparisons keep negative results and name a checked source for every number
- Plain, short Russian and honest wording
- A first-steps tab that names the sources of truth
- Co-editing protects the owner's edits
- One light, self-contained page that is the same as what is published
- Each shared document names who keeps it

## Practices of comparable systems

- **internal developer portals and documentation hubs** (3): Backstage Software Catalog, Backstage Tech Insights, Scorecards: Port and Cortex.
- **docs-as-code and documentation frameworks** (8): Backstage TechDocs (docs-like-code), Material for MkDocs (git dates and source links), Documentation owners and freshness dates (Software Engineering at Google, ch. 10), Diataxis, C4 model (system context and notation), arc42, Vale prose linter (conditional rule), lychee link checker.
- **decision records** (5): Architecture Decision Records (Nygard, 2011), MADR 4.0.0, log4brains, DACI decision template (Atlassian), One-way and two-way doors (Amazon 2015 shareholder letter).
- **roadmap and executive status** (8): Now / Next / Later roadmap (ProdPad), Defined status markers (Atlassian Loop; UK IPA delivery confidence), Watermelon status, Hill Charts (Shape Up, chapter 13), Project updates with a health value (Linear), Bottom line first (Amazon narrative memos), Stephen Few's dashboard pitfalls (2006), Information radiator (Cockburn; Agile Alliance).
- **ML dashboards and experiment tracking** (5): Experiment trackers: W&B Reports and MLflow Model Registry, DVC metrics diff, Model cards (Mitchell et al., 2019), Datasheets for datasets (Gebru et al.), NeurIPS paper checklist.
- **documentation maintained by AI agents** (5): Agent instruction files: AGENTS.md and Claude Code path-scoped rules, Microsoft Learn principles for AI-generated content, Docs as tests (Doc Detective), Living Documentation (Martraire, 2019), Keep a Changelog 1.1.0 and release-please.

## Verification

73 checks: decision_conflict confirmed 4; decision_conflict corrected 5; decision_conflict refuted 2; hub_fact confirmed 19; hub_fact corrected 3; ranking confirmed 3; ranking corrected 7; tool_fact confirmed 27; tool_fact corrected 1; tool_fact unverifiable 2.

### Refuted or corrected

- Refuted: MIN-2's needs_owner=false for carrying pages 5-8 inside the hub. D-075's republish permission covers four Artifacts only, and the global rule says to ask before publishing. Merged into rec 2 with needs_owner=true.
- Refuted: 'R-03 and MIN-5 are independent'. MIN-5's optional untracking of out/hub.html and out/plan_rows.json would break rec 3's «С прошлой сборки» comparison, and it lacks the D-029 evidence a removal needs. The untracking is dropped, and out/hub.html stays tracked.
- Corrected: Doc Detective as the precedent for catching the diagram overlap. It checks that elements exist, not where they sit, so the containment check must be custom code (Playwright in desk_venv). It stays only as the 'docs as tests' idea.
- Corrected: 'four BUILDS numbers cite docs/*.md' (MIN-3) is three (content.py:266, 276, 280); content.py:283 holds no number. The verifier also found a new gap: the number regex skips the '10' in 'TensorFlow 2.10'.
- Corrected: the Stack Doc drift counts of 7 of 18 rows (audit) and 10 of 18 (MIN-4). All 18 rows differ strictly, and 9 of 18 after punctuation is normalised. The substantive drift stands: the missing «примерно» and the stale «Ноутбуки 00–09».
- Corrected: 'the re-stamp commit 2311b06c cost an extra 40.5-minute CI run' (MIN-5). Concurrency cancelled the run on 7828605b, which would have run in full anyway. The general point stands: a hub-only push runs the full CI.
- Refined: the two chips cover lines 2-3 of the diagram's note; line 1 stays readable.
- Refuted by the synthesis: the verifier's remark that σ and «голова» occur only inside the «Гигиена сети» glossary entry. content.py:72, 215, 231 and 248 use σ outside the glossary, and «голова/головы» appears at content.py:72, 74, 77, 153, 194, 204, 215 and 231. The audit's glossary gap stands, with «калибровк-» counted 6 times, not 4.
- Corrected: 'set lang=ru on the published page' (R-08) cannot be verified on the platform wrapper. Set lang=ru on the .wrap container instead: that is template.html:190, while the verifier's line 186 is the closing </style>.
- Corrected rankings: - R-01: high/S to medium-high/M (the contrast fix alone stays S); - R-02: S to M (core S); - R-04: M to L (the MVP strip alone M); - MIN-1: high to medium (latent); - MIN-2: S to S-M, and it needs the owner; - MIN-3: high/S to medium-high/M; - MIN-4: high/M to medium, with the link fallback (S) recommended first.
- Corrected: 'needs_owner=false items may be implemented now'. D-077 point 5 defers the hub to the owner's discussion, so only the defect fixes (recs 7 and 8) are proposed to go first.
- Corrected decision checks: - MIN-7 revises the lead's reading 4 of D-077, so it goes to the hub discussion. - R-04's display of the off-plan NT-060 touches D-075's content rule, so it needs the owner. - R-07's card loses run ids, test counts and ULP-level defects, because D-075 excludes implementation detail. - R-01's per-option lines cannot sit in STATUS without changing the handoff rule (asked questions stay one line each), so rec 5 gives the options their own file.
- Dropped: Amplitude's North Star playbook as a source for R-04, because only its introduction came back. The argument rests on Port, Cortex, the watermelon post and Shape Up.
- Refined facts about external sources: - Linear shows 'Update Missing' only when the last update was On Track and is overdue by one cycle plus three days. - TechDocs speaks of the MkDocs plugin ecosystem rather than saying it is 'built with MkDocs'. - Google's 'three months' freshness example is approximate. - The IPA treats delivery confidence as a judgement, not a calculation, which limits rec 4's goal badges.

### Still unverified

- 12 sources were opened only by the gatherers and never re-opened by the verifier: Backstage Software Catalog, Material for MkDocs, Diataxis (both pages), the C4 System Context page, arc42, W&B Reports, MLflow Model Registry, Model cards (Mitchell et al.), Datasheets for Datasets, AGENTS.md, release-please, and Living Documentation (the publisher's table of contents only).
- Not opened by any stage: - Amplitude's North Star chapter (only the introduction came back); - the Army regulation AR 25-50 behind 'bottom line up front'; - the WCAG 2 contrast threshold of 4.5:1 used for the «тормозит» line.
- Tool behaviour not checked: - whether log4brains is still maintained; - how Vale behaves on Russian text; - how lychee treats private claude.ai links; - whether W&B report panels update live; - MLflow's run status values.
- Platform behaviour not checked: - whether relative links between files of one Artifact work in the claude.ai viewer (rec 2); - whether an <html lang> written in the page survives the publish wrapper (rec 14); - how the Docs connector replaces a section while keeping the diagram and the comments (rec 10).
- Whether a headless Playwright check from desk_venv runs reliably inside the session-end routine (rec 12). Running it in CI would need Playwright in requirements-ci.txt.
- The ranks of recs 11-14 and the board part of rec 9 had no adversarial check; they are the synthesis's own.
- The tab bar drawn mid-page in desktop_vopr.png, desktop_stack.png and desktop_plan.png is probably an artifact of the full-page capture of the sticky header; it was not judged.
- Whether the owner reads the hub mostly on a phone or on a desktop. This decides how much the phone findings weigh (the diagram, the plan matrix, the first screen).
- The Stack Doc beyond its text snapshot (revision 19), and the Sheet and board after the audit read them.
- Whether the forward Binance file nt_fwd_data/ is fingerprinted in the run store (the data-card idea in rec 13).
- Two costs, neither measured: per-question files against the handoff skill's target of about 80 STATUS lines (rec 5), and the agent time the session-end routine costs today (10-12 operations, up to about 20).
- The gatherer's reading that questions S, A and Q6 are reversible (two-way doors) is a judgement and was not checked.

## Files

- `SCOPE.md`: the question and the acceptance criteria, before the run.
- `wf_audit.json`: the hub audit (findings per viewpoint, the readers' questions, measurements).
- `wf_external.json`: the three external sweeps, with the URLs each gatherer opened.
- `wf_analyses.json`: the two independent analyses (user value; maintainability).
- `wf_verify.json`: the adversarial checks.
- `wf_synth.json`: the synthesis (ranked recommendations, refuted, unverified, criteria).
- `wf_meta.json`: the run's agents, tokens and timings.
