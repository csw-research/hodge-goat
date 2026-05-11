# PLAN.md

Plan of work for the Hodge-Helmholtz GOAT article and the accompanying `hodge-goat` repository. Written after STYLE_NOTES.md and NOVELTY_CHECK.md, before any code, scrape, or compute.

## 0. Contribution restated (after the literature check)

The article delivers three things:

1. A two-graph Hodge-Helmholtz analysis of individual NBA players across the full 1946-47 to most-recent-complete-season span, with era-bridged edge weights built from chained-overlap percentile differentials. The two-graph construction (peak vs. career) and the chained-overlap edge weights are new.
2. A dimension-disagreement plot of `(rank_peak, rank_career)` for the top players, with a named-player taxonomy (consensus, peak-heavy, longevity-heavy, on-diagonal-consistent). New visualization.
3. The framing of the harmonic-proportion scalar `P_h` of Xu et al. (2012) as an *irrationality index* `I_H` of the debate, plus a small affine-invariance proposition. The quantity is credited; the name, the interpretation, and the proposition are the article's.

The three legs travel together. Drop any one and the article shrinks to a notebook.

## 1. Mathematical pipeline

### 1.1 Vertex set V

- Pull every player-season from Basketball-Reference for seasons starting 1946-47 (BAA inclusive) through the most recent complete season.
- Apply the **eligibility filter**: a player is in V if at least one of the following holds:
    - At least one MVP vote share > 0 in some season.
    - At least one All-NBA First Team selection.
    - Hall of Fame inductee (player category, not coach or contributor).
    - Career VORP in the top quartile of all players with career minutes >= 6000.
- Target |V| in the 200 to 500 range. If the filter produces > 500, tighten the VORP quartile threshold; if < 200, loosen.
- Identifier scheme: Basketball-Reference player_id (the slug in the URL, e.g., `jordami01`).

### 1.2 Per-season percentile transform

For each season s and each per-minute or rate stat `x` in `{PTS/min, TRB/min, AST/min, STL/min (1973-74+), BLK/min (1973-74+), TS%, USG%, BPM, VORP/min}`:

- Let Q_s = set of qualifying players in season s (>= 1500 minutes).
- For each player p with x_{p,s} defined, set `pct_{p,s,x} = empirical CDF of x within Q_s evaluated at x_{p,s}`. This is in [0,1].
- Missing-stat eras are masked at this step: pre-1973-74 STL/BLK are NaN, pre-1979-80 3P/3PA are NaN, pre-1973-74 BPM/VORP are NaN. The dominance comparison in Sec 1.3 averages only over stats that are non-NaN for both players' overlap seasons.

Rationale: per-season percentile is the simplest era-adjustment that requires no model assumptions about league quality drift. It is what Hunter and Warioba would have written.

### 1.3 Edge weight w(X, Y), peak graph G_peak

- **Prime-window selection.** For each player p, find the contiguous 5-season block W_p maximizing summed VORP. If career length < 5 seasons, use the full career; if VORP undefined (pre-1973-74), substitute summed WS.
- **Pairwise overlap.** Two players X and Y are *overlapping* if W_X intersects W_Y in at least one season. They are *bridgeable* if there exists Z whose W_Z intersects both W_X and W_Y.
- **Direct edge weight (overlap case).** For each shared season s in W_X cap W_Y, compute the percentile differential `delta_{X,Y,s} = mean over usable stats of (pct_{X,s,x} - pct_{Y,s,x})`. Aggregate across the overlap seasons by minutes-weighted average to get `w_direct(X,Y)`. By construction `w_direct` is antisymmetric.
- **Chained edge weight (no overlap, bridgeable case).** For each bridge Z, compute `delta_{X,Y | Z} = w_direct(X,Z) + w_direct(Z,Y)`. Average over all valid Z, weighted by `min(overlap_minutes(X,Z), overlap_minutes(Z,Y))`. Antisymmetry is preserved because the construction is linear in the directed delta.
- **No edge.** If no direct overlap and no bridge Z exists, omit the edge. This is rare and intentional. HodgeRank handles sparse graphs.

### 1.4 Edge weight w(X, Y), career graph G_career

Same as 1.3 but with `W_p = full career of p` instead of the 5-season prime window. The minutes-weighted aggregation now spans the full career, so longevity contributes directly: a player with 18 high-percentile seasons accumulates more positive edge mass against shorter-career peers.

The function `src/graph.py:build_graph(player_seasons, window_fn)` is called twice:

- `build_graph(..., window_fn=prime_window(n=5))` -> G_peak
- `build_graph(..., window_fn=full_career)` -> G_career

This is the literal "same machinery, twice" of Section 2.

### 1.5 Discrete Hodge decomposition

Let G = (V, E) be one of the two graphs. Identify the antisymmetric edge function w with a vector in R^|E|. Define:

- `B_1`: |V| x |E| signed incidence matrix (vertex-edge boundary).
- `B_2`: |E| x |T| signed incidence matrix on triangles T (edge-triangle boundary), where T is the set of 3-cliques of G.

The discrete Hodge decomposition:

```
w = B_1^T s   +   B_2 phi   +   h
```

where:
- `B_1^T s` is the **gradient** of the vertex potential s (the L²-optimal global ranking).
- `B_2 phi` is the **curl** component, supported on triangles.
- `h` is **harmonic**: B_1 h = 0 and B_2^T h = 0.

Computation:
- Solve `min ||w - B_1^T s||²` via `scipy.sparse.linalg.lsqr`. This is HodgeRank: `s` is the player potential.
- Compute residual `r = w - B_1^T s`.
- Solve `min ||r - B_2 phi||²` for the curl. The curl component is `B_2 phi`.
- Harmonic `h = r - B_2 phi`. Verify `||B_1 h|| < eps` and `||B_2^T h|| < eps`.

### 1.6 Indices

- `I_H = ||h||² / ||w||²` (the "irrationality index"; this is the P_h of Xu et al. 2012).
- `I_C = ||B_2 phi||² / ||w||²` (the local-cyclicity index).
- `I_G = ||B_1^T s||² / ||w||² = 1 - I_H - I_C` (the rankable fraction).

Computed on both G_peak and G_career, giving `I_H^peak`, `I_H^career`, `I_C^peak`, `I_C^career`.

### 1.7 The small structural proposition

> **Proposition.** Let `w in R^|E|` be antisymmetric and let `a > 0`, `b in R`. Define `w'(X,Y) = a * w(X,Y)` (note: adding a constant `b` to an antisymmetric flow breaks antisymmetry unless `b = 0`; the correct statement is positive scaling). Then `I_H(w') = I_H(w)`.
>
> Stronger statement: I_H is invariant under any orthogonal transformation that preserves the gradient, curl, and harmonic subspaces, in particular under positive scalar multiplication.
>
> Counterexample to monotone invariance: replacing `w` by `sign(w) * |w|^p` for `p != 1` generally changes I_H. We construct a small 4-vertex example exhibiting this.

Two lines of proof. The point is to give the reader a feel for what I_H respects and what it does not.

### 1.8 The three ranking methods

- **HodgeRank**: the vertex potential `s` from 1.5. Direct least-squares solve.
- **PageRank**: build the directed graph where edge (X, Y) has weight `max(w(X,Y), 0)` (X beats Y), run NetworkX `pagerank` with damping 0.85.
- **Tropical eigenvector**: From scratch in `src/rankings.py`, ~30 lines of NumPy. Form the max-plus matrix `A_{XY} = w(X,Y)` (with -inf where no edge). The tropical eigenvalue is the maximum cycle mean; the tropical eigenvector is the column of `A^* = max-plus closure` corresponding to a critical vertex. Cuninghame-Green construction.

Apply each method to each graph, producing six rankings total. Tran's theorem says these can disagree arbitrarily; we observe this empirically.

## 2. Data plan

### 2.1 Source and rate limits

- Basketball-Reference.com, scraped via `requests` + `lxml`/`beautifulsoup4`.
- Rate limit: at most one request per 3 seconds, with exponential backoff on 429. Implemented in `src/scrape.py:Scraper` class (the one place a class is justified, because of stateful rate-limit tracking and on-disk cache).
- On-disk cache in `data/raw/`, keyed by URL hash. HTML files cached for 30 days; longer for the historical seasons that will never change (anything before the current season).
- `data/raw/` is gitignored. `data/processed/` is committed as parquet.

### 2.2 Pages to scrape

- Season totals pages: `/leagues/NBA_{year}_totals.html` for each year 1947 through current. (BAA seasons 1947-1949 listed as NBA in BBR's URL scheme.)
- Advanced stats: `/leagues/NBA_{year}_advanced.html` for each year where advanced metrics exist (post-1973-74 fully; BPM/VORP technically extend back further in BBR's own backfill).
- Per-game pages: `/leagues/NBA_{year}_per_game.html`.
- Player career pages: `/players/{first_letter}/{player_id}.html` for each player in V. These give birth date, hall-of-fame status, MVP vote shares, All-NBA selections.
- Awards pages: `/awards/mvp.html`, `/awards/all-nba.html`, `/players/hof.html`. Used to build the eligibility filter without per-player scraping for the first pass.

### 2.3 Validation

After scraping, spot-check three seasons against the live Basketball-Reference page:
- 1986-87 (Jordan emergent),
- 2001-02 (era boundary, full advanced stats),
- 2015-16 (modern era, Curry/Westbrook seasons).

Compare a handful of named players' per-game and advanced lines to BBR live. Document in `data/README.md`.

### 2.4 Schema

`data/processed/player_seasons.parquet` columns:

```
player_id, season, age, team, pos, G, GS, MP, FG, FGA, FG_pct, threeP, threePA, threeP_pct, FT, FTA, FT_pct, ORB, DRB, TRB, AST, STL, BLK, TOV, PTS,
PER, TS_pct, USG_pct, OWS, DWS, WS, WS_per_48, OBPM, DBPM, BPM, VORP
```

`data/processed/awards.parquet`: `player_id, season, mvp_share, all_nba_team, hof, retired`.

`data/processed/eligibility.parquet`: `player_id, eligible (bool), reason`.

### 2.5 Approximate volume

- ~ 78 seasons * 3 pages per season = ~ 234 season pages.
- ~ 300 to 500 player pages.
- At 3 seconds per request plus retries, total scrape time is on the order of 30 to 45 minutes once. Cache hits are instantaneous on rerun. This is well within the "reproducible in under 5 minutes" target *after the first cache fill*.

## 3. Repository layout

```
hodge-goat/
├── STYLE_NOTES.md           done
├── NOVELTY_CHECK.md         done
├── PLAN.md                  this file
├── README.md                written last
├── Makefile
├── requirements.txt
├── pyproject.toml
├── .python-version
├── .gitignore
├── LICENSE
├── CITATION.cff
├── .github/workflows/test.yml
├── data/
│   ├── raw/                 cached HTML, gitignored
│   ├── processed/           tidy parquet, committed
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── constants.py         minute thresholds, URLs, era boundaries, default prime window
│   ├── scrape.py            Scraper class with rate-limited cache
│   ├── normalize.py         per-season empirical CDF
│   ├── graph.py             build_graph(player_seasons, window_fn) -> antisym edge flow
│   ├── hodge.py             B_1, B_2, decompose() returning (s, curl, harmonic)
│   ├── rankings.py          hodgerank(), pagerank(), tropical_eigenvector()
│   ├── indices.py           I_H, I_C, harmonic_triangles(), top_harmonic_cycles()
│   ├── viz.py               shared style helper, all 10 figures
│   └── analysis.py          top-N tables, dimension-disagreement extraction
├── figures/                 generated vector PDFs
├── notebooks/               exploratory only
├── paper/
│   ├── hodge-goat.tex
│   ├── mathmag.sty          local copy with internal \usepackage{times} commented
│   ├── qedequation.sty      verbatim copy
│   ├── vancouver.bst        verbatim copy
│   ├── refs.bib
│   └── figures/             symlink or hard copy of ../figures
└── tests/
    ├── test_hodge.py
    ├── test_indices.py
    ├── test_rankings.py
    ├── test_graph.py
    ├── test_normalize.py
    └── conftest.py          synthetic fixtures
```

## 4. Tests, all pre-real-data

Seven mandatory tests, listed in execution order:

1. `test_hodge.py::test_4_player_hand_calculation` — 4-player toy graph with a known antisymmetric flow; grad/curl/harmonic computed by hand; assert agreement to 1e-10.
2. `test_hodge.py::test_globally_consistent_gradient_only` — construct `w = B_1^T s` for known s; assert I_H = 0, I_C = 0.
3. `test_hodge.py::test_rps_triangle_pure_curl` — pure 3-cycle: I_C > 0, I_H = 0 (no harmonic on a triangle).
4. `test_hodge.py::test_4_cycle_pure_harmonic` — 4-cycle without diagonals carrying the textbook harmonic 1-form: I_H > 0, I_C = 0.
5. `test_indices.py::test_affine_invariance_of_I_H` — verify I_H(a*w) = I_H(w) for a in {0.5, 2.0, 10.0}; verify I_H(sign(w)*|w|^2) != I_H(w) on a non-trivial example.
6. `test_graph.py::test_prime_window_selection` — synthetic player with VORP profile (1,2,5,8,9,7,4,2,1); prime 5-window is seasons 3-7; assert.
7. `test_graph.py::test_two_graph_pipeline` — 6-player synthetic roster with hand-designed peak and career profiles (one early-peak short-career, one late-peak long-career, two consensus, two cycle); assert s_peak and s_career rank these in the predicted orders; assert dimension-disagreement is detected for the deliberately mismatched players.

All tests must pass before any compute on real BBR data. The brief calls this checkpoint out and I will surface test output before proceeding.

## 5. Figures, with concrete construction notes

Numbering matches the brief. Each figure listed with the data dependency and the script entry point.

1. **Checkerboard analogue.** Three small graphs (5 to 8 players each) on which PageRank, HodgeRank, tropical eigenvector disagree in obvious named ways. Constructed by hand from Tran (2013) recipes. Script: `src/viz.py:figure_1_checkerboard()`. Independent of scrape.
2. **Hodge decomposition visualized.** 6-player graph drawn three times: raw flow, gradient (node colors + arrows), curl + harmonic remainder. Hand-constructed. Script: `figure_2_hodge_decomposition()`. Independent of scrape.
3. **Real RPS triangle, G_peak.** Find three legends X, Y, Z whose triangle has maximum curl magnitude on G_peak. Plot with edge labels showing percentile differentials. Script: `figure_3_rps_triangle()`. Depends on G_peak.
4. **Real harmonic 4-cycle.** Find four players whose 4-cycle in G_peak (or G_career, whichever yields a more legible named cycle) carries maximal harmonic mass, with the diagonals carrying near-zero curl. Likely cross-era (e.g., Wilt - Kareem - Hakeem - Shaq). Script: `figure_4_harmonic_4cycle()`. Depends on whichever graph.
5. **Top-25 lists, peak and career, side by side.** Two horizontal bar charts. x-axis is the HodgeRank potential `s`; y-axis is the player name. Sorted descending. Script: `figure_5_top25_both()`. Depends on G_peak and G_career.
6. **Method disagreement scatter, G_career.** Scatter of (HodgeRank rank, PageRank rank) for the top 50 on G_career. Named outliers labeled. Script: `figure_6_method_disagreement()`. Depends on G_career.
7. **I_H over time.** Sliding 20-year window centered at year y from 1955 to 2015 (with appropriate endpoint trimming). For each y, restrict V to players whose primes fall within [y-10, y+10]; compute I_H^peak and I_H^career on the induced subgraphs. Two curves on the same axes, distinguished by linestyle and marker shape (no color-only). Script: `figure_7_irrationality_over_time()`. Depends on full G_peak, G_career.
8. **Correlation heatmap.** 9x9 heatmap on top 100 candidates: rows/cols are s_peak, s_career, PageRank_peak, PageRank_career, Tropical_peak, Tropical_career, career WS, career VORP, MVP shares, championship count. Spearman correlations. Print numerical entries inside cells. Script: `figure_8_correlation_heatmap()`.
9. **Dimension-disagreement plot. HEADLINE IMAGE.** Scatter of (rank_peak, rank_career) for the union of top 50 from each ranking. Diagonal line drawn lightly. Named labels for:
    - On-diagonal consensus: Jordan, Kareem, LeBron, Russell, Magic, Bird, Wilt.
    - Upper triangle (peak-heavy, low career rank): Bill Walton, peak Wilt, peak Shaq, peak Curry-ish-if-it-shows.
    - Lower triangle (longevity-heavy, low peak rank): Karl Malone, John Stockton, Reggie Miller, Robert Parish, Vince Carter.
    - On-diagonal-consistent (different from "consensus"; this is the inner band): Tim Duncan, Dirk, Kobe.
   Script: `figure_9_dimension_disagreement()`. The image must be readable on a slide; iterate.
10. **Prime-window robustness.** Three side-by-side top-25 lists for prime windows of 3, 5, 7 seasons. Arrows between adjacent panels for players who change rank by >= 5 positions. Top-5 likely stable; the middle band moves. Script: `figure_10_prime_window_robustness()`.

All figures are vector PDF, serif font via matplotlib STIX or system Times under XeLaTeX, no color-only encoding (every series has a distinct marker shape and linestyle), max 5 inches wide, line weights 0.6 to 1.0 pt.

## 6. Paper structure (mirror of Segregation Surfaces; see STYLE_NOTES.md)

- Unnumbered opening prose paragraph: bar argument framing, pivot to "hidden geometry."
- Section 1: Numerical measures of greatness. (PER, WS, VORP, BPM; the GOAT checkerboard; Tran's theorem foreshadowed; the peak-vs-career second axis foreshadowed.) Uses Figure 1.
- Section 2: The pairwise comparison graph, twice. (Era normalization, prime-window selection, chained-overlap bridging; G_peak and G_career.)
- Section 3: Vector calculus on a graph. (Gradient, curl, divergence on a graph from scratch; Hodge decomposition theorem; proof on small example; cite Jiang-Lim-Yao-Ye.) Uses Figure 2.
- Section 4: Three components, three meanings. (Gradient = global ranking; curl = local RPS; harmonic = irreducible cycles. Apply on both graphs and contrast.) Uses Figures 3, 4.
- Section 5: Measuring the irrationality of the GOAT debate. (Define I_H, credit Xu et al. 2012, prove the affine-invariance proposition, give a monotone-failure counterexample, compute I_H^peak and I_H^career, state Tran's theorem.)
- Section 6: Application to 75 years of NBA data. (Six subsections, Figures 5, 6, 7, 8, 9, 10, with the dimension-disagreement subsection getting the most space and the named-player paragraphs.)
- Section 7: Resources and questions for future investigation. (Seven prompts: WNBA/college/international extension, edge-weight construction sensitivity, higher-order Hodge on simplicial complexes, I_H vs. Kemeny NP-hardness, bootstrap robustness, signature transform edge weights, lambda-interpolation phase transition between G_peak and G_career.)
- Bibliography (vancouver.bst, NLM style).
- Abstract (after the bibliography, per the template's convention).
- Author bio.

## 7. Workflow and checkpoints (where we are)

- [x] 1. Read Segregation Surfaces.
- [x] 2. Inspect template, choose compile chain (XeLaTeX with local mathmag.sty edit).
- [x] STYLE_NOTES.md surfaced and approved.
- [x] 3. NOVELTY_CHECK.md surfaced and approved.
- [ ] 4. PLAN.md surfaced (this file). **Waiting on approval.**
- [ ] 5. Scaffold repo (Makefile, gitignore, requirements, pyproject, LICENSE, CITATION.cff, CI), first commit "scaffold", show tree.
- [ ] 6. Build scraper. Spot-check three seasons against BBR live.
- [ ] 7. Build normalization, prime-window, both graphs. Hand-verify edge weights on a toy.
- [ ] 8. Implement Hodge decomposition with unit tests. **Surface pytest output.**
- [ ] 9. Implement HodgeRank, PageRank, tropical eigenvector. Verify Tran phenomenon on constructed example.
- [ ] 10. Compute on real data, produce Figures 1-10 and the correlation table. Iterate on Figure 9.
- [ ] 11. Draft paper section by section, compile after each. **Surface after Section 3.**
- [ ] 12. Final compile (xelatex + bibtex + xelatex + xelatex). Produce paper/hodge-goat.pdf.
- [ ] 13. Write README.md punchline + reproduction commands. Tag v0.1-submission.

## 8. Risks and mitigations

- **`fontspec` + `mathmag.sty` may conflict.** Mitigation: copy mathmag.sty into paper/ and comment out its internal \usepackage{times}; if qedequation breaks under xelatex, fall back to lualatex; surface failure if neither works.
- **Basketball-Reference rate limit may stiffen.** Mitigation: 3-second floor, exponential backoff on 429, persistent on-disk cache. If we hit a hard block, ask user to authenticate via a session cookie or proceed from a static snapshot.
- **Eligibility filter may produce too few pre-1973 players.** STL/BLK/VORP all start 1973-74. Mitigation: use WS for pre-1973 quartile criterion when VORP undefined. Verify Russell, Wilt, Baylor, West, Oscar, Cousy, Pettit, Mikan are in V.
- **Chained-overlap edge weights may be noisy for very-separated eras.** Mitigation: report I_H^peak and I_H^career; if the cross-era chains drive most of the harmonic mass, that is itself an article finding, not a bug. Include a small sensitivity analysis (footnote or paragraph in Sec 2): how do I_H and the top-25 change if we cap chain length at 1 vs. 2 vs. unlimited?
- **Figure 9 may not be visually clean.** Mitigation: iterate. If clouds overlap, jitter slightly, drop labels on the densest band, keep labels on the most argument-worthy outliers. Worst case, split into two side-by-side panels (top 25 and 26-50).
- **The harmonic 4-cycle may be unrecognizable.** Mitigation: search both G_peak and G_career, pick whichever produces four legends rather than four obscure players. If neither produces a "named" 4-cycle, fall back to a 5-cycle or a longer cycle and adjust the figure.
- **Em-dash slips into the manuscript.** Mitigation: Makefile `make paper` step grep-fails on `[\x{2014}]` and on " — " patterns.

## 9. Deliverables checklist (final)

- [ ] Working scrape and analysis pipeline.
- [ ] 10 publication-quality vector PDF figures in `figures/`.
- [ ] Compiled `paper/hodge-goat.pdf`, 10 to 12 pages, no em dashes.
- [ ] Passing pytest suite, seven tests minimum.
- [ ] `README.md` with one-paragraph punchline plus reproduction commands.
- [ ] `STYLE_NOTES.md`, `NOVELTY_CHECK.md`, `PLAN.md` (this) all surfaced.
- [ ] Git initialized, clean small commits, sensible messages.
- [ ] `v0.1-submission` tag at the end.
- [ ] Repo ready to push to `https://github.com/csw-research/hodge-goat`.
