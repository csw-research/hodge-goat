# STYLE_NOTES.md

Notes after reading Hunter and Warioba, "Segregation Surfaces," *Mathematics Magazine* 94:3 (2021), 163–172, and inspecting `MathMagTemplate_9_24-1`. These are the stylistic, structural, and typographic constraints the Hodge-Helmholtz GOAT article must satisfy. Updated to incorporate the peak-vs-career framing as the article's organizing tension.

## 1. What Segregation Surfaces does well

### Opening move
The article opens with a single prose paragraph that does three things in five sentences: (a) names a problem the reader already cares about (measuring segregation), (b) credits the existing scalar-index tradition without dismissing it, and (c) plants the flag for the article's contribution by pivoting the word "geometric" into the foreground. It does NOT open with a definition or theorem. The very first sentence is conversational: "Over the past half century, social scientists have devised a clever assortment of tools to measure the nature and extent of segregation."

The Hodge-Helmholtz paper must mirror this. Open with prose. Frame the GOAT debate as a measurement problem with a long tradition (PER, Win Shares, VORP, BPM) and pivot the word "structure" (or "geometry") to claim the new contribution. The first sentence should evoke a familiar bar argument and pivot toward the claim that the GOAT debate has a hidden geometry that can be measured.

### The checkerboard problem rhetorical device
This is the engine of the whole paper. The construction is:
1. Define the existing scalar measure (the index of dissimilarity D).
2. Construct a small, visual, intuitive example (three 8×4 checkerboard patterns) on which the existing measure returns the *same value* (D = |2p − 1| in all three cases).
3. Point out that "the first pattern seems objectively more segregated than the third," appealing to the reader's eye, not to any prior formalism.
4. Use this gap between human intuition and the existing index as the motivation for everything that follows.

The Hodge-Helmholtz analogue is **Tran's theorem**: HodgeRank, PageRank, and tropical eigenvector can produce *arbitrarily different rankings* on the same data. Figure 1 of the new paper must do for the GOAT debate what Figure 1 of Segregation Surfaces does for segregation: show three small player graphs (4 to 8 players each) where the three classical ranking methods disagree in obvious, named ways, and invite the reader to feel the disagreement before any formalism arrives.

There is also a *second checkerboard moment* in the new paper that is not present in the original: the peak-vs-career split. The same edge-weight construction, applied to slightly different temporal windows (one prime season vs. full career), produces *different* rankings of the same players. This second ambiguity is on a different axis from Tran's theorem (Tran-style disagreement is across methods; peak-vs-career disagreement is across data slices), and the article gets to use both axes. Section 1 foreshadows this, Section 2 builds both graphs, Section 6 visualizes the disagreement in Figure 9.

### The escalation ladder
The original paper escalates through measures, each addressing a defect in the prior one:
- D (Duncan-Duncan index of dissimilarity): scalar, simple, but suffers the checkerboard problem.
- S (O'Sullivan-Wong surface-based index): solves the checkerboard problem via kernel-smoothed density surfaces.
- G_C (gradient-along-contour index): extracts a geometric quantity (gradient magnitude on the 50% contour) that captures *how sharp* the segregation boundary is.
- G_R (gradient-over-region index): handles the case where no 50% contour exists.

Each step is motivated by a concrete failure of the previous step on a real or constructed example. The reader is never asked to accept a new construction on faith; they are shown the wound that the new construction sutures.

The Hodge-Helmholtz paper's escalation:
- Existing scalar indices (PER, WS, VORP, BPM): fail to model *pairwise* dominance, fail to compare across eras coherently, conflate peak and longevity into a single number.
- Pairwise comparison graph with era-bridged edge weights, **built twice** (G_peak from prime windows, G_career from full careers): solves cross-era comparison, captures relational structure that scalar indices destroy, and separates the two axes of greatness.
- HodgeRank (gradient component on each graph): extracts the L²-optimal global ranking on each axis.
- Curl and harmonic components: reveal what HodgeRank (or any ranking) is forced to discard.
- The irrationality indices I_H^peak and I_H^career: two scalars measuring how much of the data is *unrankable in principle* under each lens.

This ladder must be visible in the section structure. The escalation now has both a vertical step (from scalar to graph to decomposition to index) and a horizontal step (from one graph to two), and the Section 2 title "The pairwise comparison graph, twice" makes the horizontal step explicit.

### Real data with named places
Baltimore, near-west Chicago suburbs, San Francisco's India Basin and Central Waterfront, Denver, Riverside, Clark County, Fresno, San Bernardino, New York County, Bronx. Every abstract construction is grounded in a place the reader can imagine. The Hodge-Helmholtz paper must do this with player names: not "player 1" and "player 2," but Jordan, Hakeem, Kareem, Russell, Magic, LeBron, Curry, Wilt.

The peak-vs-career framing makes named players *essential*. The dimension-disagreement plot (Figure 9) is meaningless without specific players in the off-diagonal regions. The brief calls out Bill Walton, Karl Malone, Wilt Chamberlain, and Tim Duncan as the kinds of players who *must* be named: Walton lands high on peak and low on career because his prime was short and injury-shortened, Malone the inverse, Duncan likely on or near the diagonal (consistent and long), Chamberlain probably peak-heavy. Each named player gets a paragraph in Section 6 explaining *why* the math sorted them where it did, anchoring the formalism in a basketball argument the reader has already had.

The harmonic 4-cycle figure especially has to name four legends the reader recognizes, or the figure does not work. Same for the rock-paper-scissors triangle.

### Closing "Resources and questions for future investigation"
Six bullet points, each one a self-contained research prompt that a motivated undergraduate could plausibly attack. The prompts span: extending the construction (more than two groups, different domains), connecting to other surface families (analytic surfaces with closed-form GC and GR), and cross-domain applications (baseball umpires, ultrasound imaging, Huff retail models). This section is part of what the Allendoerfer committee rewarded; it functions as an invitation to the reader to keep working after the article ends.

The new paper needs seven concrete prompts (the brief seeds seven, including the new one about a continuous deformation parametrized by lambda in [0,1] interpolating between G_peak and G_career and looking for a phase transition in the dimension-disagreement plot).

### Figure cadence
Seven figures plus one correlation table over ten pages: roughly one visual every page and a quarter. Every figure carries argumentative weight. Figure 1 sets up the checkerboard problem. Figure 2 shows kernel smoothing solving it. Figures 3, 5, 6 anchor abstractions in named cities. Figure 4 honestly discusses the parameter-dependence of the construction (under- vs. oversmoothing) rather than hiding it. Figure 7 is the comparison-of-methods scatter. Table 1 is the cross-validation against other indices.

The Hodge-Helmholtz paper has more figures (8 to 10 plus a correlation heatmap) over 10 to 12 pages, which is a slightly denser cadence. This is justified because the article has two graphs to walk the reader through, and the dimension-disagreement plot needs space. The cadence target: roughly one visual every page. The most important single image is **Figure 9 (the dimension-disagreement plot)**: it is the article's headline image, the equivalent of Figure 3 (Baltimore choropleth) in Segregation Surfaces but more conceptually loaded. Iterate on it until it can stand alone on a slide.

Figure 10 (prime-window robustness across 3, 5, 7 year windows with arrows showing rank shifts) plays the same role that Figure 4 plays in the original paper: it honestly surfaces a parameter-sensitivity rather than hiding it. The reader sees that the top 5 are stable across choices but that names further down the list move, and trusts the paper more for it.

### Math level
Third-semester calculus (gradient, contour integral, double integral over a region), Bayes' theorem (one application, Equation 4), kernel density estimation introduced from the definition. No reference to differential forms, manifolds, exterior derivatives, or Hodge theory in the abstract sense, even though the construction lives in exactly that world. The reader is led through every formula.

The new paper must do the same. The discrete Hodge decomposition is *secretly* a statement about cochain complexes, exterior derivatives on a simplicial complex, and the Hodge Laplacian. None of those words can appear in the body. Instead: "gradient on a graph," "curl on a triangle," "divergence at a vertex," "rotational versus irrotational pieces." Define each on the small example before stating the general theorem. The small structural theorem (I_H invariance under affine rescaling of edge weights) is proved at the level of an inner-product computation and a one-line argument, accessible to a linear-algebra student.

### Tone
Conversational and confident but never glib. First-person plural ("we") used throughout. Sentences vary in length; technical sentences are short. Footnotes are rare and only used to credit a prior near-relative of an idea (e.g., the footnote on Reardon and O'Sullivan's π̃_{pm}). The Math Mag house style is "talking to a smart undergraduate," not "writing a journal paper."

When discussing named players, the tone leans slightly more colloquial than the rest of the paper, because the reader is being invited into a familiar argument. "Bill Walton's prime was short and luminous" is the right register; "Bill Walton exhibits a high peak-percentile-rank to career-percentile-rank ratio" is not.

### Length and layout
Body text in the original occupies pages 163–171; pages 171–172 are references and biographies. So the article proper is about 9 pages of body plus references, total 10 pages in the journal template. The new article targets 10 to 12 pages, slightly longer because of the two-graph framing.

### Author bios
One short paragraph per author, casual, personal, with one or two specific human details (transplanted Chicagoan, hikes in mountains; senior triple-majoring in Physics/Chemistry/Biology, plays soccer, rewatches the original Star Wars). The new paper's bio should match this register: PhD UChicago 2025, postdoc Stanford, Pleasanton with partner, expecting a child, plays Catan, writes literary fiction under C.S. Ward.

### Summary
The summary at the end (page 172) is a single paragraph of prose, names the tools (Bayes' theorem, kernel density estimation, third-semester calculus), names the contribution (two new segregation measures), and states the data domain (United States census). The new paper's abstract should be similarly compact and must explicitly mention both axes: pairwise comparison graphs (peak and career), discrete Hodge decomposition, three ranking methods, two irrationality indices, 75 years of NBA data.

## 2. What the template enforces

### Files present in `MathMagTemplate_9_24-1`
- `Math_Mag_Template.tex`: the example/instruction file.
- `Math_Mag_Template.pdf`: rendered output to compare against.
- `mathmag.sty`: the main style file (loads `times`, AMS packages, `graphicx`, `color`, `url`, `hyperref`, defines page geometry 30pc × 52pc, theorem/proof/biog/abstract environments).
- `qedequation.sty`: provides the end-of-proof box adjacent to display math.
- `vancouver.bst`: NLM/Vancouver bibliography style. **Mandatory for the 2024-onward house style.**
- `VancouverExamples.bib`: example bib entries.
- `Vancouver.tex`: detailed write-up of how to format each reference type.

### Required preamble pattern (from `Math_Mag_Template.tex`)
```
\documentclass{article}
\usepackage{mathmag}
\usepackage{cite}
\theoremstyle{theorem}
\newtheorem{theorem}{Theorem}
\theoremstyle{definition}
\newtheorem*{definition}{Definition}
\newtheorem*{remark}{Remark}
```

### Required structural elements
- `\title{}` and `\author{}` block (commented out for blind submission, filled in after provisional accept).
- `\maketitle`
- Body in `\section{...}` (first word capitalized, rest lowercase) and `\subsection{...}` (inline, bold).
- Theorems in italic via `theorem` style; proofs in roman with auto QED.
- Numbered equations only when referenced; placed at right.
- Tables use "open" style: rules above and below the heading, single rule at end. Use `\abrule` and `\brule`.
- Captions go *above* tables and *below* figures.
- `\bibliographystyle{vancouver}` + `\bibliography{refs}`.
- `\begin{abstract} ... \end{abstract}` placed *after* the bibliography (journal convention).
- `\begin{biog} \item [Name] (ORCID) ... \end{biog}` for author bios at end.
- `\begin{acknowledgment} ... \end{acknowledgment}` block.
- 14-page maximum; 10 to 12 pages target.

### Figure typography per the template
- Line weight at least 0.5 pt.
- Fonts in figures: Times New Roman, 9 pt labels, 8 pt axes.
- Raster minimum 300 dpi.
- Maximum width 5 inches.
- Prefer vector (EPS, PDF, SVG).
- Do not scale figures in the `.tex` source.

I will configure Matplotlib to honor these: `serif` family resolving to Times via STIX (or the system Times when XeLaTeX is in use), 9 pt label and 8 pt tick defaults, vector PDF output, no figure greater than 5 inches wide, line widths from 0.6 to 1.0 pt. No color-only encoding: every distinguishing feature also uses linestyle or marker shape, so the print conversion to black & white preserves the reading.

## 3. Compile chain: resolved

The brief reaffirms XeLaTeX as non-negotiable. The template ships for `pdflatex` via `\usepackage{times}` inside `mathmag.sty`, which is incompatible with `fontspec`. Path forward:

- Use **XeLaTeX** for the main paper.
- Comment out or guard the `\usepackage{times}` line in a local copy of `mathmag.sty` (kept inside `paper/`), or `\let\usepackage@old\usepackage` and shim it. Cleanest option: copy `mathmag.sty` into `paper/` and edit *only* that copy to remove the `\usepackage{times}` call, since `fontspec` will set Times directly. The original `mathmag.sty` upstream is left alone.
- Add `\usepackage{fontspec}` and `\setmainfont{Times New Roman}` (with `\setmathrm{Times New Roman}` if needed). Verify that `amsmath`, `amsthm`, `amsfonts`, `amssymb`, `qedequation`, `theorem`, `definition`, `remark`, `biog`, `acknowledgment`, and `abstract` environments still compile.
- Validate against `Math_Mag_Template.pdf` to make sure layout matches.
- The Makefile target `make paper` will run: `xelatex hodge-goat.tex && bibtex hodge-goat && xelatex hodge-goat.tex && xelatex hodge-goat.tex` from `paper/`.
- Em-dash regex check: `grep -nP '[\x{2014}]|[\x{2013}][[:space:]]' paper/hodge-goat.tex` and fail the build if there is a match.

If `fontspec` + `mathmag.sty` cannot be reconciled (e.g., qedequation breaks), fallback is LuaLaTeX, which also handles `fontspec` and tends to be more forgiving with legacy TeX font commands. If neither works, I will surface the failure and ask, rather than silently falling back to pdflatex.

## 4. Constraints carried from the brief

- No em dashes anywhere in the manuscript. Use colons, semicolons, periods. Regex check at build time.
- Math level: third-semester calculus, linear algebra, Bayes' theorem.
- Body length 10 to 12 pages.
- Bibliography minimum 15 entries.
- Open with prose, not a definition.
- Bibliography compiled via `bibtex` against `vancouver.bst`.
- Tone: conversational, rigorous, define every non-elementary term, cite primary sources.
- 8 to 10 figures plus a correlation heatmap.

## 5. What I take from all this for the Hodge-Helmholtz paper

- **Opening prose.** Section 0 (unnumbered intro paragraph) opens with a bar-argument framing of the GOAT debate and pivots to "hidden geometry," mirroring the original's pivot to "geometric patterns."
- **Section 1: Numerical measures of greatness.** PER, WS, VORP, BPM as the scalar-index tradition. Construct the "GOAT checkerboard" using a Tran-style 4-to-8-player graph on which HodgeRank, PageRank, and tropical eigenvector disagree. Foreshadow the second axis: "and we have not even decided whether to compare players at their peaks or across their full careers."
- **Section 2: The pairwise comparison graph, twice.** Build G_peak and G_career side by side. Define era normalization (per-season empirical CDF, 1500-minute threshold), prime-window selection (5-year contiguous block maximizing summed VORP, with robustness check across 3, 5, 7), and the longevity weighting for the career graph. Make it explicit and visible that the article runs the same machinery on both graphs.
- **Sections 3 and 4: Vector calculus on a graph; Three components, three meanings.** Introduce gradient/curl/divergence on the small 6-player example. State the Hodge decomposition theorem. Walk through the three components and what each means. Apply on both G_peak and G_career; the rock-paper-scissors triangle (Figure 3) is computed on G_peak because RPS cycles are vivid there, and the harmonic 4-cycle (Figure 4) is computed on whichever graph yields a more striking and recognizable named cycle.
- **Section 5: Measuring the irrationality of the GOAT debate.** Define I_H, prove the small structural proposition (affine rescaling invariance, monotone-transformation failure), compute both I_H^peak and I_H^career, state Tran's theorem as the punchline. Discuss what it means that one index is larger than the other: if I_H^peak > I_H^career, the peak debate is more irreducibly cyclic than the career debate, which has interpretive weight.
- **Section 6: Application to 75 years of NBA data.** This is the longest section. Subsections:
    1. Two top-25 rankings (Figure 5).
    2. Method-disagreement (Figure 6, on G_career).
    3. Irrationality over time (Figure 7, both curves).
    4. Correlation heatmap (Figure 8).
    5. **Dimension disagreement (Figure 9, the headline image).** Two-to-three paragraphs walking through named players: a consensus paragraph (Jordan, Kareem, LeBron, Russell), a peak-heavy paragraph (Walton, Chamberlain at peak), a longevity-heavy paragraph (Malone, Stockton, Reggie Miller), an on-diagonal-consistent paragraph (Duncan).
    6. Prime-window robustness (Figure 10).
- **Section 7: Resources and questions for future investigation.** Seven prompts, including the new lambda-interpolation prompt.
- **Bibliography, author bio, abstract** in the convention described above.
- **Figures.** Configured via a shared `src/viz.py` style helper that sets the serif font, sizes, linestyles, marker shapes; all 10 figures emit vector PDFs into `figures/`; the Makefile target `make figures` regenerates from cached data without rescraping.
- **Tests.** Seven mandatory tests (the original five plus the two new ones: prime-window selection on a synthetic unimodal-VORP player, and the two-graph pipeline on a 6-player synthetic roster with hand-designed peak and career profiles). All must pass before any compute on real data.

## 6. Departures from the brief I want to flag

1. **`mathmag.sty` edit for XeLaTeX.** I will copy `mathmag.sty` into `paper/` and comment out its `\usepackage{times}` to make `fontspec` work cleanly. The upstream template directory is not modified.
2. **`cite` package warning.** The template `\usepackage{cite}`s the package twice in the example file. I include it once.
3. **Abstract placement.** The template puts the abstract *after* the bibliography. I follow it.
4. **Tropical eigenvector.** Implemented from scratch in `src/rankings.py` via max-plus iteration (Cuninghame-Green style); no tropical-geometry library.
5. **Edge weight on G_career vs G_peak.** I will write `src/graph.py` such that the same `build_graph(...)` function builds both, parametrized by the season-aggregation strategy (prime-window slice vs. minutes-weighted full-career average). This keeps the two-graph machinery DRY and makes Section 2 truthful when it says "the same construction, twice."
