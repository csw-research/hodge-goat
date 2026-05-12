# hodge-goat

Companion code for the Mathematics Magazine article *Geometry of a GOAT*. The article applies the discrete Hodge decomposition of Jiang, Lim, Yao, and Ye (Math. Program. 127, 2011) to NBA player comparison across 75 years of league history. We build the pairwise dominance graph twice on a vertex set of 444 eligible players (1946–47 to 2023–24), once from each player's prime five-season window and once from his full career, with chained-overlap edges bridging non-contemporary pairs. The harmonic component of each edge flow gives a scalar `I_H` we call the **irrationality index** of the debate: the portion that no ranking method can resolve. On the all-time graph we measure `I_H^peak = 0.0017` and `I_H^career = 0.0041` — both small, but with the career index reliably larger and both stable when the dominance stat is varied across PER, Win Shares, VORP, and total points.

Peak HodgeRank top 5: **Wilt Chamberlain, Michael Jordan, Larry Bird, David Robinson, Charles Barkley.** Career HodgeRank top 5: **LeBron James, Chris Paul, Shaquille O'Neal, Anthony Davis, Kevin Durant.**

## Reproducing the paper

Requires Python 3.11 (installed via `pyenv` or directly), GNU make, XeLaTeX, and bibtex.

```
make setup     # creates .venv and installs the pinned requirements
make data      # scrapes Basketball-Reference into data/raw/, builds data/processed/
make test      # runs the 14-test pytest suite (all must pass before make figures)
make figures   # regenerates figures/*.pdf from the cached parquets
make paper     # compiles paper/hodge-goat.pdf with XeLaTeX + bibtex
make all       # the whole pipeline end to end
```

The first run of `make data` takes about ten minutes because of the polite 3-second rate limit on Basketball-Reference; subsequent runs hit the local HTML cache in `data/raw/` and finish in seconds. The `paper` target runs an em-dash regex check on the .tex source and fails the build on any U+2014 character or spaced U+2013, in line with the article's typographic commitment.

## Repository layout

```
hodge-goat/
├── STYLE_NOTES.md        notes from reading Hunter and Warioba (2021)
├── NOVELTY_CHECK.md      literature pass before any code was written
├── PLAN.md               math, data, figures, timeline; agreed-on plan
├── Makefile              setup, data, figures, paper, test, lint, all
├── requirements.txt      pinned versions
├── pyproject.toml        ruff and black config
├── .python-version       3.11.9
├── LICENSE               MIT
├── CITATION.cff
├── .github/workflows/test.yml    runs pytest on push
├── data/
│   ├── raw/              cached HTML from Basketball-Reference (gitignored)
│   ├── processed/        tidy parquet output (committed)
│   └── README.md         source, rate limits, schema, era boundaries
├── src/
│   ├── constants.py      URLs, era boundaries, eligibility thresholds, dominance stat
│   ├── scrape.py         polite scraper with on-disk cache and rate limit
│   ├── normalize.py      per-season z-score-percentile transform
│   ├── graph.py          DominanceGraph dataclass and build_graph
│   ├── hodge.py          weighted Hodge decomposition (gradient, curl, harmonic)
│   ├── indices.py        I_H, I_C, harmonic-triangle and 4-cycle detectors
│   ├── rankings.py       HodgeRank, PageRank, Tropical Eigenvector
│   ├── awards.py         MVP, All-NBA First Team, Hall of Fame parsers
│   ├── eligibility.py    the eligibility filter
│   └── viz.py            all ten figures
├── scripts/
│   ├── validate_scrape.py    spot-checks three named seasons
│   ├── run_pipeline.py       runs the full data + decomposition pipeline
│   ├── make_figures.py       regenerates every figure
│   └── multi_signal.py       robustness across PER/WS/VORP/PTS
├── figures/              published vector PDFs
├── paper/
│   ├── hodge-goat.tex
│   ├── hodge-goat.pdf
│   ├── mathmag.sty       local copy with internal \usepackage{times} commented
│   ├── qedequation.sty
│   ├── vancouver.bst
│   ├── refs.bib
│   └── figures/          copies of ../figures for the LaTeX include path
└── tests/                pytest suite; 14 tests, all pass
```

## What's in the paper

The article opens with a prose paragraph framing the GOAT debate as a measurement problem with at least four irreducible axes of ambiguity (impact stat, peak vs career, ranking method, harmonic remainder). Section 1 reports a 4×4 cross-signal Spearman correlation table on real top-100 data (PER vs WS = 0.72, PER vs PTS = 0.54, WS vs PTS = 0.26) and introduces a Tran's-theorem witness as the article's "checkerboard problem." Section 2 builds the peak and career graphs from the same `build_graph` call. Section 3 introduces the discrete Hodge decomposition from scratch. Section 4 walks through the three components on real-data examples. Section 5 defines `I_H`, proves an affine-invariance proposition, and gives the multi-signal robustness numbers. Section 6 is the named-player section anchored by Figure 9 (the dimension-disagreement scatter). Section 7 closes with seven research prompts.

## License

Code: MIT (see `LICENSE`). The paper text is copyright Chisondi Warioba and *Mathematics Magazine* upon acceptance.

## Citation

See `CITATION.cff` for the repository citation. The paper itself, once published, supersedes any preprint reference.
