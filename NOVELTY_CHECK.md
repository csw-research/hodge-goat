# NOVELTY_CHECK.md

A literature pass on the two-graph Hodge-Helmholtz GOAT construction. Question: has anyone already done this, and is the irrationality index I_H already named in the HodgeRank corpus? Conclusion: the construction is meaningfully new, and the article's contribution should be framed around three things, not one.

## 1. Method search

### HodgeRank, primary sources
- **Jiang, Lim, Yao, Ye (2011).** "Statistical Ranking and Combinatorial Hodge Theory." *Mathematical Programming* 127:203–244. The foundational paper. Introduces the discrete Hodge decomposition `w = grad(s) + curl + harmonic` on a pairwise comparison graph, identifies the gradient component with the L²-optimal global ranking, identifies the harmonic component with globally cyclic but locally acyclic inconsistencies, and uses the relative norm of the harmonic-plus-curl residual as a heuristic measure of how trustworthy the resulting ranking is. The paper does not give the harmonic-fraction scalar a name. It discusses the proportions informally as a "consistency measure." It does not apply the method to sports, and certainly not to individual all-time player rankings.
- **Lim (2020).** "Hodge Laplacians on graphs." *SIAM Review* 62:685–715. Survey of the broader Hodge-Laplacian theory on graphs and simplicial complexes. Section 6 covers ranking. Uses the same language ("inconsistency" rather than "irrationality") and again treats the proportions as diagnostics rather than as a named index.

### Follow-up applied work using P_g, P_c, P_h notation
- **Xu et al. (2012), "HodgeRank on random graphs for subjective video quality assessment," IEEE Trans. Multimedia.** Defines `P_g`, `P_c`, `P_h` as the proportions of the squared edge-flow norm in the gradient, curl, and harmonic subspaces respectively. This is the closest existing precedent for the scalar I want to call I_H. **The quantity is not new; the naming and the interpretation as "the irreducible part of the GOAT debate" are.** I need to (a) cite Xu et al. explicitly, (b) refrain from claiming I_H is a new invariant, and (c) reframe the contribution around the *meaning* assigned to I_H plus the small affine-invariance proposition rather than the bare definition.

### Application of HodgeRank to sports
- **Sizemore (2013), Wake Forest masters thesis, "HodgeRank: Applying Combinatorial Hodge Theory to Sports Ranking,"** advised by Jason Parsley. This is the most direct precedent. Sizemore applies HodgeRank to **college football and Division I men's college basketball, team-vs-team within a single season**. The thesis shows that HodgeRank generalizes Massey's method, runs it on conference-season game results, and reports gradient/curl/harmonic decompositions of the resulting edge flows. It does **not** rank individual players, does **not** consider cross-era comparison, does **not** consider peak-vs-career framing, and does **not** define a named irreducibility index.
- **Massey (1997), "Statistical models applied to the rating of sports teams,"** Bluefield College undergraduate thesis. Least-squares team rating method, which Sizemore shows is the gradient component of HodgeRank on a particular weighting. Cited in every HodgeRank-on-sports paper.
- A 2012 REU report (academia.edu) compares pairwise sports ranking methods including PageRank-style and HodgeRank-style approaches on team sports. Same limitations as Sizemore: teams within a season, no individual players, no era bridging.

I find **no published work that applies HodgeRank to individual NBA player comparisons across eras, and no published work that runs the decomposition on two parallel graphs derived from peak and full-career temporal slices of the same player set.** Both axes of the contribution survive.

### Era adjustment and cross-era comparison in basketball analytics
- The era-adjustment literature is well developed but lives in a separate community from HodgeRank. Standard moves: per-pace normalization (per 75 possessions), per-season z-scores or percentiles of advanced metrics (WS/48, BPM, VORP), and league-relative ratings. None of these constructions feed pairwise comparisons into a Hodge decomposition.
- The Basketball-Reference technical write-ups for PER, WS, BPM, VORP, and the Hollinger PER paper itself, are the closest things to "primary sources" for the scalar-index tradition. They are cited as background, not as competing methods.
- There is no paper I can find that constructs **transitive chained-overlap edge weights** between non-contemporary players (X-Z-Y where Z played both X and Y, aggregated over all such Z, weighted by overlap minutes). This is the article's most technically distinctive data-construction choice and appears to be genuinely new in the basketball-analytics literature.

### Peak-vs-career split, formally
- The peak-vs-career split is a fixture of basketball discourse but rare in academic work. The most concrete prior treatments are:
    - "The peak GOATs" series at HoopsHype and similar trade publications, which produce scalar peak rankings and scalar career rankings as two separate lists without analyzing the structural disagreement between them.
    - Sean Pradhan (2018), "Ranking regular seasons in the NBA's Modern Era using grey relational analysis," *Journal of Sports Analytics*. Ranks team-seasons (not players, not all-time) using grey relational analysis; tangentially related at best.
- I find **no academic work that formalizes peak-vs-career as two pairwise graphs and quantifies the dimension disagreement.** The "dimension-disagreement plot" (Figure 9 in the article) is a new visualization.

### Tropical eigenvector and the checkerboard analogue
- **Tran (2013), "Pairwise ranking: choice of method can produce arbitrarily different rank order,"** *Linear Algebra and its Applications* 438:1012–1024 (arXiv:1103.1110). Proves the headline theorem: for any two of {PerronRank, HodgeRank, TropicalRank} and for any prescribed pair of rankings of at least four items, there exists a comparison matrix realizing those rankings. This is exactly the "checkerboard" stand-in for the new article and must be cited as the keystone of Section 1.

## 2. What is new, in plain terms

After this pass, the article's claim to novelty is on three legs, not one:

1. **A two-graph Hodge-Helmholtz analysis of individual NBA players across the full 1946-47 to present span,** with era-bridged edge weights built from chained-overlap percentile differentials. The graph-twice construction (G_peak from prime windows, G_career from full careers) and the chained-overlap edge construction are the article's data-side contributions.
2. **The dimension-disagreement plot and the named-player taxonomy it produces** (consensus, peak-heavy, longevity-heavy, on-diagonal-consistent). This is a new visualization that gives basketball readers something they can argue about, anchored in real math.
3. **The framing of the harmonic-proportion scalar as an "irrationality index" of the debate itself,** together with the small structural proposition that it is invariant under affine rescaling of the edge weights but not under arbitrary monotone transformations. The quantity is the same one that Xu et al. (2012) call P_h; the *name*, the *interpretation*, and the *invariance result* are the contributions.

## 3. What the article should NOT claim

- **Do not claim the harmonic-proportion scalar is a new invariant.** Xu et al. (2012) and the broader HodgeRank corpus already compute it. Introduce it with full credit: "Xu et al. (2012) call this quantity P_h; we will call it the *irrationality index* I_H, since in our setting it measures the fraction of the GOAT-debate signal that no ranking method can resolve."
- **Do not claim HodgeRank has never been applied to sports.** Sizemore (2013) did so for team-vs-team college basketball and football. Cite him in Section 1 or 3 as the prior application. The article's contribution is the move from team-vs-team-within-season to individual-player-across-eras, plus the two-graph framing.
- **Do not claim a new theorem in pairwise ranking.** Tran (2013) is the headline structural theorem and the article quotes it. The article's small theorem (affine invariance of I_H) is a *structural observation*, not a deep result. Frame accordingly: a proposition, two lines of proof, presented for completeness.

## 4. Refined contribution paragraph (to use in the abstract and Section 1)

> We adapt the discrete Hodge decomposition of Jiang, Lim, Yao, and Ye to the problem of comparing NBA players across 75 years of league history. We build the pairwise dominance graph twice, once from each player's prime five-season window and once from each player's full career, using era-normalized box-score differentials and a chained-overlap construction to bridge non-contemporary pairs. Running HodgeRank, PageRank, and the tropical eigenvector on each graph, we observe Tran's "arbitrarily different rankings" phenomenon in the wild. The fraction of each graph's edge flow that lies in the harmonic subspace, denoted I_H, is what we call the *irrationality index* of the corresponding debate: the portion no ranking method can resolve. The peak and career indices disagree, and the disagreement, visualized as a scatter of (rank_peak, rank_career), separates basketball's consensus immortals from its peak-heavy and longevity-heavy archetypes.

## 5. References to add to refs.bib because of this check

- Jiang, Lim, Yao, Ye 2011 (already planned)
- Lim 2020 (already planned)
- Tran 2013 (already planned)
- Sizemore 2013 Wake Forest thesis (**added because of this check**)
- Massey 1997 (already planned)
- Xu, Huang, Yan, Lin, Chen, Yao 2012 "HodgeRank on random graphs for subjective video quality assessment" IEEE TMM (**added because of this check**, gives prior naming of P_g, P_c, P_h)
- Hollinger 2002 (PER), Basketball-Reference technical write-ups for WS, BPM, VORP (already planned)
- Hunter-Warioba 2021 Segregation Surfaces (already planned)
- 2 to 3 era-adjustment references; candidates include Pradhan 2018 and the Bayesian-hierarchical NBA modeling line

## 6. Sources consulted (for this check)

- [Jiang, Lim, Yao, Ye 2011 (preprint)](https://arxiv.org/abs/0811.1067)
- [Jiang, Lim, Yao, Ye 2011 (published)](https://link.springer.com/article/10.1007/s10107-010-0419-x)
- [Sizemore 2013 thesis](https://wakespace.lib.wfu.edu/bitstream/handle/10339/38577/Sizemore_wfu_0248M_10444.pdf)
- [Tran 2013](https://arxiv.org/abs/1103.1110)
- [Xu et al. 2012, HodgeRank on Random Graphs](https://yao-lab.github.io/publications/TMM12-final.pdf)
- [Lim 2020 lecture notes precursor](http://www2.stat.duke.edu/~sayan/JMM/hodge.pdf)
- [Hodge theory-based biomolecular data analysis (Nature Sci Rep 2022)](https://www.nature.com/articles/s41598-022-12877-z)
- [HodgeRank as a tool for social-representation structure (Frontiers in Physics 2024)](https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2024.1333727/full)
- Pradhan 2018, *Journal of Sports Analytics*, NBA modern-era ranking via grey relational analysis (background only)
