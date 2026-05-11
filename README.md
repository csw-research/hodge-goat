# hodge-goat

Companion code for a Mathematics Magazine article applying the discrete Hodge decomposition to the NBA all-time player-comparison problem.

The article builds the pairwise dominance graph twice (peak and full-career) over players from 1946-47 onward, runs HodgeRank, PageRank, and the tropical eigenvector on each, and reports two *irrationality indices* `I_H^peak` and `I_H^career` measuring the fraction of each debate that no ranking method can resolve.

**This README is a placeholder.** The one-paragraph punchline (top-5 lists, I_H values, headline finding) and the full reproduction instructions will be filled in once the analysis pipeline produces final numbers.

## Reproducing the paper (planned commands)

```
make setup     # creates .venv and installs requirements
make data      # scrapes Basketball-Reference into data/raw/, builds data/processed/
make test      # runs pytest
make figures   # regenerates figures/*.pdf from cached data
make paper     # compiles paper/hodge-goat.pdf with XeLaTeX + bibtex
make all       # the whole pipeline
```

## License

Code: MIT (see `LICENSE`). The paper text itself is copyright Chisondi Warioba and Mathematics Magazine upon acceptance.

## Citation

See `CITATION.cff`.
