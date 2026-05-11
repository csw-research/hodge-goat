# data/

Source: Basketball-Reference.com. Scraping is rate-limited (one request per 3 seconds, exponential backoff on 429).

## Layout

- `raw/` — cached HTML, keyed by URL hash. **Not committed** (see `.gitignore`).
- `processed/` — tidy parquet files. Committed.

## Processed schema (planned)

- `player_seasons.parquet`
  `player_id, season, age, team, pos, G, GS, MP, FG, FGA, FG_pct, threeP, threePA, threeP_pct, FT, FTA, FT_pct, ORB, DRB, TRB, AST, STL, BLK, TOV, PTS, PER, TS_pct, USG_pct, OWS, DWS, WS, WS_per_48, OBPM, DBPM, BPM, VORP`
- `awards.parquet`
  `player_id, season, mvp_share, all_nba_team, hof, retired`
- `eligibility.parquet`
  `player_id, eligible (bool), reason`

## Era boundaries for missing stats

- STL, BLK: introduced 1973-74.
- 3P, 3PA, 3P%: introduced 1979-80.
- BPM, VORP: Basketball-Reference computes back to 1973-74.
- Per-game tables exist for the full 1946-47 to present range; advanced tables do not.

## Validation

Three reference seasons spot-checked against live Basketball-Reference pages:
- 1986-87 (Jordan, Bird, Magic at peak).
- 2001-02 (full advanced-stats availability).
- 2015-16 (Curry 73-win season, modern data layout).

Validation notes are appended here after each scrape.
