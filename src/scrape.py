"""Basketball-Reference scraper with on-disk cache, rate limiting, and parsers."""

from __future__ import annotations

import hashlib
import io
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment

from src.constants import (
    ADVANCED_FIRST_SEASON,
    BACKOFF_BASE_SECONDS,
    BBR_BASE_URL,
    CURRENT_SEASON_END,
    FIRST_SEASON_END,
    MAX_RETRIES,
    PROCESSED_DIR,
    RATE_LIMIT_SECONDS,
    RAW_DIR,
    REQUEST_TIMEOUT_SECONDS,
    USER_AGENT,
)

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Low-level scraper
# ----------------------------------------------------------------------------
@dataclass
class Scraper:
    """Polite Basketball-Reference fetcher with on-disk HTML cache.

    Each fetched URL is cached under ``RAW_DIR / "<sha1>.html"``. The cache key
    is the URL; cache hits never hit the network.

    Parameters
    ----------
    cache_dir : Path, optional
        Where to store cached HTML. Defaults to ``data/raw/``.
    rate_limit_seconds : float, optional
        Minimum interval between *network* requests. Cache hits do not delay.
    user_agent : str, optional
        HTTP User-Agent string. Defaults to a project-identifying value.
    """

    cache_dir: Path = RAW_DIR
    rate_limit_seconds: float = RATE_LIMIT_SECONDS
    user_agent: str = USER_AGENT

    def __post_init__(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_request_time: float = 0.0
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": self.user_agent})

    # -- public API ----------------------------------------------------------
    def get(self, url: str, *, refresh: bool = False) -> str:
        """Fetch a URL, caching the response on disk.

        Parameters
        ----------
        url : str
            Absolute URL to fetch.
        refresh : bool, optional
            If True, ignore any cached HTML and re-fetch. Defaults to False.

        Returns
        -------
        str
            HTML text.
        """
        cache_path = self._cache_path(url)
        if cache_path.exists() and not refresh:
            return cache_path.read_text(encoding="utf-8")
        text = self._fetch(url)
        cache_path.write_text(text, encoding="utf-8")
        return text

    # -- internals -----------------------------------------------------------
    def _cache_path(self, url: str) -> Path:
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.html"

    def _respect_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_time
        wait = self.rate_limit_seconds - elapsed
        if wait > 0:
            time.sleep(wait)

    def _fetch(self, url: str) -> str:
        for attempt in range(1, MAX_RETRIES + 1):
            self._respect_rate_limit()
            self._last_request_time = time.monotonic()
            try:
                resp = self._session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            except requests.RequestException as exc:
                log.warning("attempt %d: network error on %s: %s", attempt, url, exc)
                self._sleep_backoff(attempt)
                continue
            if resp.status_code == 200:
                return resp.text
            if resp.status_code == 429:
                log.warning("attempt %d: 429 rate-limited on %s", attempt, url)
                self._sleep_backoff(attempt)
                continue
            if 500 <= resp.status_code < 600:
                log.warning("attempt %d: %d server error on %s", attempt, resp.status_code, url)
                self._sleep_backoff(attempt)
                continue
            resp.raise_for_status()
        raise RuntimeError(f"failed to fetch {url} after {MAX_RETRIES} attempts")

    @staticmethod
    def _sleep_backoff(attempt: int) -> None:
        time.sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))


# ----------------------------------------------------------------------------
# Table extraction helpers
# ----------------------------------------------------------------------------
def _unwrap_html_comments(html: str) -> str:
    """Basketball-Reference wraps secondary tables in HTML comments. Unwrap them.

    Many tables on BBR season pages are inside ``<!-- ... -->`` blocks to keep
    them from rendering on initial page load. The actual ``<table>`` markup is
    intact inside the comment.
    """
    soup = BeautifulSoup(html, "lxml")
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        text = str(comment)
        if "<table" in text:
            comment.replace_with(BeautifulSoup(text, "lxml"))
    return str(soup)


def _extract_table_by_id(html: str, table_id: str) -> pd.DataFrame | None:
    """Return the BBR table with ``id == table_id`` as a DataFrame, or None.

    Column names are normalized: ``Team -> Tm`` so downstream code can use a
    single name across the BBR layout history.
    """
    unwrapped = _unwrap_html_comments(html)
    soup = BeautifulSoup(unwrapped, "lxml")
    table = soup.find("table", id=table_id)
    if table is None:
        return None
    # pandas.read_html parses the table including thead/tbody structure.
    df = pd.read_html(io.StringIO(str(table)), flavor="lxml")[0]
    # Drop repeated header rows (BBR repeats the header every 20-ish rows).
    if "Rk" in df.columns:
        df = df[df["Rk"].astype(str) != "Rk"].copy()
    # Some columns come in as MultiIndex when colgroups are present; flatten.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[-1] for c in df.columns]
    # Normalize "Team" -> "Tm" (BBR changed the header label in a recent
    # site refresh; the data is the same).
    if "Team" in df.columns and "Tm" not in df.columns:
        df = df.rename(columns={"Team": "Tm"})
    df = df.reset_index(drop=True)
    return df


_NAME_DATA_STATS: tuple[str, ...] = ("name_display", "player", "name_full")


def _extract_player_id(html: str, table_id: str) -> pd.Series:
    """Return a pd.Series of BBR player_id slugs aligned to the rows of the table.

    BBR puts the slug in three redundant places:
        - ``<td data-stat="name_display" data-append-csv="jordami01">``  (newer)
        - the anchor href ``<a href="/players/j/jordami01.html">``       (always)
        - ``data-stat="player"`` on older layouts (legacy)

    We try ``data-append-csv`` first, then the anchor href.
    """
    unwrapped = _unwrap_html_comments(html)
    soup = BeautifulSoup(unwrapped, "lxml")
    table = soup.find("table", id=table_id)
    if table is None:
        return pd.Series(dtype="object")
    ids: list[str | None] = []
    body = table.find("tbody")
    if body is None:
        return pd.Series(dtype="object")
    for row in body.find_all("tr"):
        if "thead" in row.get("class", []):
            continue
        cell = None
        for stat in _NAME_DATA_STATS:
            cell = row.find("td", attrs={"data-stat": stat})
            if cell is not None:
                break
        if cell is None:
            ids.append(None)
            continue
        slug = cell.get("data-append-csv")
        if slug:
            ids.append(slug)
            continue
        anchor = cell.find("a", href=True)
        if anchor is None:
            ids.append(None)
            continue
        match = re.search(r"/players/[a-z]/([a-z0-9.\-]+)\.html", anchor["href"])
        ids.append(match.group(1) if match else None)
    return pd.Series(ids, dtype="object")


# ----------------------------------------------------------------------------
# Season-page URL builders
# ----------------------------------------------------------------------------
BAA_LAST_SEASON: int = 1949  # 1946-47 to 1948-49 were the Basketball Association of America.


def _league_code(season_end: int) -> str:
    return "BAA" if season_end <= BAA_LAST_SEASON else "NBA"


def totals_url(season_end: int) -> str:
    return f"{BBR_BASE_URL}/leagues/{_league_code(season_end)}_{season_end}_totals.html"


def per_game_url(season_end: int) -> str:
    return f"{BBR_BASE_URL}/leagues/{_league_code(season_end)}_{season_end}_per_game.html"


def advanced_url(season_end: int) -> str:
    return f"{BBR_BASE_URL}/leagues/{_league_code(season_end)}_{season_end}_advanced.html"


# ----------------------------------------------------------------------------
# Season-level scrape and parse
# ----------------------------------------------------------------------------
_NUMERIC_COLUMNS_TOTALS: tuple[str, ...] = (
    "G", "GS", "MP", "FG", "FGA", "3P", "3PA", "FT", "FTA",
    "ORB", "DRB", "TRB", "AST", "STL", "BLK", "TOV", "PF", "PTS",
)
_PCT_COLUMNS: tuple[str, ...] = ("FG%", "3P%", "2P%", "eFG%", "FT%")
_NUMERIC_COLUMNS_ADVANCED: tuple[str, ...] = (
    "PER", "TS%", "USG%", "OWS", "DWS", "WS", "WS/48",
    "OBPM", "DBPM", "BPM", "VORP",
)


def _coerce_numeric(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _fetch_table_with_player_id(
    scraper: Scraper, url: str, candidate_ids: tuple[str, ...]
) -> tuple[pd.DataFrame, str]:
    """Fetch ``url`` and return (parsed DataFrame, table_id_used).

    Tries each id in ``candidate_ids`` in order. Adds a ``player_id`` column
    extracted from BBR's ``data-append-csv`` attribute / anchor href.
    """
    html = scraper.get(url)
    for tid in candidate_ids:
        df = _extract_table_by_id(html, tid)
        if df is not None:
            ids = _extract_player_id(html, tid)
            df["player_id"] = ids.values[: len(df)]
            return df, tid
    raise RuntimeError(
        f"could not locate any of {candidate_ids} in {url}"
    )


def fetch_season_totals(scraper: Scraper, season_end: int) -> pd.DataFrame:
    """Fetch and parse season totals."""
    df, _ = _fetch_table_with_player_id(
        scraper, totals_url(season_end), ("totals_stats", "totals")
    )
    df["season"] = season_end
    df = _coerce_numeric(df, _NUMERIC_COLUMNS_TOTALS + _PCT_COLUMNS)
    if "Age" in df.columns:
        df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    return df


def fetch_season_advanced(scraper: Scraper, season_end: int) -> pd.DataFrame | None:
    """Fetch and parse advanced stats.

    Returns None if no advanced table exists for this season. Pre-1973-74
    seasons predate VORP/BPM/STL/BLK; BBR still serves a partial advanced page
    for those years.
    """
    try:
        df, _ = _fetch_table_with_player_id(
            scraper, advanced_url(season_end), ("advanced_stats", "advanced")
        )
    except RuntimeError:
        return None
    df["season"] = season_end
    df = _coerce_numeric(df, _NUMERIC_COLUMNS_ADVANCED)
    if "Age" in df.columns:
        df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    return df


def fetch_season(scraper: Scraper, season_end: int) -> pd.DataFrame:
    """Fetch totals + advanced for one season and merge on (player_id, season, Tm).

    Players who appear in totals but not advanced (e.g., very-low-minute players
    in pre-1973-74 seasons) get NaN advanced columns. Rows with no resolvable
    player_id are dropped before the merge to avoid Cartesian explosion.
    """
    totals = fetch_season_totals(scraper, season_end)
    advanced = fetch_season_advanced(scraper, season_end)
    keep_totals = [
        c for c in (
            "player_id", "season", "Player", "Pos", "Age", "Tm",
            "G", "GS", "MP", "FG", "FGA", "FG%", "3P", "3PA", "3P%",
            "FT", "FTA", "FT%", "ORB", "DRB", "TRB", "AST", "STL", "BLK",
            "TOV", "PF", "PTS",
        ) if c in totals.columns
    ]
    totals = totals[keep_totals].dropna(subset=["player_id"]).copy()
    if advanced is None:
        return totals
    keep_adv = [
        c for c in (
            "player_id", "season", "Tm",
            "PER", "TS%", "USG%", "OWS", "DWS", "WS", "WS/48",
            "OBPM", "DBPM", "BPM", "VORP",
        ) if c in advanced.columns
    ]
    advanced = advanced[keep_adv].dropna(subset=["player_id"]).copy()
    merged = totals.merge(advanced, on=["player_id", "season", "Tm"], how="left")
    return merged


# ----------------------------------------------------------------------------
# Top-level orchestration
# ----------------------------------------------------------------------------
def scrape_all_seasons(
    first: int = FIRST_SEASON_END,
    last: int = CURRENT_SEASON_END,
    *,
    scraper: Scraper | None = None,
) -> pd.DataFrame:
    """Scrape every season in ``[first, last]`` and concatenate the results.

    Parameters
    ----------
    first, last : int
        Inclusive range of season-end years.
    scraper : Scraper, optional
        Pre-constructed Scraper. If None, a fresh one with default settings.

    Returns
    -------
    pandas.DataFrame
        Long-format DataFrame of player-seasons.
    """
    scraper = scraper or Scraper()
    frames: list[pd.DataFrame] = []
    for season in range(first, last + 1):
        log.info("scraping season %d", season)
        frames.append(fetch_season(scraper, season))
    out = pd.concat(frames, ignore_index=True)
    return out


def main() -> None:  # pragma: no cover - thin CLI
    """CLI entry point: scrape full range and write parquet to PROCESSED_DIR."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = scrape_all_seasons()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "player_seasons.parquet"
    df.to_parquet(out_path, index=False)
    log.info("wrote %s (%d rows)", out_path, len(df))


if __name__ == "__main__":  # pragma: no cover
    main()
