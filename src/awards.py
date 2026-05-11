"""Awards, All-NBA, and Hall of Fame scraping for the eligibility filter."""

from __future__ import annotations

import re

import pandas as pd
from bs4 import BeautifulSoup

from src.constants import BBR_BASE_URL
from src.scrape import (
    Scraper,
    _unwrap_html_comments,
    _extract_table_by_id,
    _extract_player_id,
)


# ----------------------------------------------------------------------------
# MVP voting and All-NBA First Team
# ----------------------------------------------------------------------------
def fetch_mvp_history(scraper: Scraper) -> pd.DataFrame:
    """Return a long-format frame of every MVP-vote receiver, all seasons.

    Columns: ``season, player_id, mvp_share``. The MVP share is the fraction
    of the maximum possible vote total received; we use any positive share
    as the eligibility criterion. BBR's awards page lists only the winner
    per year by default, so we walk the per-season MVP page for the full
    voting board.
    """
    rows: list[dict] = []
    # The summary page links to per-season voting pages.
    html = scraper.get(f"{BBR_BASE_URL}/awards/mvp.html")
    summary = _extract_table_by_id(html, "mvp_NBA")
    if summary is None:
        return pd.DataFrame(columns=["season", "player_id", "mvp_share"])
    # Each row has a Season link like /awards/awards_2024.html.
    soup = BeautifulSoup(_unwrap_html_comments(html), "lxml")
    season_table = soup.find("table", id="mvp_NBA")
    season_anchors: list[tuple[int, str]] = []
    if season_table is not None:
        for anchor in season_table.find_all("a", href=True):
            m = re.search(r"/awards/awards_(\d{4})\.html", anchor["href"])
            if m:
                season_anchors.append((int(m.group(1)), anchor["href"]))
    season_anchors = sorted(set(season_anchors))

    for season, href in season_anchors:
        page_url = f"{BBR_BASE_URL}{href}"
        page_html = scraper.get(page_url)
        df = _extract_table_by_id(page_html, "nba_mvp")
        if df is None:
            continue
        ids = _extract_player_id(page_html, "nba_mvp")
        if "Share" not in df.columns:
            continue
        share = pd.to_numeric(df["Share"], errors="coerce")
        for i, pid in enumerate(ids.values[: len(df)]):
            if pid is None or pd.isna(share.iloc[i]):
                continue
            if share.iloc[i] > 0:
                rows.append(
                    {"season": season, "player_id": pid,
                     "mvp_share": float(share.iloc[i])}
                )
    return pd.DataFrame(rows, columns=["season", "player_id", "mvp_share"])


def fetch_all_nba_first_team(scraper: Scraper) -> pd.DataFrame:
    """Return a long-format frame of All-NBA First Team selections.

    Columns: ``season, player_id``. Source: BBR All-NBA page.
    """
    html = scraper.get(f"{BBR_BASE_URL}/awards/all_league.html")
    # The page has one table per league and team; we want the NBA-1st rows.
    soup = BeautifulSoup(_unwrap_html_comments(html), "lxml")
    # The relevant table id is "awards_all_league".
    table = soup.find("table", id="awards_all_league")
    if table is None:
        return pd.DataFrame(columns=["season", "player_id"])
    df = _extract_table_by_id(html, "awards_all_league")
    if df is None or "Lg" not in df.columns or "Tm" not in df.columns:
        return pd.DataFrame(columns=["season", "player_id"])
    is_nba_1 = (df["Lg"].astype(str) == "NBA") & (df["Tm"].astype(str) == "1st")
    nba_1 = df[is_nba_1].copy()
    season_col = "Season"
    if season_col not in nba_1.columns:
        return pd.DataFrame(columns=["season", "player_id"])

    # Parse season like "2023-24" -> 2024.
    def parse_season(s: str) -> int | None:
        m = re.match(r"^(\d{4})-(\d{2})$", str(s))
        if not m:
            return None
        start = int(m.group(1))
        return start + 1

    nba_1["season_end"] = nba_1[season_col].apply(parse_season)
    # Player names appear in 5 columns: G1..G5 or Player columns. Pull
    # anchored player ids from those columns.
    soup = BeautifulSoup(_unwrap_html_comments(html), "lxml")
    body = table.find("tbody")
    out_rows: list[dict] = []
    if body is None:
        return pd.DataFrame(columns=["season", "player_id"])
    for row in body.find_all("tr"):
        if "thead" in row.get("class", []):
            continue
        season_cell = row.find("th", attrs={"data-stat": "season"}) or row.find(
            "th", attrs={"data-stat": "year_id"}
        )
        if season_cell is None:
            continue
        season_text = season_cell.get_text(strip=True)
        season_end = parse_season(season_text)
        if season_end is None:
            continue
        lg_cell = row.find("td", attrs={"data-stat": "lg_id"})
        tm_cell = row.find("td", attrs={"data-stat": "team"}) or row.find(
            "td", attrs={"data-stat": "all_team"}
        )
        if lg_cell is None or tm_cell is None:
            continue
        if lg_cell.get_text(strip=True) != "NBA":
            continue
        if tm_cell.get_text(strip=True) != "1st":
            continue
        for anchor in row.find_all("a", href=True):
            m = re.search(r"/players/[a-z]/([a-z0-9.\-]+)\.html", anchor["href"])
            if m:
                out_rows.append({"season": season_end, "player_id": m.group(1)})
    return pd.DataFrame(out_rows, columns=["season", "player_id"]).drop_duplicates()


# ----------------------------------------------------------------------------
# Hall of Fame
# ----------------------------------------------------------------------------
def fetch_hall_of_fame_players(scraper: Scraper) -> pd.DataFrame:
    """Return a frame of Hall of Fame player inductees.

    Columns: ``player_id``. Source: BBR HoF page. We include only the
    Player category; coaches, referees, and contributors are excluded.
    WNBA-only player slugs (suffix ``w``) are also excluded.
    """
    html = scraper.get(f"{BBR_BASE_URL}/awards/hof.html")
    unwrapped = _unwrap_html_comments(html)
    soup = BeautifulSoup(unwrapped, "lxml")
    table = soup.find("table", id="hof")
    if table is None:
        return pd.DataFrame(columns=["player_id"])
    body = table.find("tbody")
    if body is None:
        return pd.DataFrame(columns=["player_id"])
    out_ids: list[str] = []
    for row in body.find_all("tr"):
        if "thead" in row.get("class", []):
            continue
        cat_cell = row.find("td", attrs={"data-stat": "category"})
        if cat_cell is None:
            continue
        if cat_cell.get_text(strip=True).lower() != "player":
            continue
        for anchor in row.find_all("a", href=True):
            m = re.search(r"/players/[a-z]/([a-z0-9.\-]+)\.html", anchor["href"])
            if m:
                slug = m.group(1)
                if slug.endswith("w"):
                    continue
                out_ids.append(slug)
                break
    return pd.DataFrame({"player_id": out_ids}).drop_duplicates()


__all__ = [
    "fetch_mvp_history",
    "fetch_all_nba_first_team",
    "fetch_hall_of_fame_players",
]
