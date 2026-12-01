"""
Regression tests for bugs found in the original football_stats_chrome project.
Run:  python tests/test_regressions.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import downloader, trainer  # noqa: E402
from src.utils import RAW_DIR, find_team_match, normalize_team_name  # noqa: E402

# 1. normalize_team_name used to crash (typo: `schanged = True`) which made EVERY
#    prediction fail and every league get skipped.
assert normalize_team_name("Arsenal FC") == "arsenal"
assert normalize_team_name("") == ""
print("ok 1: team-name normalisation no longer crashes")

# 2. downloader used to keep the OLDEST 800 matches. It must keep the NEWEST.
games = []
for k in range(1000):                       # API returns newest first
    d = pd.Timestamp("2026-11-01") - pd.Timedelta(days=k)
    games.append({"statusName": "Finished", "homeTeam": {"name": f"H{k%20}"},
                  "awayTeam": {"name": f"A{k%20}"}, "homeFTResult": 1, "awayFTResult": 0,
                  "date": f"{d.date()}T15:00:00"})
downloader._get = lambda *a, **k: games
got = downloader.download_finished_matches(1, max_matches=300)
dates = [m["Date"] for m in got]
assert len(got) == 300 and max(dates) == "2026-11-01", "must contain the newest match"
assert dates == sorted(dates), "must be chronological"
rev = list(reversed(games))                 # and if the API returned oldest first:
downloader._get = lambda *a, **k: rev
assert max(m["Date"] for m in downloader.download_finished_matches(1, 300)) == "2026-11-01"
print("ok 2: downloader keeps the newest matches whatever order the API uses")

# 3. stale data must be refused
slug = "zz_stale_test"
rows = [{"Date": f"2016-0{1 + k % 9}-{1 + k % 27:02d}", "HomeTeam": f"T{k%10}",
         "AwayTeam": f"T{(k+3)%10}", "FTHG": k % 3, "FTAG": (k * 7) % 3} for k in range(300)]
pd.DataFrame(rows).to_csv(RAW_DIR / f"{slug}.csv", index=False)
assert trainer.train_league_model("Stale", slug, min_matches=100, max_stale_days=150) is None
(RAW_DIR / f"{slug}.csv").unlink()
print("ok 3: stale history is refused")

# 4. ambiguous / unknown names are treated as unknown, not guessed
hist = {t: {} for t in ["Real Madrid", "Real Betis", "Vipers"]}
assert find_team_match("Real Sociedad", hist) is None
assert find_team_match("Vipers SC", hist) == "Vipers"
print("ok 4: ambiguous team names are not guessed")
print("\nALL REGRESSION TESTS PASSED")
