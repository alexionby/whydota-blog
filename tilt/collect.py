"""Study: do players lose more after losses? The data: whole match histories of random public players from OpenDota.

    STRATZ_API_KEY=<token> uv run python tilt/collect.py accounts 150   # 150 public players per rank bracket
    uv run python tilt/collect.py histories                              # every match of each (one call a player)

Players come from OpenDota's latest public matches of each bracket of average rank (Herald .. Immortal): every
player of such a match OpenDota names, but one per party. Two in three of them hide their matches (2026-12-21:
2888 of 4320; four in five in Herald and Guardian, two in five in Immortal), and OpenDota gives an empty history for
them, so STRATZ is asked first, five players a request, whether a player is anonymous (it agreed with the empty
histories on all 100 tried); its answers are kept in tilt/data/public.json. A token of the STRATZ API is free at
stratz.com/api. A history is GET /players/<id>/matches with significant=0 (turbo and the other modes too: they are
games played between the ranked ones), kept gzipped in tilt/data/histories/<id>.json.gz. Both steps resume where
they stopped; both stop when OpenDota has fewer than RESERVE calls left today for this address. The data of the
study took about 2200 calls of OpenDota's 3000 a day without a key, and about 900 of STRATZ.

tilt/data/ is not in git: it holds the account ids of real players.
"""
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path

import httpx

API = "https://api.opendota.com/api"
STRATZ_URL = "https://api.stratz.com/graphql"
DATA = Path(__file__).resolve().parent / "data"  # not in git
ACCOUNTS = DATA / "accounts.jsonl"
PUBLIC = DATA / "public.json"
HISTORIES = DATA / "histories"
STRATZ_PAUSE = 3.6  # seconds between STRATZ requests: 1000 an hour, under its 1500
STRATZ_BATCH = 5  # players(steamAccountIds:) takes five at most
BRACKETS = {"herald": (10, 15), "guardian": (20, 25), "crusader": (30, 35), "archon": (40, 45),
            "legend": (50, 55), "ancient": (60, 65), "divine": (70, 75), "immortal": (80, 85)}
PAUSE = 1.25  # seconds between calls: 48 a minute, under OpenDota's 60 without a key
RESERVE = 300  # calls of today's 3000 left untouched
ANONYMOUS = {None, 0, 4294967295}


class OutOfCalls(RuntimeError):
    pass


def get(client: httpx.Client, path: str, **params) -> object:
    """One call to OpenDota, paced; retries a failure four times, waits a minute on 429."""
    for attempt in range(5):
        time.sleep(PAUSE)
        try:
            r = client.get(f"{API}{path}", params=params, timeout=90)
        except httpx.HTTPError as e:
            print(f"  {path}: {e!r}, attempt {attempt}", flush=True)
            time.sleep(10 * (attempt + 1))
            continue
        left = r.headers.get("x-rate-limit-remaining-day")
        if left is not None and int(left) < RESERVE:
            raise OutOfCalls(f"OpenDota has {left} calls left today")
        if r.status_code == 429:
            print(f"  {path}: 429, waiting a minute", flush=True)
            time.sleep(60)
            continue
        if r.status_code >= 500:
            print(f"  {path}: HTTP {r.status_code}, attempt {attempt}", flush=True)
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"{path} failed five times")


def stratz_post(client: httpx.Client, query: str) -> dict:
    """One GraphQL query to STRATZ; the `data` of its answer. STRATZ wants the User-Agent "STRATZ_API"."""
    headers = {"Authorization": f"Bearer {os.environ['STRATZ_API_KEY']}", "User-Agent": "STRATZ_API"}
    for attempt in range(5):
        r = client.post(STRATZ_URL, json={"query": query}, headers=headers)
        if r.status_code == 429:
            time.sleep(float(r.headers.get("Retry-After", 60)))
            continue
        r.raise_for_status()
        answer = r.json()
        if answer.get("errors"):
            raise RuntimeError(f"STRATZ: {answer['errors'][0].get('message')}")
        return answer["data"]
    raise RuntimeError("STRATZ answered 429 five times")


def check_public(client: httpx.Client, ids: list[int], public: dict[str, bool]) -> None:
    """Asks STRATZ which of `ids` show their matches; adds the answers to `public` and to PUBLIC."""
    todo = [i for i in ids if str(i) not in public]
    for k in range(0, len(todo), STRATZ_BATCH):
        batch = todo[k:k + STRATZ_BATCH]
        answer = stratz_post(client, "{ players(steamAccountIds: %s) { steamAccountId steamAccount { isAnonymous } } }"
                             % json.dumps(batch))
        for p in answer.get("players") or []:
            public[str(p["steamAccountId"])] = not (p.get("steamAccount") or {}).get("isAnonymous", True)
        for i in batch:
            public.setdefault(str(i), False)  # STRATZ does not know him: nothing to fetch either
        PUBLIC.write_text(json.dumps(public), encoding="utf-8")
        time.sleep(STRATZ_PAUSE)


def accounts(per_bracket: int) -> None:
    """Samples players until each bracket has `per_bracket` public ones."""
    os.environ["STRATZ_API_KEY"]  # fails at once without the token, not after the first match
    DATA.mkdir(parents=True, exist_ok=True)
    have = [json.loads(line) for line in ACCOUNTS.open(encoding="utf-8")] if ACCOUNTS.exists() else []
    public: dict[str, bool] = json.loads(PUBLIC.read_text(encoding="utf-8")) if PUBLIC.exists() else {}
    seen = {a["account_id"] for a in have}
    seen_matches = {a["match_id"] for a in have}
    with httpx.Client() as client, httpx.Client(timeout=90) as sc, ACCOUNTS.open("a", encoding="utf-8") as f:
        check_public(sc, [a["account_id"] for a in have], public)
        for bracket, (lo, hi) in BRACKETS.items():
            mine = [a["account_id"] for a in have if a["bracket"] == bracket]
            count = sum(public[str(i)] for i in mine)
            print(f"{bracket}: {count} public of {len(mine)} sampled", flush=True)
            before = None
            while count < per_bracket:
                page = get(client, "/publicMatches", min_rank=lo, max_rank=hi,
                           **({"less_than_match_id": before} if before else {}))
                if not page:
                    break
                before = min(m["match_id"] for m in page)
                for m in page:
                    if count >= per_bracket:
                        break
                    if m.get("lobby_type") != 7 or m["match_id"] in seen_matches:
                        continue
                    seen_matches.add(m["match_id"])
                    match = get(client, f"/matches/{m['match_id']}")
                    players = [p for p in match.get("players") or [] if p.get("account_id") not in ANONYMOUS
                               and p["account_id"] not in seen]
                    check_public(sc, [p["account_id"] for p in players], public)
                    parties: set[int] = set()
                    random.shuffle(players)
                    for p in players:
                        party = p.get("party_id")
                        if party is not None and party in parties:
                            continue
                        if party is not None:
                            parties.add(party)
                        seen.add(p["account_id"])
                        row = {"account_id": p["account_id"], "rank_tier": p.get("rank_tier"), "bracket": bracket,
                               "match_id": m["match_id"], "avg_rank_tier": m.get("avg_rank_tier"),
                               "start_time": m.get("start_time")}
                        f.write(json.dumps(row) + "\n")
                        count += public[str(p["account_id"])]
                    f.flush()
                    print(f"{bracket}: {count}/{per_bracket} public after match {m['match_id']}", flush=True)


def histories() -> None:
    HISTORIES.mkdir(parents=True, exist_ok=True)
    public = json.loads(PUBLIC.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in ACCOUNTS.open(encoding="utf-8")]
    rows = [a for a in rows if public.get(str(a["account_id"]))]
    todo = [a for a in rows if not (HISTORIES / f"{a['account_id']}.json.gz").exists()
            and not (HISTORIES / f"{a['account_id']}.failed").exists()]
    print(f"{len(rows) - len(todo)} histories there or failed, {len(todo)} to fetch", flush=True)
    with httpx.Client() as client:
        for i, a in enumerate(todo, 1):
            try:
                games = get(client, f"/players/{a['account_id']}/matches", significant=0)
            except RuntimeError as e:  # OpenDota answers 500 for some players every time (2026-12-21: one of 200)
                (HISTORIES / f"{a['account_id']}.failed").write_text(str(e))
                continue
            path = HISTORIES / f"{a['account_id']}.json.gz"
            path.write_bytes(gzip.compress(json.dumps(games).encode()))
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}: {a['account_id']} ({a['bracket']}) {len(games)} games", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        if sys.argv[1] == "accounts":
            accounts(int(sys.argv[2]))
        elif sys.argv[1] == "histories":
            histories()
        else:
            sys.exit(__doc__)
    except OutOfCalls as e:
        print(f"stopped: {e}", flush=True)
