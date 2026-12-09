"""Forex alert bot: watches news feeds + economic calendar 24/7,
asks Claude to assess impact on gold/oil/FX/BTC, sends Telegram alerts."""
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from hashlib import sha1
from pathlib import Path
from zoneinfo import ZoneInfo

import feedparser
import requests
from anthropic import Anthropic
from dotenv import load_dotenv

import vol

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("alertbot")

TG_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TG_CHAT = os.environ["TELEGRAM_CHAT_ID"]
ANALYZER = os.getenv("ANALYZER", "claude")  # claude | gemini (gemini has a free tier)
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
RUN_ONCE = os.getenv("RUN_ONCE") == "1"  # one cycle then exit (for GitHub Actions)
TEST_MODE = os.getenv("TEST_MODE") == "1"  # manual run: ignore filters, send diagnostic
STATS = {"feeds_ok": 0, "feeds_failed": [], "items": 0, "new": 0, "keyword": 0, "analyzed": 0,
         "irrelevant": 0, "low_urgency": 0, "alerts": 0, "errors": []}
TZ = ZoneInfo(os.getenv("DISPLAY_TZ", "Asia/Dubai"))
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "300"))
MIN_URGENCY = int(os.getenv("MIN_URGENCY", "3"))  # 1-5, alert if >= this
CAL_CURRENCIES = set(os.getenv("CAL_CURRENCIES", "USD,EUR,GBP,JPY").split(","))
CAL_LEAD_MIN = int(os.getenv("CAL_LEAD_MIN", "15"))
STATE_FILE = Path(os.getenv("STATE_FILE", "state.json"))

FEEDS = [f.strip() for f in os.getenv("FEEDS", ",".join([
    # Forex / markets
    "https://www.fxstreet.com/rss/news",
    "https://www.fxstreet.com/rss/analysis",
    "https://www.forexlive.com/feed/news",
    "https://www.dailyfx.com/feeds/market-news",
    "https://www.investing.com/rss/news_1.rss",
    "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258",
    # Central banks
    "https://www.federalreserve.gov/feeds/press_all.xml",
    "https://www.ecb.europa.eu/rss/press.html",
    # Oil / energy
    "https://oilprice.com/rss/main",
    # Crypto
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    # Geopolitics / world
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://www.aljazeera.com/xml/rss/all.xml",
    "https://feeds.bbci.co.uk/news/business/rss.xml",
])).split(",") if f.strip()]

MAX_PER_CYCLE = int(os.getenv("MAX_ANALYSES_PER_CYCLE", "15"))  # cost cap

CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

KEYWORDS = re.compile(
    r"gold|bullion|safe.haven|oil|crude|opec|brent|wti|refiner|inventor|eia\b|"
    r"fed\b|federal reserve|fomc|powell|inflation|cpi|ppi|pce|nfp|payroll|jobless|unemployment|"
    r"gdp|pmi|retail sales|rate (cut|hike|decision)|ecb|lagarde|boj|ueda|boe|bank of england|"
    r"rba|snb|boc|dollar|dxy|euro|yen|sterling|pound|franc|aussie|loonie|yuan|forex|currency|"
    r"treasury|treasuries|yield|bitcoin|btc|crypto|etf|halving|sec\b|stablecoin|"
    r"war|missile|strike|attack|sanction|ceasefire|iran|israel|gaza|russia|ukraine|china|"
    r"taiwan|houthi|red sea|hormuz|tariff|trump|recession|default|shutdown|tension|military|"
    r"election|coup|embargo|nuclear|opec\+",
    re.I,
)

SYSTEM = """You are a markets analyst assistant for a forex day trader who trades \
gold, crude oil, Bitcoin, Ethereum and major currencies.
Given a news item or upcoming economic event, judge whether it is likely to move these \
markets in the next few hours. Be conservative: most news is NOT market-moving.
Respond with ONLY a JSON object, no other text:
{"relevant": bool, "urgency": 1-5, "summary": "1-2 sentences",
 "assets": [{"symbol": "<one of XAUUSD, USOIL, BTCUSD, ETHUSD, EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, DXY>",
 "bias": "bullish|bearish|neutral", "reason": "short"}]}
List only assets the news plausibly affects. Do NOT give probabilities. \
Only use facts in the provided text; do not invent data. For upcoming data releases, \
describe the likely reaction if the number beats vs. misses the forecast."""

claude = Anthropic() if ANALYZER == "claude" else None  # reads ANTHROPIC_API_KEY


def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text()), False
    return {"seen": []}, True


def save_state(state):
    state["seen"] = state["seen"][-5000:]
    STATE_FILE.write_text(json.dumps(state))


def send(text):
    r = requests.post(
        f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
        json={"chat_id": TG_CHAT, "text": text[:4000], "disable_web_page_preview": True},
        timeout=20,
    )
    r.raise_for_status()


def analyze(text):
    if ANALYZER == "gemini":
        raw = None
        for model in dict.fromkeys([GEMINI_MODEL, "gemini-flash-latest", "gemini-2.0-flash"]):
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                json={
                    "systemInstruction": {"parts": [{"text": SYSTEM}]},
                    "contents": [{"parts": [{"text": text}]}],
                    "generationConfig": {"responseMimeType": "application/json"},
                },
                timeout=60,
            )
            if r.status_code == 404:  # model name retired/unknown: try the next one
                continue
            r.raise_for_status()
            raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            break
        if raw is None:
            raise RuntimeError("no Gemini model name worked (all returned 404)")
    else:
        msg = claude.messages.create(
            model=MODEL,
            max_tokens=600,
            system=SYSTEM,
            messages=[{"role": "user", "content": text}],
        )
        raw = "".join(b.text for b in msg.content if b.type == "text")
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    return json.loads(raw)


def event_kind(text):
    t = text.lower()
    if re.search(r"fomc|federal funds rate|fed (rate )?decision|fed (holds|cuts|hikes)", t):
        return "FOMC"
    if re.search(r"non-?farm|nfp|payrolls?", t):
        return "NFP"
    return None


def vol_block(kind):
    try:
        return vol.describe(kind)
    except Exception as e:
        log.warning("volatility stats failed: %s", e)
        return ""


def format_alert(head, source, when, result, link="", kind=None):
    lines = [f"🚨 {head}", f"{source} · {when:%a %H:%M} ({TZ.key})", "", result.get("summary", ""), ""]
    assets = result.get("assets", [])
    for a in assets:
        lines.append(f"AI news view — {a.get('symbol')}: {a.get('bias')} — {a.get('reason')}")
    try:
        vl = vol.verdict_lines(assets)
    except Exception as e:
        log.warning("verdict failed: %s", e)
        vl = []
    if vl:
        lines += ["", "🔎 Chart + history check:"] + vl
    vb = vol_block(kind)
    if vb:
        lines += ["", vb]
    lines += ["", "⚠️ Not financial advice. Past setups do not guarantee future moves."]
    if link:
        lines.append(link)
    return "\n".join(lines)


def check_news(state, bootstrap):
    budget = 4 if TEST_MODE else MAX_PER_CYCLE
    for url in FEEDS:
        try:
            feed = feedparser.parse(url)
        except Exception as e:
            log.warning("feed failed %s: %s", url, e)
            STATS["feeds_failed"].append(url.split("/")[2])
            continue
        if feed.entries:
            STATS["feeds_ok"] += 1
        else:
            STATS["feeds_failed"].append(url.split("/")[2])
        for e in feed.entries[:30]:
            key = sha1((e.get("link") or e.get("title", "")).encode()).hexdigest()
            STATS["items"] += 1
            if key in state["seen"] and not TEST_MODE:
                continue
            STATS["new"] += 1
            if key not in state["seen"]:
                state["seen"].append(key)
            if bootstrap:
                continue  # first run: just record, don't flood
            title, summ = e.get("title", ""), re.sub("<[^>]+>", "", e.get("summary", ""))
            if not KEYWORDS.search(f"{title} {summ}"):
                continue
            STATS["keyword"] += 1
            if budget <= 0:
                if not TEST_MODE:
                    state["seen"].remove(key)  # retry next cycle
                continue
            budget -= 1
            STATS["analyzed"] += 1
            try:
                res = analyze(f"NEWS HEADLINE: {title}\nDETAILS: {summ[:800]}")
            except Exception as ex:
                log.warning("analysis failed: %s", ex)
                STATS["errors"].append(str(ex)[:200])
                continue
            if not res.get("relevant"):
                STATS["irrelevant"] += 1
            elif res.get("urgency", 0) < MIN_URGENCY:
                STATS["low_urgency"] += 1
            if TEST_MODE or (res.get("relevant") and res.get("urgency", 0) >= MIN_URGENCY):
                src = feed.feed.get("title", url)
                head = f"🧪 TEST — {title}" if TEST_MODE else title
                send(format_alert(head, src, datetime.now(TZ), res, e.get("link", ""),
                                  kind=event_kind(f"{title} {summ}")))
                STATS["alerts"] += 1


def check_calendar(state):
    try:
        events = requests.get(CALENDAR_URL, timeout=20).json()
    except Exception as e:
        log.warning("calendar failed: %s", e)
        return
    now = datetime.now(timezone.utc)
    for ev in events:
        if ev.get("impact") != "High" or ev.get("country") not in CAL_CURRENCIES:
            continue
        when = datetime.fromisoformat(ev["date"]).astimezone(timezone.utc)
        if not (now < when <= now + timedelta(minutes=CAL_LEAD_MIN)):
            continue
        key = sha1(f"cal|{ev['title']}|{ev['date']}".encode()).hexdigest()
        if key in state["seen"]:
            continue
        state["seen"].append(key)
        prompt = (
            f"UPCOMING HIGH-IMPACT RELEASE in {CAL_LEAD_MIN} min: {ev['country']} {ev['title']}\n"
            f"Forecast: {ev.get('forecast') or 'n/a'} | Previous: {ev.get('previous') or 'n/a'}"
        )
        try:
            res = analyze(prompt)
        except Exception as ex:
            log.warning("analysis failed: %s", ex)
            res = {"summary": "High-impact release imminent.", "assets": []}
        head = f"{ev['country']} {ev['title']} in {CAL_LEAD_MIN} min"
        send(format_alert(head, "Economic calendar", when.astimezone(TZ), res,
                          kind=event_kind(ev["title"]))
             + f"\nForecast: {ev.get('forecast') or 'n/a'} | Previous: {ev.get('previous') or 'n/a'}")
        STATS["alerts"] += 1


def report():
    log.info("SUMMARY %s", STATS)
    if not TEST_MODE:
        return
    s = STATS
    failed = f" (no data: {', '.join(s['feeds_failed'])})" if s["feeds_failed"] else ""
    err = (f"❌ Analysis errors ({len(s['errors'])}): {s['errors'][0]}" if s["errors"]
           else "✅ No analysis errors")
    send(f"🧪 Diagnostic\nFeeds with data: {s['feeds_ok']}/{len(FEEDS)}{failed}\n"
         f"Items seen: {s['items']} · keyword matches: {s['keyword']} · analyzed: {s['analyzed']}\n"
         f"Irrelevant: {s['irrelevant']} · low urgency: {s['low_urgency']} · alerts sent: {s['alerts']}\n"
         f"Analyzer: {ANALYZER}\n{err}")


def main():
    state, bootstrap = load_state()
    if RUN_ONCE:
        if TEST_MODE:
            bootstrap = False
        check_news(state, bootstrap)
        check_calendar(state)
        save_state(state)
        report()
        return
    send("✅ Forex alert bot started.")
    while True:
        try:
            check_news(state, bootstrap)
            check_calendar(state)
            save_state(state)
            bootstrap = False
        except Exception as e:
            log.exception("cycle error: %s", e)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
