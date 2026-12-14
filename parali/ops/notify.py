"""Push the daily district bulletin to the people who need it: Telegram and email.

Officers read a message at 8 am far more often than they open a dashboard. Each subscriber gets
their district's bulletin in their language, the riskiest areas with map links, and a link back to
the dashboard.

Setup (all in .env):

    PARALI_TELEGRAM_BOT_TOKEN=123:abc        # from @BotFather; each officer sends the bot /start once
    PARALI_SMTP_HOST=smtp.gmail.com          # email: host, port, login, sender
    PARALI_SMTP_PORT=587
    PARALI_SMTP_USER=you@gmail.com
    PARALI_SMTP_PASSWORD=app-password
    PARALI_SMTP_FROM=Parali Watch <you@gmail.com>
    PARALI_PUBLIC_URL=https://your-dashboard.example     # for the "open the dashboard" link
    PARALI_NOTIFY_DRAFTS=0                   # 1 = send drafts too; default sends approved bulletins only
    PARALI_NOTIFY_AT=08:00                   # optional: the dashboard sends every day at this IST time

Subscribers live in data/ops/subscribers.json (see deploy/subscribers.example.json):

    [{"name": "ADO Patti", "district": "Tarn Taran", "lang": "pa", "telegram_chat_id": "12345"},
     {"name": "DC office", "district": "Sangrur", "lang": "en", "email": "dc@example.gov.in"}]

    python -m parali notify --dry-run        # print what would be sent
    python -m parali notify                  # send today's (latest day's) bulletins
"""

from __future__ import annotations

import json
import logging
import os
import smtplib
import threading
import time
from datetime import date, datetime, timedelta, timezone
from email.message import EmailMessage
from urllib.parse import quote

import requests

from parali import config

log = logging.getLogger(__name__)
SUBSCRIBERS = config.OPS_DIR / "subscribers.json"
IST = timezone(timedelta(hours=5, minutes=30))
HEAD = {
    "en": ("Where to act first", "Open the dashboard", "Draft, not yet approved"),
    "hi": ("पहले यहाँ कार्रवाई करें", "डैशबोर्ड खोलें", "मसौदा, अभी मंज़ूर नहीं"),
    "pa": ("ਪਹਿਲਾਂ ਇੱਥੇ ਕਾਰਵਾਈ ਕਰੋ", "ਡੈਸ਼ਬੋਰਡ ਖੋਲ੍ਹੋ", "ਖਰੜਾ, ਅਜੇ ਮਨਜ਼ੂਰ ਨਹੀਂ"),
}


def subscribers() -> list[dict]:
    if not SUBSCRIBERS.exists():
        return []
    return json.loads(SUBSCRIBERS.read_text(encoding="utf-8"))


def compose(district: str, lang: str, d: date | None = None, n_areas: int = 5) -> dict:
    """Subject and plain text for one district: the bulletin plus the riskiest named areas."""
    from parali.agents import bulletin
    from parali.app import seasons

    st = seasons.get()
    d = d or st.default_date()
    b = bulletin.load(d, district) or bulletin.generate(d, district=district)
    text = getattr(b, lang, None) or b.en
    act, open_label, draft_label = HEAD.get(lang, HEAD["en"])
    lines = [text.headline, "", text.summary, ""]
    lines += [f"• {a}" for a in text.actions]
    lines += ["", f"{act}:"]
    for i, r in enumerate(st.top(d, n_areas, district), start=1):
        villages = ", ".join(r["villages"][:3])
        link = f"https://www.google.com/maps/dir/?api=1&destination={r['lat']},{r['lon']}"
        lines.append(f"{i}. {r['block'] or r['district']}: {villages} ({round(100 * r['prob'])}%)\n   {link}")
    base = os.environ.get("PARALI_PUBLIC_URL", "").rstrip("/")
    if base:
        lines += ["", f"{open_label}: {base}/?district={quote(district)}&date={d.isoformat()}&lang={lang}"]
    if b.status != "approved":
        lines.insert(0, f"[{draft_label}]")
    return {
        "subject": f"Parali Watch · {district} · {d.isoformat()}: {text.headline}",
        "text": "\n".join(lines),
        "approved": b.status == "approved",
        "date": d.isoformat(),
    }


def send_telegram(chat_id: str, text: str) -> None:
    token = os.environ["PARALI_TELEGRAM_BOT_TOKEN"]
    for i in range(0, len(text), 4000):  # Telegram's limit is 4096 characters per message
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text[i : i + 4000], "disable_web_page_preview": True},
            timeout=30,
        )
        r.raise_for_status()


def send_email(to: str, subject: str, text: str) -> None:
    msg = EmailMessage()
    msg["From"] = os.environ.get("PARALI_SMTP_FROM") or os.environ["PARALI_SMTP_USER"]
    msg["To"], msg["Subject"] = to, subject
    msg.set_content(text)
    host, port = os.environ["PARALI_SMTP_HOST"], int(os.environ.get("PARALI_SMTP_PORT", "587"))
    with smtplib.SMTP(host, port, timeout=30) as s:
        s.starttls()
        s.login(os.environ["PARALI_SMTP_USER"], os.environ["PARALI_SMTP_PASSWORD"])
        s.send_message(msg)


def send_daily(d: date | None = None, dry_run: bool = False) -> list[dict]:
    """Send every subscriber their district's bulletin. Drafts are skipped unless
    PARALI_NOTIFY_DRAFTS=1: an official approves before anything leaves the system."""
    drafts_ok = os.environ.get("PARALI_NOTIFY_DRAFTS", "0") == "1"
    report = []
    for sub in subscribers():
        district, lang = sub["district"], sub.get("lang", "en")
        msg = compose(district, lang, d)
        status = {"name": sub.get("name"), "district": district, "date": msg["date"], "sent": []}
        if not msg["approved"] and not drafts_ok:
            status["skipped"] = "bulletin not approved"
        elif dry_run:
            status["preview"] = msg["text"]
        else:
            try:
                if sub.get("telegram_chat_id"):
                    send_telegram(str(sub["telegram_chat_id"]), msg["text"])
                    status["sent"].append("telegram")
                if sub.get("email"):
                    send_email(sub["email"], msg["subject"], msg["text"])
                    status["sent"].append("email")
            except Exception as exc:  # one failing channel must not stop the others
                log.warning("notify %s failed: %s", sub.get("name") or district, exc)
                status["error"] = str(exc)[:200]
        report.append(status)
    return report


def start_scheduler() -> None:
    """With PARALI_NOTIFY_AT=HH:MM (IST), send once a day from inside the running dashboard."""
    at = os.environ.get("PARALI_NOTIFY_AT")
    if not at:
        return
    hh, mm = (int(x) for x in at.split(":"))

    def loop() -> None:
        last = None
        while True:
            now = datetime.now(IST)
            if (now.hour, now.minute) >= (hh, mm) and last != now.date():
                last = now.date()
                try:
                    log.info("daily notifications: %s", send_daily())
                except Exception as exc:
                    log.warning("daily notifications failed: %s", exc)
            time.sleep(60)

    threading.Thread(target=loop, daemon=True).start()
