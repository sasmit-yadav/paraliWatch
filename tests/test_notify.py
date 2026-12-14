"""Daily push: messages are composed per district and language, drafts are held back unless
allowed, and each channel is called with the right payload (network calls are faked)."""

import json

from parali.app import seasons
from parali.ops import notify

ST = seasons.REPLAY
DAY = ST.default_date()
DISTRICT = ST.district_summary(DAY)[0]["district"]


def test_compose_names_areas_and_links(monkeypatch):
    monkeypatch.setenv("PARALI_PUBLIC_URL", "https://pw.example")
    m = notify.compose(DISTRICT, "pa", DAY)
    assert m["text"].count("google.com/maps") == 5
    assert "https://pw.example/?district=" in m["text"] and "lang=pa" in m["text"]
    assert any("਀" <= c <= "੿" for c in m["text"])


def test_drafts_are_held_back_and_channels_called(tmp_path, monkeypatch):
    subs = [{"name": "t", "district": DISTRICT, "lang": "en", "telegram_chat_id": "42", "email": "a@b.c"}]
    monkeypatch.setattr(notify, "SUBSCRIBERS", tmp_path / "subs.json")
    (tmp_path / "subs.json").write_text(json.dumps(subs))
    from parali import config

    monkeypatch.setattr(config, "BULLETIN_DIR", tmp_path / "b")
    monkeypatch.delenv("PARALI_NOTIFY_DRAFTS", raising=False)
    assert notify.send_daily(DAY)[0]["skipped"] == "bulletin not approved"

    calls = []
    monkeypatch.setenv("PARALI_NOTIFY_DRAFTS", "1")
    monkeypatch.setattr(notify, "send_telegram", lambda chat, text: calls.append(("tg", chat, text)))
    monkeypatch.setattr(notify, "send_email", lambda to, subj, text: calls.append(("mail", to, subj)))
    out = notify.send_daily(DAY)[0]
    assert out["sent"] == ["telegram", "email"]
    assert calls[0][1] == "42" and calls[1][1] == "a@b.c" and DISTRICT in calls[1][2]


def test_telegram_payload_is_split_under_the_limit(monkeypatch):
    sent = []

    class R:
        def raise_for_status(self):
            pass

    monkeypatch.setenv("PARALI_TELEGRAM_BOT_TOKEN", "T")
    monkeypatch.setattr(notify.requests, "post", lambda url, json, timeout: sent.append((url, json)) or R())
    notify.send_telegram("7", "x" * 9000)
    assert len(sent) == 3 and all(len(j["text"]) <= 4000 for _, j in sent)
    assert sent[0][0].endswith("/botT/sendMessage") and sent[0][1]["chat_id"] == "7"
