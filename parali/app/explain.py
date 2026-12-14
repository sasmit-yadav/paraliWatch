"""Plain-language text for SHAP reasons, so officials don't have to read feature names.

English, Hindi and Punjabi. Officials think in areas, not hexagons, so the text says "area"
(one ~36 km2 forecast cell) and "neighbouring areas".
"""

from __future__ import annotations

LANGS = ("en", "hi", "pa")

TEMPLATES = {
    "en": {
        "fires_1d": "{v:.0f} fire(s) detected in this area today",
        "fires_3d": "{v:.0f} fire(s) in this area over the last 3 days",
        "fires_7d": "{v:.0f} fire(s) in this area over the last 7 days",
        "fires_14d": "{v:.0f} fire(s) in this area over the last 14 days",
        "fires_season": "{v:.0f} fire(s) in this area so far this season",
        "frp_3d": "Fire intensity in this area over 3 days: {v:.0f} MW",
        "days_since_fire": "Days since the last fire here: {v:.0f}",
        "ring1_1d": "{v:.0f} fire(s) in the 6 neighbouring areas today",
        "ring1_3d": "{v:.0f} fire(s) in the 6 neighbouring areas over 3 days",
        "ring1_7d": "{v:.0f} fire(s) in the 6 neighbouring areas over 7 days",
        "ring2_3d": "{v:.0f} fire(s) in the areas beyond those (~10 km) over 3 days",
        "district_3d": "{v:.0f} fire(s) in this district over 3 days",
        "state_3d": "{v:.0f} fire(s) across the state over 3 days",
        "state_season_vs_last_year": "State's fires so far vs last year at this date: {v:.2f}x",
        "last_year_next3": "{v:.0f} fire(s) here on the same days last year",
        "last_year_week": "{v:.0f} fire(s) here in the same week last year",
        "last_year_season": "{v:.0f} fire(s) here during all of last season",
        "history_rate": "This area averages {v:.0f} fire(s) per season in past years",
        "season_day": "Timing in the season (day {v:.0f} after 15 Sep)",
        "tmax": "Max temperature {v:.0f} °C",
        "rh": "Humidity {v:.0f}%",
        "rain": "Rain today {v:.1f} mm",
        "rain_3d": "Rain over 3 days {v:.1f} mm",
        "wind": "Max wind {v:.0f} km/h",
        "wind_dir_sin": "Wind direction",
        "wind_dir_cos": "Wind direction",
        "_today": "A fire was detected in this area today",
    },
    "hi": {
        "fires_1d": "आज इस क्षेत्र में {v:.0f} आग दर्ज",
        "fires_3d": "पिछले 3 दिनों में इस क्षेत्र में {v:.0f} आग",
        "fires_7d": "पिछले 7 दिनों में इस क्षेत्र में {v:.0f} आग",
        "fires_14d": "पिछले 14 दिनों में इस क्षेत्र में {v:.0f} आग",
        "fires_season": "इस सीज़न अब तक इस क्षेत्र में {v:.0f} आग",
        "frp_3d": "3 दिनों में इस क्षेत्र में आग की तीव्रता: {v:.0f} MW",
        "days_since_fire": "पिछली आग के बाद से दिन: {v:.0f}",
        "ring1_1d": "आज आसपास के 6 क्षेत्रों में {v:.0f} आग",
        "ring1_3d": "3 दिनों में आसपास के 6 क्षेत्रों में {v:.0f} आग",
        "ring1_7d": "7 दिनों में आसपास के 6 क्षेत्रों में {v:.0f} आग",
        "ring2_3d": "3 दिनों में उनसे आगे के क्षेत्रों (~10 किमी) में {v:.0f} आग",
        "district_3d": "3 दिनों में इस ज़िले में {v:.0f} आग",
        "state_3d": "3 दिनों में पूरे राज्य में {v:.0f} आग",
        "state_season_vs_last_year": "राज्य में अब तक की आग, पिछले साल इसी तारीख की तुलना में: {v:.2f}x",
        "last_year_next3": "पिछले साल इन्हीं दिनों यहाँ {v:.0f} आग",
        "last_year_week": "पिछले साल इसी सप्ताह यहाँ {v:.0f} आग",
        "last_year_season": "पिछले पूरे सीज़न में यहाँ {v:.0f} आग",
        "history_rate": "पिछले वर्षों में यहाँ औसतन {v:.0f} आग प्रति सीज़न",
        "season_day": "सीज़न का समय (15 सितंबर के बाद दिन {v:.0f})",
        "tmax": "अधिकतम तापमान {v:.0f} °C",
        "rh": "आर्द्रता {v:.0f}%",
        "rain": "आज वर्षा {v:.1f} मिमी",
        "rain_3d": "3 दिनों में वर्षा {v:.1f} मिमी",
        "wind": "अधिकतम हवा {v:.0f} किमी/घंटा",
        "wind_dir_sin": "हवा की दिशा",
        "wind_dir_cos": "हवा की दिशा",
        "_today": "आज इस क्षेत्र में आग दर्ज हुई",
    },
    "pa": {
        "fires_1d": "ਅੱਜ ਇਸ ਖੇਤਰ ਵਿੱਚ {v:.0f} ਅੱਗਾਂ ਦਰਜ",
        "fires_3d": "ਪਿਛਲੇ 3 ਦਿਨਾਂ ਵਿੱਚ ਇਸ ਖੇਤਰ ਵਿੱਚ {v:.0f} ਅੱਗਾਂ",
        "fires_7d": "ਪਿਛਲੇ 7 ਦਿਨਾਂ ਵਿੱਚ ਇਸ ਖੇਤਰ ਵਿੱਚ {v:.0f} ਅੱਗਾਂ",
        "fires_14d": "ਪਿਛਲੇ 14 ਦਿਨਾਂ ਵਿੱਚ ਇਸ ਖੇਤਰ ਵਿੱਚ {v:.0f} ਅੱਗਾਂ",
        "fires_season": "ਇਸ ਸੀਜ਼ਨ ਹੁਣ ਤੱਕ ਇਸ ਖੇਤਰ ਵਿੱਚ {v:.0f} ਅੱਗਾਂ",
        "frp_3d": "3 ਦਿਨਾਂ ਵਿੱਚ ਇਸ ਖੇਤਰ ਵਿੱਚ ਅੱਗ ਦੀ ਤੀਬਰਤਾ: {v:.0f} MW",
        "days_since_fire": "ਪਿਛਲੀ ਅੱਗ ਤੋਂ ਬਾਅਦ ਦਿਨ: {v:.0f}",
        "ring1_1d": "ਅੱਜ ਆਲੇ-ਦੁਆਲੇ ਦੇ 6 ਖੇਤਰਾਂ ਵਿੱਚ {v:.0f} ਅੱਗਾਂ",
        "ring1_3d": "3 ਦਿਨਾਂ ਵਿੱਚ ਆਲੇ-ਦੁਆਲੇ ਦੇ 6 ਖੇਤਰਾਂ ਵਿੱਚ {v:.0f} ਅੱਗਾਂ",
        "ring1_7d": "7 ਦਿਨਾਂ ਵਿੱਚ ਆਲੇ-ਦੁਆਲੇ ਦੇ 6 ਖੇਤਰਾਂ ਵਿੱਚ {v:.0f} ਅੱਗਾਂ",
        "ring2_3d": "3 ਦਿਨਾਂ ਵਿੱਚ ਉਨ੍ਹਾਂ ਤੋਂ ਅਗਲੇ ਖੇਤਰਾਂ (~10 ਕਿਮੀ) ਵਿੱਚ {v:.0f} ਅੱਗਾਂ",
        "district_3d": "3 ਦਿਨਾਂ ਵਿੱਚ ਇਸ ਜ਼ਿਲ੍ਹੇ ਵਿੱਚ {v:.0f} ਅੱਗਾਂ",
        "state_3d": "3 ਦਿਨਾਂ ਵਿੱਚ ਪੂਰੇ ਸੂਬੇ ਵਿੱਚ {v:.0f} ਅੱਗਾਂ",
        "state_season_vs_last_year": "ਸੂਬੇ ਵਿੱਚ ਹੁਣ ਤੱਕ ਦੀਆਂ ਅੱਗਾਂ, ਪਿਛਲੇ ਸਾਲ ਇਸੇ ਤਾਰੀਖ਼ ਦੇ ਮੁਕਾਬਲੇ: {v:.2f}x",
        "last_year_next3": "ਪਿਛਲੇ ਸਾਲ ਇਨ੍ਹਾਂ ਹੀ ਦਿਨਾਂ ਵਿੱਚ ਇੱਥੇ {v:.0f} ਅੱਗਾਂ",
        "last_year_week": "ਪਿਛਲੇ ਸਾਲ ਇਸੇ ਹਫ਼ਤੇ ਇੱਥੇ {v:.0f} ਅੱਗਾਂ",
        "last_year_season": "ਪਿਛਲੇ ਪੂਰੇ ਸੀਜ਼ਨ ਵਿੱਚ ਇੱਥੇ {v:.0f} ਅੱਗਾਂ",
        "history_rate": "ਪਿਛਲੇ ਸਾਲਾਂ ਵਿੱਚ ਇੱਥੇ ਔਸਤਨ {v:.0f} ਅੱਗਾਂ ਪ੍ਰਤੀ ਸੀਜ਼ਨ",
        "season_day": "ਸੀਜ਼ਨ ਦਾ ਸਮਾਂ (15 ਸਤੰਬਰ ਤੋਂ ਬਾਅਦ ਦਿਨ {v:.0f})",
        "tmax": "ਵੱਧ ਤੋਂ ਵੱਧ ਤਾਪਮਾਨ {v:.0f} °C",
        "rh": "ਨਮੀ {v:.0f}%",
        "rain": "ਅੱਜ ਮੀਂਹ {v:.1f} ਮਿਮੀ",
        "rain_3d": "3 ਦਿਨਾਂ ਵਿੱਚ ਮੀਂਹ {v:.1f} ਮਿਮੀ",
        "wind": "ਵੱਧ ਤੋਂ ਵੱਧ ਹਵਾ {v:.0f} ਕਿਮੀ/ਘੰਟਾ",
        "wind_dir_sin": "ਹਵਾ ਦੀ ਦਿਸ਼ਾ",
        "wind_dir_cos": "ਹਵਾ ਦੀ ਦਿਸ਼ਾ",
        "_today": "ਅੱਜ ਇਸ ਖੇਤਰ ਵਿੱਚ ਅੱਗ ਦਰਜ ਹੋਈ",
    },
}


def describe(feature: str, value: float | None, lang: str = "en") -> str:
    """Sentence for one reason. Without a value, fall back to the feature's plain name."""
    templates = TEMPLATES.get(lang, TEMPLATES["en"])
    template = templates.get(feature)
    if template is None:
        return feature.replace("_", " ")
    if "{v" not in template:
        return template
    if value is None:
        return feature.replace("_", " ")
    if feature == "days_since_fire" and value == 0:
        return templates["_today"]
    return template.format(v=float(value))


def describe_all(feature: str, value: float | None) -> dict[str, str]:
    return {lang: describe(feature, value, lang) for lang in LANGS}
