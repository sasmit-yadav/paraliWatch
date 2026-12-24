<p align="center"><img src="../parali/app/static/brand/logo.svg" alt="Parali Watch: crop-residue fire risk, Punjab and Haryana" width="560"></p>

# Parali Watch user guide

Parali Watch tells district teams in Punjab and Haryana **where crop-residue fires are likely in
the next 3 days**, named by block and village, so they can send teams and machines *before* the
burning. It also writes a daily district bulletin, shows how much of Delhi's air the fires add, and
keeps a record of how often its warnings were right.

It forecasts likely places. It is **not evidence that any farmer burned anything**, and it does not
replace the fire-point alerts state remote-sensing centres send for field verification.

## Who it is for

| Who | What they decide | What to use |
| --- | --- | --- |
| **District agriculture officer / nodal officer** | Where to send cluster officers, awareness teams and crop-residue machines in the next few days | *My district*: today's numbers, "Where to act first", Copy for WhatsApp, Download list |
| **Cluster or field officer** | Which villages to visit today | The list on a phone, Directions on each area, Field report after the visit |
| **Deputy Commissioner / SDM** | Is my district getting better or worse? Is the team acting on time? | Today's trend, Track record, the approved bulletin (print or WhatsApp) |
| **State departments, CAQM, pollution boards** | Which districts need attention this week | *All districts*: districts to watch, the region map, the season timeline |
| **Journalists, researchers, students** | How much smoke reaches Delhi; how good is the forecast | *Delhi air*, *Accuracy*, the API, the research layer (where switched on) |

## The screen

### Top bar

- **District:** choose your district. The choice is remembered on this device and goes into the
  page's link. *All districts* shows the whole region.
- **Satellite data to [date]:** how fresh the data is. If the data is old or the last update
  failed, a **yellow banner** says so: check before acting.
- **"The burning season ended on [date]":** between seasons (after 15 December) the site shows the last
  forecast of the season that finished. New forecasts start about 22 September.
- **Live / replay:** *Live* is the current season, or the last one between seasons. *Replay* is a finished season (2025) shown day
  by day with what really happened, for training and checking.
- **EN / हिं / ਪੰ:** English, Hindi or Punjabi for the whole screen, the reasons and the bulletin.
  Village and block names stay in English letters.

### My district

- **Today in [district]:**
  - **High-risk areas:** areas with a 35% or higher chance of a fire in the next 3 days.
  - **Areas likely to see a fire, next 3 days:** the expected number, from all areas' chances.
  - **Fires in the last 3 days:** with the trend (rising, falling, steady) against the 3 days before.
- **Where to act first:** the 10 riskiest areas (about 36 km² each). Each row shows the block, the
  largest villages, the level (High, Medium, Low, Very low) and the chance. Tap a row for details.
- **Copy for WhatsApp:** copies the day's numbers and the 10 areas with a map link for each, ready
  to paste into a group.
- **Download list:** a CSV file for Excel (block, tehsil, villages, level, chance, coordinates,
  map link).
- **Print:** a clean paper copy of the list.
- **Districts to watch** (with *All districts*): the districts expected to have the most fires.
  Tap one to open it.
- **Track record:** of the areas flagged in this district over the last 7 days whose outcome is
  known, how many actually had a fire within 3 days. This is how much to trust the list.

### An area (tap a row or a hexagon)

- **Block, tehsil, district** and **all villages** in the area; the largest are labelled on the map.
- **Directions:** opens Google Maps with directions to the area's centre.
- **Chance and level**, and its rank among all areas today.
- **Why the model says so:** the three biggest reasons in plain words (for example "18 fires in
  the 6 neighbouring areas over 7 days"), each marked as raising or lowering the risk.
- **Fires in this area, last 14 days** and **what actually happened** in the 3 days after (once
  known).
- **Report what the team found:** after a visit, choose one: *Burning now, Already burned,
  Harvested not burned, Ploughed, Standing crop, Nothing found*, and tap **Send report**. Reports
  are counted per district. They are the ground truth that shows whether the forecast helps, and
  they will be used to check the satellite-based "possible unreported burns".

### Bulletin

- The **daily bulletin** for the chosen district (or the regional one with *All districts*), in the
  chosen language: a headline, a short summary, 2-4 actions naming blocks and villages.
- **Draft** until an official approves it. **Approve** needs your name and post and the
  **approval code** your administrator gives you. If the data changes after approval, a note says
  so: check before sharing.
- **Copy for WhatsApp** and **Print**, as above.
- If your office is subscribed, the approved bulletin also arrives **every morning by Telegram or
  email**, without opening the site.

### Delhi air

Delhi's PM2.5 for the day (measured, or modelled where no measurement exists yet), the share added
by crop fires as a low-high range, the next 3 days, and the districts the smoke came from. The
share is a rough estimate: weather explains most of Delhi's pollution.

### Accuracy

How well the forecast did: on the live season so far or on the unseen 2025 season
(replay), compared with the best simple rule a person could apply.

### Map

- **Colours:** chance of a fire in the next 3 days. Bright orange = High (35%+), then Medium
  (20-35%), Low (10-20%), faint = Very low (5-10%). No colour = under 5%.
- **White dots:** fires detected by satellite that day.
- **White outline:** your district.
- **Research layers** (inside the legend, off by default, and hidden on public servers): *possible
  unreported burns*, fields that darkened on Sentinel-2 images with no fire detected nearby. Ploughed
  fields look similar, so these are only places to check, never evidence against a farmer.
- **Date bar:** step through days, or press play to watch the season. The left and right arrow keys
  also work.

### On a phone

The list comes first. Tap **Map** at the top to switch to the map, and **List** to come back. Links
copied from a phone open on the same district, day and language.

## Sharing a view

The page's address always holds the district, date, selected area and language. Copy it from the
browser and send it: the other person sees the same view.

## For administrators

Set these in `.env` (see `.env.example`):

| Setting | What it does |
| --- | --- |
| `FIRMS_MAP_KEY` | Turns on live mode (free NASA key). During a season the site updates every 3 hours |
| `PARALI_APPROVE_TOKEN` | The approval code for bulletins. Unset: approval is switched off |
| `PARALI_FIELD_TOKEN` | A code for field reports. Unset: anyone with the link can report |
| `PARALI_RESEARCH_LAYERS=0` | Hides "possible unreported burns". Do this on any public server |
| `PARALI_TELEGRAM_BOT_TOKEN`, `PARALI_SMTP_*` | Morning bulletins by Telegram or email |
| `PARALI_NOTIFY_AT=08:00` | Send them every day at this time (India time) |
| `PARALI_PUBLIC_URL` | The site's address, used in the links inside messages |
| `PARALI_TILES` | Map background tiles. The default (OpenStreetMap) is for demos only |

**Subscribing an office to the morning bulletin:** add it to `data/ops/subscribers.json`
(copy `deploy/subscribers.example.json`): name, district, language (`en`, `hi`, `pa`), and a
Telegram chat id and/or an email address. For Telegram, the officer first sends `/start` to your
bot; the chat id is shown by Telegram's `getUpdates` for the bot. Test with
`python -m parali notify --dry-run`. Only **approved** bulletins are sent unless
`PARALI_NOTIFY_DRAFTS=1`.

**Field reports so far:** `GET /api/field-report?district=<name>`, or the count under *Track
record*. They are stored in `data/ops/field_reports.db`. On the public server that file survives an
update of the site; copy it somewhere safe now and then ([server guide](../deploy/vm/README.md#backup)).

## Questions people ask

- **"The list says High but nothing burned."** On the live 2026 season, about half of the
  High-risk areas had a fire within 3 days. The other half did not: a forecast is a chance, not a
  certainty. The track record shows how it does in your district.
- **"The map is almost empty."** Outside October and November few areas are at risk. To see a busy day,
  go to early November with the date bar.
- **"A field burned but the area was not on the list."** The forecast only knows fires a satellite
  detects, and satellites pass over at fixed times. Report it with *Already burned*: those reports
  are exactly what improves it.
- **"Why are some village names spelled oddly?"** They come from the 2011 Census and LGD records.
- **"Can it be used to fine a farmer?"** No. It forecasts where fires are likely. Enforcement
  needs a verified fire at a field.
