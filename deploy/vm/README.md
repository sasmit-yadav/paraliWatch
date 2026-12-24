# Running Parali Watch on the server

The public site, <https://parali.sasmit.me>, runs on one small Azure VM (887 MB RAM) next to two other
apps. This page is everything needed to run it: how it is set up, how to deploy, how to go back, how
live data keeps itself up to date, and what to check when something looks wrong.

`<vm>` below stands for the SSH login of the server, for example `user@host`.

## How it is set up

```
browser ──HTTPS──► Caddy (parali.sasmit.me) ──► 127.0.0.1:8088 ──► container parali-app-1 (port 8000)
                                                                        │ mounted folders
                                                                        ▼
                                                                  ~/parali/data/
```

| On the server | What it is |
| --- | --- |
| `~/parali/docker-compose.yml` | Settings of the container. A copy of `deploy/vm/docker-compose.yml` |
| `~/parali/.env` | The NASA key: one line, `FIRMS_MAP_KEY=...`. Never in git |
| `~/parali/src/` | The code of the last deploy, used to build the image |
| `~/parali/data/live/` | The season being shown (forecast, fires, Delhi smoke, `meta.json`) |
| `~/parali/data/processed/` | Fires and weather of earlier seasons; the features need them |
| `~/parali/data/raw/` | Download cache |
| `~/parali/data/ops/field_reports.db` | Field reports sent from the site (created on first use) |
| `~/parali/data/bulletins/` | Bulletins written so far |

The `data/` folders are mounted into the container, so **a deploy does not lose them**. They are not
backed up anywhere else: see [Backup](#backup).

Choices for a small, shared, public server:

- **Memory:** the container may use 420 MB of RAM (1.2 GB with swap). If memory runs out, this app is
  the one stopped, not its neighbours.
- **Off here:** the possible-unreported-burns layer (`PARALI_RESEARCH_LAYERS=0`; it could be read as an
  accusation against a farmer) and bulletin approval (no `PARALI_APPROVE_TOKEN`).
- **Field reports are open:** anyone with the link can send one. Set `PARALI_FIELD_TOKEN` to need a code.

## Live data: what happens by itself

With the key in place the app checks every 10 minutes and, during a season, rebuilds the forecast
every 3 hours in a separate process. A trial rebuild on this server took 30 seconds and 287 MB, and the
site kept answering.

| When | What the site shows |
| --- | --- |
| 15 September | The new season starts. Rebuilds need a week of data first, so the old season stays |
| About 22 September to 15 December | Today's forecast, rebuilt every 3 hours |
| Until about 22 December | Rebuilds go on, because the last days of satellite data can still change |
| After that | The finished season, with a line saying it is over. No rebuilds until next September |

**Without the key** nothing breaks: the site keeps showing the last build in `data/live/`, and
`/api/live/status` says `off (set FIRMS_MAP_KEY in .env)`.

### Putting the key on the server

Get a free key at <https://firms.modaps.eosdis.nasa.gov/api/map_key/>. If it is already in the `.env` of
your laptop's checkout, this PowerShell line, run from the repository root, copies just that line and
restarts the app (about 20 seconds of downtime):

```powershell
(Select-String -Path .env -Pattern '^FIRMS_MAP_KEY=').Line | ssh <vm> "tr -d '\r' > ~/parali/.env && chmod 600 ~/parali/.env && cd ~/parali && docker compose up -d"
```

Then open `/api/live/status`: `state` should be `ok`.

## Deploying a new version

Pushing to GitHub does **not** change the site. Deploy by hand from the repository root, after the
tests pass and the change is committed (only committed files are sent). Use Git Bash on Windows.

```bash
# 1. send the code (without what the app does not need)
git archive HEAD -- . ':!models/burn_scars' ':!docs' ':!tests' | gzip \
  | ssh <vm> 'cd ~/parali && rm -rf src_new && mkdir src_new && tar -xz -C src_new'

# 2. build next to the running site (a few minutes; the site stays up)
ssh <vm> 'cd ~/parali && docker build -t parali-watch:new src_new'

# 3. keep the running version, then switch (about 20 seconds of downtime)
ssh <vm> 'cd ~/parali && docker tag parali-watch:latest parali-watch:previous \
  && docker tag parali-watch:new parali-watch:latest \
  && cp docker-compose.yml docker-compose.previous.yml && cp src_new/deploy/vm/docker-compose.yml . \
  && rm -rf src_previous && mv src src_previous && mv src_new src && docker compose up -d'
```

Check afterwards:

1. <https://parali.sasmit.me> opens, shows numbers, and the logo has its normal size. Look once in a
   browser that had the old version open, not only in a fresh one.
2. `/api/live/status` shows the expected `last_data_date`.
3. `ssh <vm> docker ps` lists every container as `healthy`, the other two apps included.

### Going back

```bash
ssh <vm> 'cd ~/parali && docker tag parali-watch:previous parali-watch:latest \
  && cp docker-compose.previous.yml docker-compose.yml && docker compose up -d'
```

## First-time setup of the data

Only for a new server. Build the live season on a laptop (`python -m parali data` once, then
`python -m parali live`) and copy what the server needs:

```bash
tar -cz data/live data/raw/firms_live data/raw/firms_live_noaa20 data/raw/weather_live_*.parquet \
  data/raw/smoke data/processed/{fires,weather,grid.parquet} | ssh <vm> 'cd ~/parali && tar -xz'
```

## Backup

Field reports are the only data here that cannot be rebuilt. To copy them, and the bulletins, to a laptop:

```bash
ssh <vm> 'cd ~/parali && tar -cz data/ops data/bulletins' > parali-backup.tgz
```

## When something looks wrong

| What you see | Likely cause | What to do |
| --- | --- | --- |
| Yellow banner: data is old, or the last update failed | NASA or weather service down, or the key refused | Read `error` in `/api/live/status`. It retries every hour by itself |
| `last_data_date` stops moving during a season, without an error | A satellite feed ended. FIRMS then answers with no rows; this happened with S-NPP on 2 Nov 2026 | Check [data availability](https://firms.modaps.eosdis.nasa.gov/api/data_availability/) and see [Live mode, section 4c](../../docs/LIVE.md#4c-which-satellite) |
| "Model format error" in the logs | Line ends of a model file changed on the way from Windows | `.gitattributes` prevents it; send the code with `git archive`, as above |
| Layout broken or old after a deploy | A browser kept old styles | Should not happen since 24 Dec 2026 (`no-cache` on page, styles and scripts). Ctrl+Shift+R shows whether it is that |
| Site down | Container stopped | `ssh <vm> docker logs --tail 50 parali-app-1`, then `docker compose up -d` in `~/parali` |

## Adding a domain

Create an A record to the server's IP, wait until it resolves, add the name to the Parali block in the
Caddy configuration and run `sudo systemctl reload caddy`. Caddy gets the certificate by itself. The
site also answers at <https://parali.4-240-122-194.sslip.io>.
