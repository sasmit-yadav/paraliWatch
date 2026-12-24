# Logo and brand files

<p align="center"><img src="../parali/app/static/brand/logo.svg" alt="Parali Watch logo" width="560"></p>

The logo shows what the project does: a satellite, a fire inside a target frame, and field furrows, in
a hexagon like the H3 cells of the forecast. The SVG files are redrawn from the original picture, so
they stay sharp at every size. All files are in `parali/app/static/brand/` and served at `/static/brand/`.

| File | Used for |
| --- | --- |
| `logo.svg` | Full logo on its black card: README and the guides |
| `mark.svg`, `wordmark.svg` | Page header: the hexagon and the name, separately, so they fit a phone |
| `logo-print.svg` | Printed lists and bulletins: dark ink for white paper |
| `favicon.svg`, `favicon.ico` | Browser tab: only hexagon and flame, because the full mark is unreadable at 16 px |
| `apple-touch-icon.png` (180), `icon-192.png`, `icon-512.png`, `site.webmanifest` | Phone home screen |
| `og.png` (1200 x 630) | Preview card when the link is shared (WhatsApp, LinkedIn) |

## Colours

| Colour | Hex | Where |
| --- | --- | --- |
| Logo lime | `#c0ea13` | The logo only |
| Interface green | `#76b900` | Buttons, tabs, selection (`--accent` in `style.css`, `ACCENT` in `map.js`) |

Fire risk always uses the orange ramp, never lime.

## Rules when changing it

- Keep the real `width` and `height` on the logo `<img>` tags in `index.html`. Without a stylesheet an
  SVG falls back to them, and large values once pushed the whole dashboard off screen.
- A file that changes keeps its name for up to an hour in browsers. Rename it, or add `?v=2`, if the
  change must show at once.
- `tests/test_api.py` checks that every brand file the page names is served.
- GitHub's own preview card is separate: repository Settings → General → Social preview → upload `og.png`.
