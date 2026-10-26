# Possible unreported burns: what the fire satellite misses

Everything else in this project counts fires the way NASA's VIIRS sensor sees them: something hot,
at 1:30 pm or 1:30 am. A field lit at 4 pm and out by 6 pm is never detected. Daytime detections
in Punjab and Haryana fell about 17x from 2021 to 2025 while night detections rose, which suggests
burning has partly moved to times the satellite does not see.

A burned field stays dark for days, though, and **Sentinel-2** photographs the same ground every
2-5 days at 10-20 m. This part finds fields that changed the way burned fields change, in places
where VIIRS saw nothing, and shows them as **places to check**.

Code: [`parali/detect/hidden.py`](../parali/detect/hidden.py). Commands:
`python -m parali unreported fetch --year 2025` (images, ~8 minutes per study area) and
`python -m parali unreported train`.

---

## 1. Study areas and images

Three 0.5 x 0.5 degree areas (about 47 x 55 km each) where burning was densest in 2025:
Tarn Taran-Amritsar and Sangrur-Patiala in Punjab, Kaithal-Kurukshetra in Haryana. They are drawn
as dashed boxes on the map; nothing outside them is checked.

For every clear Sentinel-2 date (10 Oct-30 Nov 2025; 12-13 dates per area) the six bands Prithvi
also uses (blue, green, red, NIR, SWIR1, SWIR2) are read straight from the public cloud copies at
40 m, with clouds masked using the scene classification layer. The two Sentinel-2 tiles covering
each area are merged.

## 2. What a burn looks like, and the first lesson

![Sentinel-2 false colour (SWIR2, NIR, red): before and after, VIIRS-detected blocks](images/unreported_detected.png)

In this false colour, growing crop is green, harvested straw is pale beige, and a field that
burned turns **dark maroon**. Flames themselves sometimes show as orange pixels (SWIR2 saturates).

The project's first attempt (Phase 3, [burn scars](BURN_SCARS.md)) compared single 20 m pixels
with VIIRS points and found almost no relation (1.1x). Two changes made the signal appear:

1. **Compare at the scale of the labels.** VIIRS locations are only good to ~375 m, so features are
   computed for **400 m blocks** (10 x 10 pixels) and their 3 x 3 neighbourhood.
2. **Use the direction of change.** Harvest makes a field brighter in visible light; burning makes
   it darker in both visible and NIR. A pixel counts as *newly dark* when NIR fell by more than
   0.05 to below 0.19 and visible brightness did not rise.

At block level the share of newly dark pixels alone separates VIIRS-detected blocks from the rest
with an AUC of 0.82 in Tarn Taran-Amritsar.

## 3. Learning without hand labels: positive-unlabeled learning

There are no maps of which fields burned. But VIIRS gives free, certain positives: a block with a
detection between two Sentinel-2 dates did burn. Every other block is *unlabeled*: mostly unburned,
some burned but missed. That is the **positive-unlabeled (PU)** setting.

- Features per block and date pair (29): newly-dark share; change in NIR, visible brightness, NBR,
  MIRBI (a burn index designed to separate char from soil and dry straw) and SWIR2 as mean, 10th
  and 90th percentile; before and after values; neighbourhood maxima/minima.
- Classifier: LightGBM, "detected" vs "everything else". Under the standard PU assumption its
  ranking of blocks is the same as a ranking by "burned or not".

**Evaluation: leave one area out.** Each area is scored by a model trained only on the other two,
so the score shows how it does in a place it has never seen:

| Area | Blocks | VIIRS-detected | AUC (model) | AUC (newly-dark share only) |
| --- | --- | --- | --- | --- |
| Tarn Taran-Amritsar | 196,972 | 512 | 0.830 | 0.820 |
| Sangrur-Patiala | 184,829 | 319 | 0.859 | 0.851 |
| Kaithal-Kurukshetra | 185,387 | 99 | 0.793 | 0.656 |

The learned model matters most where the simple rule is weakest (Kaithal, 0.66 -> 0.79).

## 4. From scores to "places to check"

A block becomes a **possible unreported burn** when:

1. its score is at least the score reached by the top 5% of VIIRS-detected blocks (it looks as
   burned as the clearest confirmed burns), and
2. no VIIRS detection lies within ~1.3 km of it in that window.

| Threshold (quantile of detected-block scores) | Detected blocks flagged | Undetected blocks flagged | Lift |
| --- | --- | --- | --- |
| median | 50% | 15.3% | 3.3x |
| 90th percentile | 10% | 1.9% | 5.2x |
| **95th percentile (used)** | **5%** | **0.9%** | **5.4x** |

In 2025 that gives 4,493 candidate blocks against 930 detected blocks over the three areas
(`eval/hidden_fires/windows_2025.csv` has every window). The map rings the 40 highest-scoring
candidates per area so an inspector has a short list; the card gives the totals.

## 5. What it cannot tell you (checked, not assumed)

![Random sample of candidates: before and after](images/unreported_candidates.png)

**A visual audit** of random samples of 16 detected blocks and 16 candidates found that the
candidates show the same change as the confirmed burns (pale straw to dark field). A few are cloud
shadow or water edges. But at 40 m, a **freshly ploughed field** can look much like a burned one,
and neither sample can be separated from ploughing by eye.

Evidence that many candidates are real burns:

- Candidates rise and fall with the burning season in all three areas (peaking 23 Oct-12 Nov) and
  fall to almost zero after 22 November. Tillage for wheat also happens in these weeks, so this is
  consistent with burning but does not prove it.
- The model is trained only on what confirmed burns look like.

Evidence against treating them as confirmed:

- No ground truth. The ratio of 4.8 candidates per detected block cannot be read as "VIIRS misses
  83% of burns" because some candidates are ploughing.
- We tried to turn the scores into a count of missed fires with the **Elkan-Noto PU correction**
  (P(burned) = score / c, where c = average score of detected blocks). The scores were too weakly
  separated (c = 0.004 in the leave-one-area-out scores), which would imply 114,000 burned blocks
  for 930 detected, that is VIIRS seeing under 1% of burns: an absurd answer. A method
  that gives absurd answers on real data is not used.

So the dashboard says *"changed like a burned field, no fire detected nearby: check first"*, never
"hidden fire".

**What would settle it:** 200-300 field visits or very high resolution images in one area, labelled
burned / ploughed / unchanged. Those labels would give precision directly, allow a proper
correction of VIIRS counts, and would also make a Prithvi fine-tune on Punjab possible (see
[burn scars](BURN_SCARS.md)).

## 6. Live season

Each live rebuild downloads any new clear Sentinel-2 dates for the three areas (the last 30 days)
and scores the latest 3 windows with the saved model. The map shows, for the selected date, each
area's latest window that ended on or before it (within 10 days).

## 7. Interview angles

- *Weak supervision:* labels from another sensor, and why their location error decides the
  spatial unit.
- *PU learning:* what it lets you do (rank) and what it cannot do here (calibrate counts), shown
  with the failed Elkan-Noto estimate.
- *Honest product design:* the same model output is labelled "place to check", not "fire",
  because the evaluation cannot rule out ploughing.
