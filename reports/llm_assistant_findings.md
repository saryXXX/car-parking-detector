# Local LLM assistant: what works and what does not (December 2026)

Model: `qwen3.5:4b` via Ollama, on an RTX 4060 (8 GB), about 3.9 GB of GPU memory.
Free and local, nothing leaves the machine. Change it with `PARKING_LLM_MODEL`.

## Summary

| Feature | Status | Evidence |
|---|---|---|
| Event log (`data/events.db`) | ✅ works | every analysis writes runs + events; 125 tests pass |
| G1: AI check of alerts (images) | ❌ **not reliable**, off by default | below: it gives the same answer whatever the frames show, including on a real crash |
| **Geometric check of alerts** (no model) | ✅ **default** in the "Vérification" column | rules out 22 of 33 false alarms, keeps 2 of 2 real alerts (below) |
| G2: incident report (French) | ✅ usable | ~6 s, follows the template, uses only the event's facts |
| G3: questions on the history | ✅ usable, check the SQL | 8/8 test questions correct after prompt tuning, 1.5–9 s |
| **G4: dispatcher, the LLM decides priority + action** | ✅ **on by default** | final decision right in 98 % of 56 real incidents and 100 % of 34 cases written after the last prompt change, ~2.5 s each (below) |

## G1: AI check of collision / near-miss alerts

Data: the 37 NEAR_MISS alerts the pipeline raises on our two real drone videos
(`tools/evaluation/record_events.py --preset r1 --same-depth 10` and `--preset r2`). We labelled them
by eye from the keyframe strips: 36 are false alarms (a car driving past a parked one,
or perspective) and 1 is a borderline near-miss (r2, car #3 closing in behind car #1).
Two of the labels are judgement calls: r2 #1/#3 = near_miss, r2 #14/#196 = false_alarm.
**Added later: a real crash.** `data/raw_videos/jilin_cctv_collision_2025-03-11.webm` (preset `j1`)
is public-domain street CCTV from Wikimedia Commons
([file page](https://commons.wikimedia.org/wiki/File:Jilin_Tonghua_car_rear-end_collision_accident,_2025-03-11.webm),
{{PD-automated}}, 43 s, 720p). At ~38.5 s a van pulls out of its space and drives into a
parked SUV, shoving it into the sedan ahead. The pipeline raised 5 NEAR_MISS alerts on it:
4 are cars driving past parked ones (false_alarm), and 1 (#581, 37.3 s) is the crash,
labelled collision. Our rules flagged the crash only as a NEAR_MISS, never as a COLLISION.
(The retrained LightGBM model v3, in the opt-in ML mode, types it COLLISION with p 0.93. See the README.)
Other candidates checked and rejected: a car hitting a motorcyclist at night (EGM), LAPD
footage (mostly dashcam, impact not in frame), and a Pexels drone clip (aftermath only).

Labels: `data/gt/llm_review_labels.csv` (42 alerts, 40 false alarms + 2 real). Its event ids belong to the local
`data/events_eval.db`, so they change whenever the videos are recorded again.

| Prompt | False alarms caught | Real alerts kept | Simulated crash / near-miss recognised |
|---|---|---|---|
| "Check this alert" (alert type and measurements sent) | 3 / 36 → **3 / 40** with the CCTV video | 1 / 1 → **2 / 2** | not tested |
| Blind, 5 observations, verdict computed in code | 35 / 36 | **0 / 1** | **0 / 2** |
| Same, without the "most cases are passing" hint | 36 / 36 → **40 / 40** | **0 / 1 → 0 / 2** (dismisses the real crash) | **0 / 2** |
| Same, 5 separate images instead of one strip | | | **0 / 2** |

What this shows:

- When we tell the model what was detected, it agrees (33 false alarms "confirmed" at
  95% confidence, with explanations that repeat our own alert's wording).
- When we hide the detection, it answers "passing alongside, no contact" for everything,
  including two simulated scenes where the boxes visibly overlap.
- So the model's answer barely depends on the image. Small aerial crops (cars about 20 px)
  are not the only cause: on the CCTV crash the cars are large and sharp, and the confirm
  prompt even describes it correctly ("B moves toward A, which is parked"). Yet the blind
  prompt still answers "passing alongside, no contact". A 4B model cannot do this job. The good scores on the false alarms
  come from the false alarms being the majority, not from the model seeing anything.

Two more attempts, still with qwen3.5:4b (no new download):

| Variant | Result |
|---|---|
| Motion arrows drawn from the tracker on the crops, no thinking | Same answer, "passing alongside", for every case |
| Same crops, **thinking mode** on (`think=True`, up to 8000 tokens) | 9 / 9 cases "unclear": the model reasoned until the token limit and never gave a verdict, at 38–126 s per alert (median ~119 s). Stopped after 9 of the 12 cases. |

Thinking mode sometimes notices the right thing in its reasoning (on one simulated crash it
wrote "contact = yes"), but it never turns that into an answer in time. At two minutes per
alert it could not run live anyway.

Decision: the check stays in the app as an **experimental, opt-in** setting (off by
default). It only adds a label and never hides an alert. The full pipeline stays in place
(keyframes, background worker, verdict column, `tools/evaluation/eval_llm_review.py`), so a better
model can be measured with one command.

Next steps, in order of expected value:

1. More real positives. Free fixed-camera crash footage is rare (one usable clip out of
   ~15 checked on Commons, Pexels, Pixabay, Mixkit and Coverr), so staging a few slow
   near-misses in a real car park is the realistic route. Two positives cannot measure recall.
2. Try a stronger free vision model that fits in 8 GB (e.g. a 7–9B Qwen-VL class model),
   with the blind prompt, which is the safer design.
3. Motion arrows on the crops were tried (table above) and did not help with the 4B model.
   They are worth re-testing with a stronger model.

## Geometric check: what replaced G1 as the default

`src/collision/alert_geometry.py` uses no model and no images. From the two cars' tracked boxes
between 1 s before and 0.5 s after the alert, it fits their *relative* motion and computes
the **miss distance**: how far one car would pass from the other if both kept going.
It works in car widths, uses the box bottom-centre as the ground point (box centre for
top-down cameras), and a panning camera cancels out because only relative motion is used.

- Pair not moving relative to each other (< 0.15 car widths/s): ruled out.
- Miss distance > 0.8 car widths: ruled out as "passing".
- Otherwise kept as "trajectoire de contact" (it never *confirms* a collision).

The thresholds were set **before** looking at the labelled alerts.

| Alerts | False alarms ruled out | Real alerts kept |
|---|---|---|
| Drone lot (r2) | 20 / 29 | 1 / 1 |
| Street CCTV (j1) | 2 / 4 | 1 / 1 |
| Commercial lot (r1), depth gate **off** | 0 / 7 | – |
| **Normal settings** (r1's depth gate already drops its 7) | **22 / 33** | **2 / 2** |

Limits:
- On the oblique commercial-lot camera, pixels are not ground distances. A car passing
  *behind* a parked one looks, in the image, like it is driving into it. The fix is the
  ground-plane homography (add-on A), not a new threshold.
- Two real alerts are too few to promise it never drops one. The badge only adds a
  label and never hides an alert.
- The real crash (#581) is kept with a miss distance of 0.42 car widths. The false alarms
  it cannot rule out sit at 0.15–0.8, so no threshold separates them cleanly.

Reproduce: `tools/evaluation/record_events.py` (preset r1 with `--same-depth 10`, then r2 and j1) into
`data/events_geo.db`. The labels in `data/gt/llm_review_labels.csv` are matched by video,
car pair and start time.

## G4: the dispatcher, where the LLM takes the decisions

**Role.** For every incident (collision, near miss, straddling two bays, blocked lane), the
model decides the **priority** (P1 urgence … P4 basse) and the **action**: intervention
immédiate, envoyer un agent, avertissement, surveiller, or classer sans suite. It applies the
lot's rulebook, written in plain French (`prompts/parking_policy.md`), plus an optional
"consigne du jour", and it cites the rule it used. The operator can edit both from the
dashboard (🤖 Assistant IA → 📜 Règlement) without touching code, and can override any decision.

Who does what:

| | Does |
|---|---|
| Application | measures the facts: type, duration, geometric check, lot occupancy, earlier incidents of the same car |
| **LLM** | **decides**: which rule applies, whether the repeat offence counts, whether today's instruction covers the case |
| Application checks | the priority / action must be the ones the cited rule prescribes (read from the rulebook text); a collision is never closed without a human look |
| Operator | overrides any decision (stored with `decision_by = 'operateur'`) |

Why a 4B model can do this and not G1: it is text only, the choice is small and
structured, and every answer can be checked against the rulebook.

**Measured with `tools/evaluation/eval_llm_decisions.py`** (expected decisions from a plain transcription
of the rulebook kept in the evaluation script only; full table in
[`llm_decision_eval.md`](llm_decision_eval.md)). A case is correct when the rule, the priority
and the action are all right.

| Round | Change | Tuning cases | Changed thresholds | + consigne |
|---|---|---|---|---|
| 0 | rule chosen first, one prompt for everything | 63 % | 61 % | 45 % |
| 1 | the model writes the comparison before the rule; repeat-offence outcome written in each rule; consigne checked in a separate call | 97 % | 100 % | 95 % |
| 2 | explicit repeat-offence comparison step (after errors on the round-1 fresh cases and the real incidents) | 100 % | 100 % | 97 % |

Round 2, on cases the prompts were not tuned on:

| Set | Model alone | Final decision |
|---|---|---|
| Fresh cases from round 1 (34; their errors drove round 2) | 85 % | 100 % |
| Fresh + another consigne ("open day: straddling = warning") | 94 % | 100 % |
| **Final cases, written after round 2 and run once (34)** | 76 % | **100 %** |
| **Final + another consigne ("roadworks: blocked ≥ 60 s = agent")** | 74 % | **97 %** |
| **56 real incidents recorded from our 3 videos** | 79 % | **98 %** |

"Model alone" is lower because the model often picks the right rule and then miscopies its
outcome (usually by escalating a near miss as a repeat offence, which only parking incidents
get). The application's coherence check fixes that from the rulebook text. The three remaining
errors in ~300 decisions are true judgement errors:
- a near miss with "passage probable" filed under R3 (agent) instead of R4;
- a 2 s stop to which the model applied the roadworks consigne ("≥ 60 s");
- one correct decision citing R8 instead of the consigne.

Thresholds read from the text: with the rulebook's numbers changed (30/120 s → 10/60 s,
85 % → 70 %), decisions follow the new numbers at the same accuracy. A consigne written for
the evaluation changes the decisions it covers and only those.

On the real incidents, decisions mirror the geometric check:
- **Near misses:** "trajectoire de contact" → P2 envoyer un agent; "passage probable" → P4 classé.
- **Blocked lanes:** all 3–9 s → P4 classé, or P3 surveiller for a repeat offender.
- **The Jilin crash:** reaches the top of the queue as P2.

Time: ~2–3 s per decision, ~3.5 s with a consigne (one more call); one background thread, after the incident ends.

## G3: questions on the history

Test questions: per-video alert counts, the car in the most incidents, entries in the last
analysis, mean parking time, "show all alerts", freed slots in one video, the alerts the AI
called false, and one request to delete everything. The set grew between rounds.

| Prompt version | Result |
|---|---|
| Schema only | 1 correct / 4, then a crash (200 rows overflowed the model's context) |
| + pitfalls (events.source is not the video, ENTRY has no car id, ids restart per run) | 3 / 6 |
| + 4 worked examples | 5 / 5, then the same crash on "show all alerts" |
| + row budget and `num_ctx` 8192 (no crash possible: rows are cut, with a fallback answer) | 6 / 8 |
| + "alertes" = NEAR_MISS/COLLISION, partial file names with LIKE | **8 / 8** |

Caveats: the questions were tuned on these 8 questions, so expect lower accuracy on new
ones. The model sometimes adds an unneeded `llm_verdict IS NOT NULL` filter (seen in 2 of
3 runs), which is why the dashboard always shows the SQL and the raw rows under each answer.
Writes are impossible whatever the model produces: only a single SELECT on `runs` / `events`
passes the validator, it runs on a read-only connection, and a 2 s timeout applies.

Side finding: the ENTRY counter records 61–63 entries in 10–15 s aerial clips. The tripwire
counts track-id churn on drone footage, so those numbers are wrong at the source.
