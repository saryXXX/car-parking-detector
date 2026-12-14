# 🅿️ Smart Parking: the project handbook

> **What this is.** One file that explains the whole project: what the app does and how each part works, which models we chose and why, how we trained them, the road we took (what worked and what failed), the numbers we measured, what every function in the code does, and step-by-step simulations of the important ones.
>
> **How to read it.** Click any ▶ line to open it. Diagrams and charts are [Mermaid](https://mermaid.js.org): they render on GitHub, and in VS Code with the *Markdown Preview Mermaid Support* extension (`Ctrl+Shift+V` to preview). Every simulation shows a **real output**: we ran the project's own functions to get it, and each one has a *Try it* snippet so you can re-run it from the repo root.

<details>
<summary><b>🧭 Pick a path</b> (click to open)</summary>
<br/>

| I want to… | Go to |
|---|---|
| Understand the app in 2 minutes | [1. The app in one picture](#1-the-app-in-one-picture) |
| Know how a feature works | [2. Feature tour](#2-feature-tour-how-each-thing-works) |
| Defend our model choices | [3. Why these models](#3-why-these-models) |
| See how we trained things | [4. Training and fine-tuning, step by step](#4-training-and-fine-tuning-step-by-step) |
| Know where the LLM stands | [5. The LLM layer](#5-the-llm-layer-built-and-measured) |
| Tell the story of the project | [6. How we got here: ups and downs](#6-how-we-got-here-ups-and-downs) |
| Quote numbers | [7. Stats and charts](#7-stats-and-charts) |
| Watch functions run | [8. Simulation lab](#8-simulation-lab) |
| Look up a function | [9. Function reference](#9-function-reference-every-function) |
| Plan the next steps | [10. How to improve it](#10-how-to-improve-what-we-built) |

</details>

## Contents

1. [The app in one picture](#1-the-app-in-one-picture)
2. [Feature tour: how each thing works](#2-feature-tour-how-each-thing-works)
3. [Why these models](#3-why-these-models)
4. [Training and fine-tuning, step by step](#4-training-and-fine-tuning-step-by-step)
5. [The LLM layer (built and measured)](#5-the-llm-layer-built-and-measured)
6. [How we got here: ups and downs](#6-how-we-got-here-ups-and-downs)
7. [Stats and charts](#7-stats-and-charts)
8. [Simulation lab](#8-simulation-lab)
9. [Function reference (every function)](#9-function-reference-every-function)
10. [How to improve what we built](#10-how-to-improve-what-we-built)
11. [Glossary](#11-glossary)

---

## 1. The app in one picture

**The problem.** Ground sensors for parking (magnetic, ultrasonic) are expensive, need civil works and break down. Most lots already have cameras.

**What we built.** A system that turns an ordinary camera (a fixed pole camera or a drone) into a parking manager:

- it detects every vehicle and follows it with a **persistent ID**;
- it keeps a live map of **free 🟢 / occupied 🔴** bays;
- it turns the tracks into signals: **dwell time, overstays, cars parked across two bays, cars blocking a lane, near misses and collisions**;
- it shows all of this in a **Streamlit dashboard**, with an **incident log**;
- it keeps a **history** of every analysis, checks each alert's geometry, and a local **LLM dispatcher decides** what to do about each incident (priority + action) from a rulebook written in French.

```mermaid
flowchart LR
    V["🎥 Video file / webcam / RTSP / drone"] --> R["FrameReader<br/>decode + resize off the main thread"]
    R --> G["Camera-motion compensation<br/>ORB + RANSAC vs a keyframe"]
    R --> T["Detection<br/>YOLOv8 · aerial YOLOv8s · 4K tiles"]
    T --> B["ByteTrack<br/>persistent IDs + ghost filter"]
    G --> W["Slot polygons warped<br/>to the current view"]
    W --> E
    B --> E["SpatialEngine<br/>slots ↔ cars"]
    E --> O["Occupancy<br/>rules · CNN · fusion · asphalt"]
    E --> A["Analytics<br/>dwell · tripwire · straddle · lane"]
    E --> C["Collisions<br/>rules or LightGBM"]
    O --> UI
    A --> I["IncidentLog"]
    C --> I
    I --> UI["🖥️ Dashboard<br/>annotated video + counters + incident board"]
    I --> L[("Event log<br/>data/events.db")]
    L --> GC["📐 Geometric check<br/>of each alert"]
    L --> D["⚖️ LLM dispatcher<br/>priority + action"]
    GC --> D
    D --> UI
```

**The real videos we test on** (two free Pexels 4K clips, plus a real crash):

| Name in code | Video | Camera | Slots |
|---|---|---|---|
| `r1` | Commercial lot, `14292633_3840_2160_30fps.mp4` | Oblique (pole / building) | 135 |
| `r2` | Drone's-eye view, `4196207-uhd_3840_2160_24fps.mp4` | Top-down drone | 235 |
| `j1` | Public-domain CCTV rear-end collision (Jilin, 2025), `jilin_cctv_collision_2025-03-11.webm` | Oblique street camera | 11 |

Plus **4 simulated scenarios** (proper parking, line straddling, near miss, collision) and **any video you upload**.

---

## 2. Feature tour: how each thing works

<details>
<summary><b>2.1 🚗 Vehicle detection</b> — finding every car in a frame</summary>
<br/>

**File:** [`src/detection/tracker.py`](../src/detection/tracker.py), [`src/detection/aerial_detector.py`](../src/detection/aerial_detector.py)

There are three detection paths, chosen by the camera:

```mermaid
flowchart TD
    F[frame] --> Q{camera?}
    Q -- "oblique / fixed" --> Y["YOLOv8-seg on the 720p frame<br/>imgsz 1280 so far cars stay visible"]
    Y --> FB{"far band set?<br/>(4K source)"}
    FB -- yes --> TL["same model on native-4K tiles<br/>across the far rows"]
    TL --> MG["keep tile boxes the full pass missed<br/>IoU ≤ 0.3 and centre not inside"]
    FB -- no --> BT
    MG --> BT[ByteTrack]
    Q -- "top-down drone" --> AE{aerial weights?}
    AE -- "geo-trax / VisDrone" --> AF["full frame, imgsz ≥ 1280, conf ≥ 0.25"]
    AE -- "only COCO" --> AT["overlapping tiles ⅓ width, 20 % overlap<br/>conf 0.05, class-agnostic, NMS merge"]
    AF --> SZ["size filter: long side 1.6 – 8.5 % of width"]
    AT --> SZ
    SZ --> BT2["standalone BYTETracker<br/>buffer ≥ 2 s"]
```

Key ideas:
- **Vehicle classes are found by name** (`car`, `truck`, `bus`, `motorcycle`, `van`…) in the model's label map, so any checkpoint works.
- **Segmentation models** (`*-seg.pt`) also give each car's **mask**. On an oblique camera the box contains a lot of background; the mask's ground band is the real footprint.
- **Far-band tiling**: on the commercial lot, far cars are ~20×15 px at 720p and were mostly invisible. Running the same model on native-4K tiles over that band raised accuracy from 81.3 % to 87.2 % (see [§7](#7-stats-and-charts)).

</details>

<details>
<summary><b>2.2 🎯 Tracking with persistent IDs (+ ghost filter)</b></summary>
<br/>

**File:** [`src/detection/tracker.py`](../src/detection/tracker.py) → `track()`, `_drop_ghosts()`

1. Detections go to **ByteTrack**, which matches them to existing tracks by IoU, in two rounds: high-score boxes first, then low-score boxes. The second round is why a half-hidden parked car keeps its ID.
2. **Ghost filter.** A second, partial detection over a parked car (its roof, half its body) used to start a new track for 1–3 frames, and that "ghost" stole the bay. Now a track **younger than 0.5 s** that sits **≥ 60 % inside** an established track is hidden.

Result: parked cars that keep one ID on the drone video went from **89.3 % → 99.4 %**. See [simulation S3](#s3-ghost-filter).

</details>

<details>
<summary><b>2.3 🧭 Camera-motion compensation (GMC)</b> — slots that follow the ground</summary>
<br/>

**File:** [`src/detection/motion_compensator.py`](../src/detection/motion_compensator.py), [`src/slots/slot_anchor.py`](../src/slots/slot_anchor.py)

Slots are drawn on **frame 0**. When a drone drifts or a pole sways, they must move with the ground.

```mermaid
flowchart LR
    F[new frame] --> O["ORB features<br/>on a 640 px copy"]
    O --> GM{"ground mask?<br/>(around cars only)"}
    GM --> M{"≥ 25 RANSAC inliers<br/>vs the KEYFRAME?"}
    M -- yes --> H1["H(0→now) = H(key→now) · H(0→key)"]
    M -- no --> P["match the previous frame"]
    P --> H2["H(0→now) = H(prev→now) · H(0→prev)"]
    H2 --> K["make this frame the new keyframe"]
    H1 --> AN["SlotAnchor: small affine correction<br/>fitted on parked cars (auto maps)"]
    K --> AN
    AN --> W["warp slots · hide slots out of view<br/>camera_dx/dy → true ground speed"]
```

**Why a keyframe?** Chaining frame-to-frame homographies loses slow drift: a drone drifting 0.1 px/frame gives ~identity at each step, so the sum stays 0 while the ground really moved 15–25 px. The old GMC drifted **up to 41 px**; the keyframe version stays at **~1–4 px**.

**Ground mask.** When the drone flies past buildings, roofs and trees move differently from the ground (parallax). Taking features only around the cars (which sit on the ground plane) fixes that.

**SlotAnchor.** For auto-built maps, the slots came from parked cars, so we can re-fit them on those cars each frame with a 6-parameter affine (a full 8-parameter homography swung by ±100 px with only ~15 cars). See [simulation S2](#s2-camera-motion-compensation).

</details>

<details>
<summary><b>2.4 🗺️ Slot maps</b> — where the bays are (hand-drawn, or built automatically)</summary>
<br/>

A slot map is a JSON file: polygons (4 corners) + optional `lane_zones`, `no_slot_zones`, `px_per_metre`, `far_band`.

| How | Tool | Best for |
|---|---|---|
| Click 4 corners per bay | [`src/slots/calibrate.py`](../src/slots/calibrate.py), [`calibrate_slots.py`](../archive/legacy_scripts/calibrate_slots.py) | any fixed camera |
| From parked cars, top-down | [`tools/mapping/auto_slots_from_detections.py`](../tools/mapping/auto_slots_from_detections.py) | drones, mostly-full lots |
| From parked cars + painted lines, oblique | [`tools/mapping/auto_slots_oblique.py`](../tools/mapping/auto_slots_oblique.py) + [`tools/mapping/painted_bays.py`](../tools/mapping/painted_bays.py) | pole cameras, angled drones |
| Fix a map by hand on any frame | [`tools/mapping/edit_slots.py`](../tools/mapping/edit_slots.py) | moving cameras |

**Top-down builder:**

```mermaid
flowchart LR
    S[sample N frames] --> D[detect cars]
    D --> F0["map boxes back to frame 0 (GMC)"]
    F0 --> P["persistent boxes:<br/>present in most frames = parked"]
    P --> C[group into columns]
    C --> O[drop outliers by area]
    O --> G["fill regular gaps with empty slots<br/>stop at grass islands"]
    G --> J[(slots.json + preview.jpg)]
```

**Oblique builder** makes three kinds of slots:
- `Slot_P*` — a car whose ground point stays still long enough is parked; its slot is the **ground band** of its mask;
- `Slot_L*` — bays traced from the **painted lines** (white-line segments → "ladders" of separators → quads between rungs). Lines are traced every 2 s so rows that come into view later are mapped too. A row is kept only if **≥ 3 different cars** were seen next to it (drops rooftop units and fences);
- `Slot_E*` — empty bays filled into gaps between parked cars of the same row.

Slots much bigger than their neighbours (a roof, a bus) are dropped.

</details>

<details>
<summary><b>2.5 🟢🔴 Occupancy</b> — four ways to decide if a bay is full, then hysteresis</summary>
<br/>

**File:** [`src/analytics/spatial_engine.py`](../src/analytics/spatial_engine.py) → `update()`

Each frame, every visible slot gets a **vote** between 0 and 1:

| Mode | Vote | When it is used |
|---|---|---|
| `rule` | 1 if a car covers **≥ 30 %** of its footprint in the slot (mask, or box samples) | default for demo videos |
| `cnn` | p(occupied) from the slot CNN | if trained weights exist |
| `fusion` | `0.6 × p_cnn + 0.4 × rule` | option in ⚙ settings |
| `either` | `max(rule, p_asphalt)` — car detected **or** bay doesn't look like empty asphalt | uploaded videos |

**Who owns the bay?** The car covering it most, with a **+0.2 bonus** for the car already parked there (stops ghosts and flicker).

**Hysteresis.** A single bad frame must not flip a slot. Each slot keeps its last **30 votes**:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> FREE
    FREE --> OCCUPIED: mean of last 30 votes ≥ 0.8
    OCCUPIED --> FREE: mean ≤ 0.2
    OCCUPIED --> OCCUPIED: between 0.2 and 0.8 → keep state, dwell timer runs
    FREE --> FREE: between 0.2 and 0.8 → keep state
```

See [simulation S5](#s5-occupancy-hysteresis) and [S6](#s6-the-whole-engine-on-a-badly-parked-car).

</details>

<details>
<summary><b>2.6 ⏱️ Dwell time, 🚪 tripwire, ⚠️ lane obstruction</b></summary>
<br/>

- **Dwell time** starts when a slot turns OCCUPIED and remembers the car ID. It is compared with the slot's `max_dwell_minutes` for **overstay** alerts.
- **Tripwire**: a virtual vertical line; each car ID whose ground point crosses it is counted once → entries.
- **Lane obstruction**: a car not in any slot, inside a `lane_zone`, moving slower than 15 px/s for **≥ 2.5 s**. Real footage without lane zones raises **no** obstruction (an auto map misses bays, and every parked car outside it was being flagged: 34 → 1 false incidents).

</details>

<details>
<summary><b>2.7 ↔️ Bad parking (across two bays)</b></summary>
<br/>

A car is "parked across two bays" when:
1. it covers **≥ 30 %** of its footprint in **two or more** slots, **and**
2. it is **stopped** (slower than 0.3 car lengths per second), **and**
3. this has lasted **≥ 0.5 s** (one-frame blips on far bays were most of the incident log: 26 → 3 incidents).

Both bays count as occupied immediately. See [simulation S6](#s6-the-whole-engine-on-a-badly-parked-car).

</details>

<details>
<summary><b>2.8 💥 Near-miss and collision</b> — rules, or the LightGBM model</summary>
<br/>

**Rule mode** (default, pixels). For each pair of nearby cars that are not both parked:

```mermaid
flowchart TD
    P[pair of cars] --> PK{both parked<br/>in slots?}
    PK -- yes --> X[ignore]
    PK -- no --> CAM{camera}
    CAM -- top-down --> TD["gap between outlines<br/>+ swept-box time-to-contact within 1 s"]
    CAM -- oblique --> OB["ground bands only<br/>+ same depth: bottom edges level within 20 % of car height"]
    CAM -- fixed --> FX["centre distance<br/>< 75 px collision · < 120 px near miss"]
    TD --> CL
    OB --> CL
    FX --> CL{"closing ≥ 20 px over ~0.3 s<br/>and ≥ 50 px/s?"}
    CL -- "+ contact / overlap > 0.2" --> COL[💥 COLLISION]
    CL -- "+ near zone" --> NM[⚡ NEAR_MISS]
    CL -- no --> N[normal]
```

**ML mode** (metres). For pairs closer than 8 m: 13 features (distance, closing speed, time-to-collision, braking, reversing…) → **LightGBM** → p(NORMAL / NEAR_MISS / COLLISION) → alert after **3 consecutive frames**. See [simulations S8–S10](#s8-swept-box-time-to-contact).

</details>

<details>
<summary><b>2.9 📋 Incident log and 🖥️ dashboard</b></summary>
<br/>

**Files:** [`src/analytics/incident_log.py`](../src/analytics/incident_log.py), [`app.py`](../app.py)

The engine produces alert **lists per frame**. The `IncidentLog` turns them into **one row per incident**: type, cars, slots, start, end, duration, status. Alerts that blink off for less than **1 s** are merged. Held alerts (bad parking, blocked lane) start when the car actually stopped, not when the alert fired. See [simulation S11](#s11-incident-log).

**Dashboard flow for an uploaded video** (fully automatic):

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant A as app.py
    participant CV as camera_view
    participant AS as auto-slot builder
    participant P as FramePipeline
    participant RC as replay cache
    U->>A: drop a video, press Play
    A->>CV: guess_view_of_video()
    CV-->>A: oblique or top_down + reason (toast)
    A->>AS: ensure_auto_slots() (first play only, progress bar)
    AS-->>A: slot map JSON in data/cache/auto_slots
    A->>RC: load(key)?
    alt already analysed
        RC-->>A: frames + numbers
        A-->>U: replay at the clip's own fps
    else first play
        loop every frame
            A->>P: process(frame, t)
            P-->>A: annotated frame + analytics
            A->>RC: ReplayWriter.add()
            A-->>U: frame, counters, incident board
        end
        A->>RC: commit()
    end
```

</details>

<details>
<summary><b>2.10 ⚡ Speed tricks</b> — how a laptop keeps up</summary>
<br/>

| Trick | Where | Gain |
|---|---|---|
| Decode + resize 4K on a background thread | `video_io.FrameReader` | hides ~50–60 ms/frame |
| GMC on the CPU while YOLO runs on the GPU | `pipeline.FramePipeline` | overlaps the two |
| Load models once per process + GPU warm-up when the page opens | `model_cache` | cold start ~15–20 s, paid once |
| Analyse once, replay at native fps | `replay_cache` | later plays are instant |
| Slot CNN only every 3 frames, batched | `SlotClassifier` | hundreds of slots stay real-time |
| Masks traced on the GPU, not `masks.xy` | `tracker.mask_polygons` | avoids copying ~66 MB/frame |
| Vectorised slot and pair pre-filters | `SpatialEngine.update` | a 240-car lot is ~29k pairs/frame otherwise |
| Plain-Python centroid for small polygons | `visualizer._centroid` | ~23 ms/frame saved on 235 slots |

</details>

<details>
<summary><b>2.11 📐 Geometric check of alerts + 📏 ground in metres</b> — is the car passing, or heading for contact?</summary>
<br/>

**Files:** [`src/collision/alert_geometry.py`](../src/collision/alert_geometry.py), [`tools/mapping/calibrate_ground.py`](../tools/mapping/calibrate_ground.py), `SpatialEngine` (metric branch)

Almost every false near miss on our videos is one car driving **past** another. A car driving **into** another moves along the line that joins them. The check fits the two cars' **relative** motion over the alert's last 1.5 s and computes how far apart they would pass if nothing changed (the *miss distance*, in car widths). A panning camera moves both cars the same way, so it cancels out.

```mermaid
flowchart LR
    T["track of A and B<br/>-1.0 s … +0.5 s"] --> P["relative position<br/>p(t) = B − A"]
    P --> V["least-squares slope<br/>= relative velocity v"]
    V --> S{"|v| < 0.15 widths/s?"}
    S -- yes --> FA1["📐 still: false alarm"]
    S -- no --> M["miss = |p × v| / |v|"]
    M --> Q{"miss > 0.8 widths?"}
    Q -- yes --> FA2["📐 Passage probable"]
    Q -- no --> K["⚠️ Trajectoire de contact"]
```

**Ground in metres (commercial lot).** On an oblique camera, a car passing *behind* a parked one touches it on screen while being metres away. `tools/mapping/calibrate_ground.py` fits a homography from the lot's painted bays (UK bays, 2.4 × 4.8 m) and stores it in the slot config. With it, the engine measures near-miss gaps and closing speeds in metres, and the check uses ground positions with a 1.8 m car width. The same 60 px on screen is 1.3 m near the camera and 4.9 m at the back of the lot ([S14](#s14-ground-homography-pixels-to-metres)).

It replaced the LLM image check as the default "Vérification" ([S13](#s13-geometric-check-of-an-alert)). It rules out 26 of 37 false alarms and keeps both real alerts.

</details>

<details>
<summary><b>2.12 🗂️ Event log, 🤖 assistant and ⚖️ AI dispatcher</b> — the LLM decides what to do about each incident</summary>
<br/>

**Files:** [`src/events/event_log.py`](../src/events/event_log.py), [`src/events/event_recorder.py`](../src/events/event_recorder.py), [`src/llm/llm_decision.py`](../src/llm/llm_decision.py), [`src/llm/llm_reviewer.py`](../src/llm/llm_reviewer.py), [`prompts/parking_policy.md`](../prompts/parking_policy.md)

Every analysis writes its events (entries, parked / left, incidents) to SQLite, `data/events.db`. Each alert also gets 5 keyframes. When an incident ends, the local LLM (Ollama `qwen3.5:4b`) acts as the lot's **dispatcher**. It reads the rulebook, written in plain French, and **decides** the priority (🔴 P1 … ⚪ P4) and the action (intervention, agent, warning, watch, close). It also cites the rule it applied and writes a one-line justification. The app checks the decision against the cited rule, and never lets a collision be closed. The operator can override any decision and edit the rulebook without code.

| Where | What you see |
|---|---|
| Live incident board | **Vérification** (geometric check) and **Décision** columns |
| 🤖 Assistant IA → ⚖️ Décisions | the queue sorted by priority, each decision's rule, justification and facts, **(Re)décider**, **👤 Modifier la décision** |
| 🤖 Assistant IA → 📜 Règlement | the rulebook and the « consigne du jour », editable |
| 🤖 Assistant IA → Incidents / Questions | keyframes, French report (G2), questions on the history (G3) |

Measured: the final decision is right on 98 % of 56 real incidents ([§5](#5-the-llm-layer-built-and-measured), [S15](#s15-the-ai-dispatcher-deciding-one-incident)).

</details>

---

## 3. Why these models

```mermaid
mindmap
  root((Models))
    Detection
      YOLOv8 n/s/m seg
        one-stage, real time
        masks for footprints
      geo-trax YOLOv8s aerial
        trained on drone views
        COCO calls top-down cars cell phones
    Tracking
      ByteTrack
        keeps low-score boxes
        parked cars keep IDs
    Occupancy
      YOLO11n-cls slot CNN
        99 % on PKLot held-out lot
        did not transfer to our cameras
      Asphalt classifier
        no training
        catches missed cars
      Rules + hysteresis
        default, measured best
    Collisions
      LightGBM
        tabular features, small data
        fast, explainable
    LLM planned
      Qwen3.5 4B via Ollama
        free, local, multimodal
```

<details>
<summary><b>🚗 YOLOv8 (and not Faster R-CNN, DETR…)</b></summary>
<br/>

| Criterion | YOLOv8 | Faster R-CNN | DETR-style |
|---|---|---|---|
| Speed | one pass, real time on a laptop GPU | two stages, ~8–12 fps | heavy, slow to fine-tune |
| Masks | `-seg` variants built in | Mask R-CNN, slower | extra head |
| Tracking | `model.track(tracker="bytetrack.yaml")` built in | external | external |
| Sizes | n / s / m / l / x: trade speed for accuracy | few | few |

We measured the sizes on the commercial lot: **n → s → m** gave 81.3 → 83.3 → 83.9 % accuracy, while **n + 4K tiles** gave 87.2 %. Lesson: **the problem was pixels, not model size**, so we kept the fast `yolov8n-seg` and fed it more pixels where needed.

</details>

<details>
<summary><b>🚁 geo-trax aerial YOLOv8s (and not our own drone fine-tune)</b></summary>
<br/>

COCO-trained YOLO barely sees cars from straight above (small, roof-only, it often says *cell phone*). Our own fine-tune on 75 frames **collapsed** ([§4.1](#41-attempt-1--fine-tuning-yolov8n-on-our-drone-frames-failed)). The **geo-trax** YOLOv8s (11.1 M parameters, trained on drone datasets, CC-BY-4.0) was trained on far more aerial data than we could label. Result on the drone video: **0 → ~220 of 241 slots** right at first, **99.8 %** after the slot map and tracker fixes.

</details>

<details>
<summary><b>🎯 ByteTrack (and not SORT / DeepSORT)</b></summary>
<br/>

SORT and DeepSORT drop low-confidence detections. In a parking lot, cars are often partly hidden (poles, trees, other cars), so their scores drop and they would lose their ID. ByteTrack associates **low-score boxes in a second round**, which keeps IDs through partial occlusion. It also needs no appearance network (DeepSORT does), so it is faster.

</details>

<details>
<summary><b>🅿️ YOLO11n-cls slot CNN, and why rules still win</b></summary>
<br/>

A small image classifier on a **rectified crop** of each bay is the classic approach (PKLot / CNRPark literature). YOLO11n-cls is tiny, fast, and trains with one command. It reached **99 % top-1** on a **held-out parking lot** of PKLot.

But on **our** cameras it scored **60–91 %**, below the rules (87–99.8 %). PKLot is fixed cameras, mostly side-on, with large bays; ours are a 4K drone and a very wide oblique view with tiny far bays. So the rules stay the default, and the CNN stays an option.

</details>

<details>
<summary><b>🧱 Asphalt classifier (no training at all)</b></summary>
<br/>

On uploaded 4K fly-overs the detector misses many parked cars. An empty bay is plain asphalt; a car of any colour stands out. Each frame: take the inner 60 % of each bay → find the asphalt colour (median of the most uniform bays) → p(occupied) = share of pixels far from it in CIELAB. Nothing to train, so nothing to transfer. Its known weakness: oil stains and shadows read "full".

</details>

<details>
<summary><b>💥 LightGBM for collisions (and not a deep sequence model)</b></summary>
<br/>

- Collisions are **rare**; we have **no real labelled crashes**. We generate trajectories in a simulator, so the input is **tabular** (13 numbers per pair of cars).
- Gradient-boosted trees are the strongest simple model on tabular data, train in minutes on a CPU, run in microseconds, and their feature importances can be explained to a jury.
- A deep model (LSTM, transformer) would need far more, and more realistic, data.

</details>

---

## 4. Training and fine-tuning, step by step

```mermaid
journey
    title Our learning path with models
    section Phase 1 · first fine-tune
      Extract 75 drone frames: 4: Team
      Label car, empty_slot, occupied_slot: 2: Team
      Train YOLOv8n (CPU, no CUDA): 2: Team
      Model collapses, 0 % recall: 1: Team
    section Phase 2 · use what exists
      Switch to aerial geo-trax weights: 5: Team
      Slot CNN on 120k PKLot crops: 4: Team
      CNN fails to transfer to our cameras: 2: Team
    section Phase 2 · learn from simulation
      Simulate 17.6k car-park conflicts: 4: Team
      LightGBM beats the pixel rule: 5: Team
    section Phase 3 · measure, then fix
      Hand-label 19 frames, 3,300 checks: 3: Team
      4K tiles, ghost fix, training-free asphalt: 5: Team
```

<details open>
<summary><b>4.1 Attempt 1 — fine-tuning YOLOv8n on our drone frames (failed)</b></summary>
<br/>

**Goal:** teach YOLOv8n to see top-down cars and bay states.

| Step | What we did |
|---|---|
| Data | `extract_frames.py`: every 5th frame of the 4K drone clip, resized to 1080p → **75 frames**; plus 40 generated "parking_sample" images (32 train / 8 val) |
| Labels | 3 classes: `car`, `empty_slot`, `occupied_slot` (YOLO format, semi-auto with `semi_auto_annotate.py`) |
| Augmentation | `data_augmentation.py`: blur, brightness ±, contrast, noise… → 192 label files |
| Training | `finetune_model.py`: YOLOv8n, 50 epochs, imgsz 640, batch 8 (4 on CPU), lr0 0.01, mosaic, patience 20; `train_parking.py`: frozen backbone (`freeze=10`), cosine LR |

**What went wrong:**
1. **Config bug.** `finetune_model.py` rewrote `dataset.yaml` with `nc: 1`; YOLO's `.cache` files kept the wrong class count ([`IMMEDIATE_FIX.md`](archive/IMMEDIATE_FIX.md)).
2. **No GPU.** `torch.cuda.is_available()` was False → CPU training, hours per run ([`TROUBLESHOOTING.md`](archive/TROUBLESHOOTING.md)).
3. **The model collapsed.** On a drone frame it returned **242 overlapping `occupied_slot` boxes and 0 `car` boxes**, with confidence 1.00 on trees and grass. `evaluate_model.py` on 8 validation images: **128 ground-truth cars, 1 detection, 0 true positives → 0 % recall** ([`evaluation_results.json`](../archive/legacy_scripts/evaluation_results.json)).
4. **The 99.5 % we first saw was a mirage**: validation frames came from the same clip as training frames (near-duplicates).

**What we learned (and applied everywhere after):**
- ❌ Don't mix **objects** (`car`) and **states of places** (`occupied_slot`) in one detector. Bay state belongs to geometry or to a classifier.
- ❌ 75 frames of one clip is not a dataset. ✅ Use a model already trained on thousands of aerial images.
- ✅ **Validate on a different video / lot / session**, never on frames of the training clip.
- The collapsed weights (`models/yolov8n_parking*.pt`) are kept only as a warning: **do not use**.

</details>

<details>
<summary><b>4.2 Slot CNN — trained on PKLot, then fine-tuned</b></summary>
<br/>

```mermaid
flowchart LR
    PK[(PKLot XML<br/>rotated bay boxes)] --> BD["build_slot_dataset.py<br/>warp each bay to an upright crop"]
    BD --> SPL["split by LOT, not by image<br/>train / val / test"]
    SPL --> DS[("120,000 crops<br/>20k occupied + 20k empty per split")]
    DS --> TR["yolo classify train<br/>YOLO11n-cls, 224 px"]
    TR --> W[(best.pt<br/>99 % top-1 held-out lot)]
    W --> FT["finetune_slot_classifier.py<br/>your camera: 15 epochs, lr0 0.0005"]
    LB["label_slots_interactive.py<br/>click bays on your video"] --> BD2["build_slot_dataset.py --source video"]
    BD2 --> FT
```

| Setting | Value |
|---|---|
| Base | `yolo11n-cls.pt` (ImageNet-pretrained) |
| Data | 120,000 PKLot crops, perfectly balanced, split by parking lot |
| Training | 25 epochs, **1.9 h** ([`train_slot_cnn.log`](../train_slot_cnn.log)) |
| Result | **99.0 % top-1** on the held-out lot |
| Fine-tune on a new camera | from PKLot weights: 15 epochs, `lr0 = 0.0005` (small steps so it adapts without forgetting); from scratch: 60 epochs, `lr0 = 0.01` |
| On our real videos | **60–91 %**, below the rules → not the default |

**Why the low learning rate for fine-tuning?** The PKLot weights already know "car vs asphalt". A large step would overwrite that with a few hundred new crops; a small one nudges it toward the new camera.

</details>

<details>
<summary><b>4.3 Collision model — learning from a simulator</b></summary>
<br/>

We have no video of real crashes, so we **simulate** them with exact geometry.

```mermaid
flowchart LR
    SIM["simulate_trajectories.py<br/>6 m aisle · 2.5×5 m bays · 1.8×4.5 m cars"] --> LAB["labels from exact geometry (shapely)<br/>COLLISION: rectangles touch<br/>NEAR_MISS: < 1.0 m or TTC < 1.5 s<br/>NORMAL: otherwise"]
    LAB --> PQ[("trajectories_v3.parquet<br/>18,498 clips")]
    PQ --> FEAT["train_collision_model.py<br/>13 features per frame, per pair"]
    FEAT --> SPLIT["held-out range: car B > 5 m/s<br/>+ random 10 % validation"]
    SPLIT --> LGB["LightGBM, 3 classes<br/>balanced class weights<br/>lr 0.05 · 31 leaves · ≤ 500 rounds"]
    LGB --> OUT[("collision_lgbm.txt + .json<br/>thresholds 0.9 / 0.9, 3-frame hysteresis")]
```

| Item | Value |
|---|---|
| Scenes | 60 % car A reverses out of a bay (0.5–2.5 m/s) while car B drives the aisle (2–6 m/s), either may brake · 20 % car B drives past a parked A · 20 % two parked cars, 2.4–8 m apart |
| Samples | 18,498: 16,077 NORMAL · 1,471 COLLISION · 950 NEAR_MISS |
| Feature rows | 1,380,990 train · 338,692 held-out range · 144,516 random val |
| Imbalance fix | weight = n / (classes × count), like sklearn's `"balanced"` |
| Noise | 15 cm position jitter and up to 10 % dropped frames, added **after** labelling |
| Labels per frame | the clip's label only from 2 s before the event to 0.5 s after; other frames NORMAL |
| Generalisation test | trained **without** any scene where car B is faster than 5 m/s, tested **only** on those |

**Results on the held-out range** ([`reports/collision_eval.md`](../reports/collision_eval.md)):

| | COLLISION recall | NEAR_MISS recall | Mean warning before the event |
|---|---|---|---|
| **LightGBM v3** | **0.76** | **0.55** | **0.87 s early** |
| LightGBM v1 | 0.79 | 0.35 | 0.80 s early |
| Pixel rule ported to metres | 0.01 | 0.10 | 0.21 s **late** |

Honest caveat: per-frame precision is still low (COLLISION 0.30, NEAR_MISS 0.19; v1 had 0.21 / 0.08). Counted per clip, 23 % of normal clips still raise a false alarm (v1: 62 %). [Simulation S10](#s10-collision-model-features-and-lightgbm) shows what changed between v1 and v3.

</details>

<details>
<summary><b>4.4 What we chose NOT to train</b></summary>
<br/>

| Component | Instead of training | Why |
|---|---|---|
| Drone detector | downloaded geo-trax weights | far more aerial data than we could label |
| Oblique detector | COCO YOLOv8-seg + 4K tiles | the misses were resolution, not knowledge |
| Bay state on uploads | asphalt colour test | no labels needed, works on any lot |
| Camera type | two image cues (sky, perspective) | 2 rules beat a classifier we'd have to label for |

</details>

---

## 5. The LLM layer (built and measured)

> **Status (December 2026):** built. The LLM **takes decisions** as the lot's dispatcher (G4): for every incident it decides the priority and the action by applying the rulebook, right in 98 % of 56 real incidents. The event log, the reports (G2) and the questions on the history (G3) work. The AI check of alerts from images (G1) is **not reliable** with the 4B model, so it is an opt-in, experimental setting. Full numbers: [`reports/llm_assistant_findings.md`](../reports/llm_assistant_findings.md).

**Rule #1:** the LLM never runs per frame. Vision models detect; the LLM works on **events** (a few seconds of delay is fine) and on **questions**.

**Choice:** **Ollama** + **`qwen3.5:4b`**: free, open weights, runs **locally** on the RTX 4060 (8 GB, about 3.9 GB used) next to YOLO, reads images, writes French. Nothing leaves the laptop. Another model: set `PARKING_LLM_MODEL`.

```mermaid
sequenceDiagram
    autonumber
    participant E as SpatialEngine
    participant R as EventRecorder
    participant L as Event log (data/events.db)
    participant Q as Background worker
    participant O as Ollama qwen3.5:4b
    participant D as Dashboard
    E->>D: NEAR_MISS alert (shown at once)
    E->>R: same record + raw frame + tracks
    R->>L: event row, then 5 cropped keyframes (t-1.0 s to t+0.5 s)
    R->>Q: review(event_id), only if the setting is on
    Q->>O: prompt + keyframe strip + event JSON (AlertVerdict schema, temperature 0)
    O-->>Q: verdict, confidence, cause, French reason
    Q->>L: store verdict
    L-->>D: "Vérif. IA" column (never hides an alert)
```

| Task | Input | Output | Result on our data |
|---|---|---|---|
| **Event log** | every frame's record | `runs` + `events` tables, keyframes per alert | ✅ every analysis, simulation and live run |
| **G1** alert check | keyframe strip + tracker JSON | `collision / near_miss / false_alarm / uncertain` + cause + reason | ❌ answers the same thing whatever the image shows (below) |
| **G2** incident report | one event + its verdict | French Markdown report | ✅ ~6 s, follows the template |
| **G3** questions on history | "combien de risques par vidéo ?" | SQL (checked, read-only) + rows + French answer | ✅ 8/8 test questions after tuning, 1.5–9 s |
| **G4** dispatcher (**decides**) | one incident's measured facts + the rulebook (+ consigne du jour) | rule applied, priority P1–P4, action, French justification | ✅ 98 % of 56 real incidents, 100 % of 34 unseen cases, ~2.5 s |

**Where it is in the app:** *⚙ Model settings* has the G1 switch (off), the **Décisions IA** switch (on) and a green/grey status line. During playback the incident board gets **Vérification** and **Décision** columns. On the browse screen, **🤖 Assistant IA** has four tabs: **⚖️ Décisions** (queue sorted by priority, each decision's rule, justification and facts, **(Re)décider**, **👤 Modifier la décision**), **Incidents** (keyframe strip, **🔍 Vérifier**, **📝 Rédiger le rapport**), **📜 Règlement** (rulebook and consigne du jour editor) and the question box (the SQL and rows are always shown under the answer).

**How we built it, no training:**
1. `ollama pull qwen3.5:4b`, `pip install ollama pydantic`.
2. `src/events/event_log.py`: SQLite (WAL) with `runs` and `events`; every method opens its own connection, so the worker thread can write.
3. `src/events/event_recorder.py`: turns the dashboard's per-frame records into events. It keeps ~1.2 s of raw frames and saves 5 crops around the two cars. *Bug found by a test:* the "before" frames were first read at save time, so the strip started at t-0.6 s. They are now snapshotted at alert time.
4. `src/llm/llm_reviewer.py`: structured output (`format=AlertVerdict.model_json_schema()`, `think=False`, temperature 0), one background thread, `keep_alive=0` at the end of a run. G3 SQL must be a single SELECT on `runs`/`events`, runs on a read-only connection, 2 s timeout.
5. **Evaluate before trusting** (`tools/evaluation/record_events.py`, `tools/evaluation/eval_llm_review.py`): 37 real alerts from our two drone videos, labelled by eye.

**The G1 result: an honest failure.** 36 of the 37 real alerts are false alarms (a car driving past parked ones), and 1 is a borderline near-miss.

```mermaid
xychart-beta
    title "G1: false alarms correctly tagged (out of 36)"
    x-axis ["Alert type sent", "Blind prompt", "Blind, no hint"]
    y-axis "Alerts" 0 --> 36
    bar [3, 35, 36]
```

The chart looks like progress, but it is not. When we send the alert type, the model **agrees** with it (33 false alarms "confirmed" at 95%). When we hide it, the model says "passing alongside, no contact" for **everything**, including two simulated scenes where the boxes overlap, and it then dismisses the one real near-miss. The answer barely depends on the image. Aerial cars are about 20 px in the crop, too small for a 4B model. So G1 is **off by default**, labelled experimental, and can only add a tag. The measurement pipeline stays, so a stronger free vision model can be tested with one command.

**What replaced it: a geometric check, no model.** `src/collision/alert_geometry.py` fits the two cars' *relative* motion around the alert and computes how far apart they would pass ("miss distance", in car widths; a panning camera cancels out). Passing more than 0.8 car widths apart means "📐 Passage probable"; otherwise "⚠️ Trajectoire de contact". With thresholds fixed before looking at the labels, it rules out **22 of 33** false alarms and keeps **both** real alerts, including a public-domain CCTV crash we added (preset `j1`). It fails on the oblique commercial-lot camera, where pixels are not ground distances; that is what the ground-plane homography (add-on A) is for. The LLM now writes the explanation from these numbers instead of judging images.

**G3: what prompt tuning fixed.** A small model writes plausible but wrong SQL. It filtered `events.source = 'video'` (that column holds rule/ml) and answered "0", and it counted distinct car ids for ENTRY rows (which have none). It improved through four rounds, from 1 correct out of 4 to 8 out of 8 (details in the findings report): schema pitfalls first, then four worked examples, then a row budget plus `num_ctx` 8192 to stop a context overflow, then two vocabulary notes. Because the model can still be wrong, the SQL and the rows are always shown.

**G4: the role where the LLM decides.** The model is the lot's **dispatcher**. When an incident ends, `src/llm/llm_decision.py` gives it the facts the application measured (type, duration, geometric check, occupancy, earlier incidents of the same car) and the rulebook `prompts/parking_policy.md`, written in plain French with rules R1–R10. It answers in a fixed JSON format: the comparison of facts and thresholds, the rule, whether the repeat offence counts, the priority, the action and a justification. The application then checks one thing and enforces one invariant. The priority and action must be the ones the cited rule prescribes, read from the rulebook text. A collision is never "classée sans suite". The operator edits the rulebook and a "consigne du jour" in the 📜 Règlement tab, sees the queue sorted by priority in ⚖️ Décisions, and can override any decision.

```mermaid
flowchart LR
    I["Incident ends"] --> F["Facts measured by the app<br/>type · duration · geometric check<br/>occupancy · earlier incidents"]
    F --> C{"Consigne du jour?"}
    C -->|yes| CC["LLM: does it cover this incident?"]
    CC -->|yes| D["Decision = consigne"]
    CC -->|no| L
    C -->|no| L["LLM applies the rulebook<br/>comparison → rule → repeat offence → P + action"]
    L --> G["App checks: outcome of the cited rule;<br/>a collision is never closed"]
    D --> G
    G --> Q["⚖️ queue, most urgent first<br/>operator can override"]
```

How it got there, all on the same 4B model (`tools/evaluation/eval_llm_decisions.py`, details in the [findings](../reports/llm_assistant_findings.md)):

| Round | What changed | Score on the tuning cases (decision + rule right) |
|---|---|---|
| 0 | the model names the rule first; "raise the priority one level" for repeat offences; consigne in the same prompt | 63 %, consigne 45 % |
| 1 | it writes the comparison before choosing; each rule states its own repeat-offence outcome; consigne checked in its own call | 97 %, consigne 95 % |
| 2 | explicit repeat-offence comparison step | 100 %, consigne 97 % |

On cases written **after** the last change and run once: 100 % (rulebook) and 97 % (with a new consigne). On the 56 real incidents of our videos: 98 %. With the thresholds changed in the text (30/120 s → 10/60 s), decisions follow the new numbers: the model reads the rulebook instead of guessing.

Fine-tuning the LLM is **not** planned: we have 37 labelled alerts, and the G1 problem is what the model can see, not how it is prompted.

---

## 6. How we got here: ups and downs

```mermaid
timeline
    title Smart Parking, from scoping to the AI dispatcher
    Nov 5-6 2026 : Phase 1 scoping talk : simulator with 4 scenarios : first YOLOv8 + ByteTrack commit
               : LightGBM collision model, slot CNN, test suite
               : YOLOv8n drone fine-tune collapses
    Nov 24 : aerial detector geo-trax : auto slot map for the drone (235 slots) : keyframe GMC (41 px drift → 1-4 px)
    Nov 27 : modular pipeline, replay cache : oblique auto-slots : README overhaul
    Dec 4 morning : evaluation tools + hand-labelled ground truth + CI : drone 99.8 %, commercial lot 81 %
    Dec 4 midday : 4K far-band tiles (81.3 → 87.2 %) : ghost-track fix (ID stability 89 → 99.4 %)
    Dec 4 afternoon : incident board : same-depth rule (7 false near misses → 0) : incidents 26 → 3
    Dec 4 evening : fully automatic uploads : camera-type guess, painted-line bays, asphalt classifier
    Dec 10-12 : event log + local LLM (Ollama qwen3.5 4B) : reports and questions work : image check of alerts fails
    Dec 12-13 : geometric check of alerts : real CCTV crash added (j1) : ground homography for the commercial lot
    Dec 13 : collision model v3 (false alarms 62 → 23 % of clips)
    Dec 14 : AI dispatcher, the LLM decides priority + action (63 → 98-100 %) : PR #2 merged
```

```mermaid
gitGraph
    commit id: "init YOLOv8+ByteTrack"
    commit id: "ML collision, slot CNN"
    branch feat/aerial-detection-slot-maps
    commit id: "aerial + keyframe GMC"
    commit id: "pipeline + replay cache"
    commit id: "eval + ground truth + CI"
    commit id: "4K far-band tiles"
    commit id: "ghost-track fix"
    commit id: "incident board"
    commit id: "same-depth rule"
    checkout main
    merge feat/aerial-detection-slot-maps id: "PR #1"
    branch feat/auto-slots-upload
    commit id: "auto slots on upload"
    commit id: "camera type, empty bays"
    commit id: "painted bays + asphalt"
    commit id: "LLM dispatcher, geometry, homography, v3"
    checkout main
    merge feat/auto-slots-upload id: "PR #2"
```

<details open>
<summary><b>📉📈 The ups and downs, one by one</b></summary>
<br/>

| # | 😟 What went wrong | 🔍 Root cause | 🛠️ Fix | 📈 Result |
|---|---|---|---|---|
| 1 | Drone fine-tune: 0 % recall | 75 frames, mixed object/state classes, leaky validation | aerial geo-trax weights | 0 → ~220 of 241 slots right |
| 2 | Training wouldn't start right | script rewrote `nc: 1`, stale `.cache` | fixed script, cleared cache | trained (then collapsed, see #1) |
| 3 | Commercial lot: every slot "empty" | slots drawn at 4K, app runs at 720p → polygons outside the frame | new zone-aware calibration | slots visible |
| 4 | Hand-drawn drone map useless | polygons spanned 1.5–2 bays, 141 of ~260 bays | map built from parked cars | 235 aligned slots |
| 5 | Slots slid off the bays on the drone | frame-to-frame GMC loses slow drift | match against a keyframe | 41 px → 1–4 px |
| 6 | Phantom empty slots on grass | gap filling crossed grass islands | vegetation mask stops rows | gone |
| 7 | Far cars missed (oblique) | ~20×15 px at 720p; 92 of 115 misses had no detection | native-4K tiles on the far band | 81.3 → 87.2 % |
| 8 | Parked cars "changing ID" | 1–3 frame ghost tracks stole bays | ghost filter + biggest-cover owner | 89.3 → 99.4 % one ID |
| 9 | 7 false near misses | car behind a parked one overlaps it on screen | same-depth gate | 7 → 0 |
| 10 | Incident log flooded | one-frame straddle blips on far bays | 0.5 s hold | 26 → 3 incidents |
| 11 | 34 "lane blocked" on uploads | no lane zones → every unmapped car flagged | require lane zones on real footage | 34 → 1 |
| 12 | Page jumping during playback | alert banner created/removed constantly | fixed-height one-line bar | stable page |
| 13 | Slot CNN 99 % → 60–91 % on our videos | domain gap (PKLot ≠ our cameras) | keep rules default; asphalt test for uploads | accuracy kept |
| 14 | Uploads used a map from another camera | layout picked by hand | auto map per video + camera guess | zero settings |
| 15 | Replay cache crash on Windows | folder briefly locked during rename | retry the rename | stable |
| 16 | LLM "confirms" 33 of 36 false alarms | told what was detected, a 4B vision model just agrees | hide the detection | it then dismisses everything, even a real crash |
| 17 | The image check can't be fixed by prompting | 4B model barely looks at the frames; thinking mode: 2 min/alert, never answers | replace it with a geometric check (no model) | 26 / 37 false alarms ruled out, real alerts kept |
| 18 | Geometry fails on the oblique camera | pixels are not ground distances | homography from the painted bays | mean error 0.09 m |
| 19 | First metric rule: 3 false COLLISIONs on far cars | at the back, 1 px ≈ 20 cm, so jitter looks like motion | resolution limit + jitter-scaled thresholds | 0 |
| 20 | One car, two boxes → false near miss | duplicate detection of the same car | `same_vehicle()` skip | gone |
| 21 | Collision model flags two parked cars | speed from two frames: 15 cm jitter = 5 m/s; heading differed train vs runtime | 0.5 s least-squares velocity, one heading rule, parked pairs simulated | parked false alarms 110/110 → 8/108 |
| 22 | LLM dispatcher right only 63 % | it named the rule before reasoning; "raise one level" arithmetic | reason first, outcomes written per rule, consigne in its own call | 97–100 % |
| 23 | Real drone near misses escalated as repeat offences | the same car is in many near misses | explicit count-vs-threshold step + app checks outcome vs rule | 98 % of 56 real incidents |

</details>

**Three habits that made the difference:**
1. **Measure first.** Until we hand-labelled frames (Dec 4), we were guessing. The labels showed that far cars, not the model, were the problem.
2. **Diagnose before fixing.** "Parked cars change ID" looked like a tracker problem; it was a bay-ownership bug.
3. **Each rule has a test that fails when you break the rule.** 146 test functions run in CI on every push.
4. **Score on cases you did not tune on.** The dispatcher's prompts were tuned on 38 cases; the score we quote comes from cases written afterwards and from real incidents.

---

## 7. Stats and charts

### Occupancy accuracy on hand-labelled frames

| Video | Labelled checks | Accuracy | Precision | Recall | Count error per frame |
|---|---|---|---|---|---|
| 🚁 Drone (235 slots, 11 frames) | 2,510 | **99.8 %** | 99.7 % | 100 % | +0.55 cars |
| 🏬 Commercial lot (135 slots, 8 frames) | 812 | **87.2 %** | 98.6 % | 81.7 % | −11.5 cars |

```mermaid
xychart-beta
    title "Commercial lot: accuracy by setup (%)"
    x-axis ["n-seg", "s-seg", "m-seg", "n-seg + tiles", "s-seg + tiles"]
    y-axis "Accuracy (%)" 75 --> 90
    bar [81.3, 83.3, 83.9, 87.2, 87.4]
```

```mermaid
xychart-beta
    title "Commercial lot: speed of first analysis (fps)"
    x-axis ["n-seg", "s-seg", "m-seg", "n-seg + tiles", "s-seg + tiles"]
    y-axis "fps" 0 --> 7
    bar [5.8, 5.7, 4.7, 2.1, 1.9]
```

> Reading the two charts together: a 3× bigger model buys +2.6 points; 4K tiles buy +5.9 points with the smallest model. Tiles cost speed on the **first** analysis only; replays run at the video's own fps.

```mermaid
xychart-beta
    title "Commercial lot (n-seg, no tiles): accuracy by distance (%)"
    x-axis ["far third", "middle third", "near third"]
    y-axis "Accuracy (%)" 50 --> 100
    bar [61.9, 92.4, 94.7]
```

```mermaid
pie showData
    title Why occupied slots were missed (commercial lot, before tiles)
    "No detection at all" : 92
    "Car detected, slot still missed" : 23
```

### Tracking: do parked cars keep one ID?

```mermaid
xychart-beta
    title "Parked cars keeping one ID (%)"
    x-axis ["Drone before", "Drone after", "Lot before", "Lot after"]
    y-axis "%" 70 --> 100
    bar [89.3, 99.4, 79.2, 83.3]
```

| Video | Parked cars | Kept one ID | IDs per car | ID switches / car / min |
|---|---|---|---|---|
| Drone, before ghost fix | 178 | 89.3 % | 1.85 | 6.5 |
| **Drone** | 178 | **99.4 %** | **1.01** | **0.02** |
| Commercial lot, before | 24 | 79.2 % | 1.92 | 23.4 |
| **Commercial lot** | 24 | **83.3 %** | **1.29** | **7.5** |

### Collisions: LightGBM vs the pixel rule (held-out range)

```mermaid
xychart-beta
    title "Recall on unseen speeds (car B > 5 m/s)"
    x-axis ["COLLISION LightGBM", "COLLISION rule", "NEAR_MISS LightGBM", "NEAR_MISS rule"]
    y-axis "Recall" 0 --> 1
    bar [0.76, 0.01, 0.55, 0.10]
```

### Noise removed from the dashboard

```mermaid
xychart-beta
    title "False incidents before and after each fix"
    x-axis ["Near misses (same depth)", "Incident log (0.5 s hold)", "Lane blocked (uploads)"]
    y-axis "Incidents" 0 --> 35
    bar [7, 26, 34]
    bar [0, 3, 1]
```

### Collision model: v1 vs v3 (per clip)

```mermaid
xychart-beta
    title "Simulated clips with an alert (held-out, %)"
    x-axis ["Normal clips (false alarm)", "Parked pairs (false alarm)", "Near miss + collision (caught)"]
    y-axis "%" 0 --> 100
    bar [62, 100, 98]
    bar [23, 7, 89]
```

First bar of each pair: v1. Second bar: v3. On the real commercial lot, ML-mode alerts fell from 215 to 65 (the rules raise 0).

### Geometric check of alerts

```mermaid
xychart-beta
    title "39 alerts from our videos (37 false, 2 real)"
    x-axis ["False alarms ruled out", "False alarms kept", "Real alerts kept"]
    y-axis "Alerts" 0 --> 30
    bar [26, 11, 2]
```

### The LLM dispatcher: decision right (rule + priority + action)

```mermaid
xychart-beta
    title "Dispatcher accuracy (%)"
    x-axis ["Round 0 (tuning)", "Round 2 (tuning)", "Final unseen cases", "Unseen + new consigne", "56 real incidents"]
    y-axis "%" 0 --> 100
    bar [63, 100, 100, 97, 98]
```

### The project in numbers

| Metric | Value |
|---|---|
| Python code | ~15,300 lines (`src/` 24 modules, `tools/` 19 scripts) |
| Tests | 146 test functions in 19 files, CI on Python 3.10 and 3.12 |
| Hand-labelled ground truth | 19 frames → 3,322 slot checks |
| Slot CNN training set | 120,000 PKLot crops |
| Collision training set (v3) | 18,498 simulated clips → 1.38 M feature rows |
| Ground homography (commercial lot) | 72 bay corners, mean error 0.09 m |
| LLM | `qwen3.5:4b` via Ollama, ~3.4–3.9 GB of GPU memory, free, local |
| Dispatcher evaluation | 38 tuning + 34 + 34 unseen cases + 56 real incidents, ~2.5 s per decision |
| GMC ground error | ~1–4 px (was up to 41 px) |
| Slots on the drone lot | 235 (auto) |
| Slots on the commercial lot | 135 (73 auto + 62 by hand) |
| New drone test clip (auto map) | 87 → 186 slots after the far-band estimate |

---

## 8. Simulation lab

Every output below was produced by running the project's own code. Run the *Try it* snippets from the repo root (`python -c "..."` or a scratch file).

### S1. Camera-type guess

`src/detection/camera_view.py → decide(sky, ratio, n_cars)`: sky at the top ≥ 20 % → angled; otherwise near cars ≥ 1.4× taller than far cars → angled; otherwise top-down.

| Input (sky share, perspective ratio, cars) | Output |
|---|---|
| 4 %, 1.15×, 60 cars (high drone) | `top_down` — "no sky, cars the same size across the image (1.1x)" |
| 83 %, 1.58×, 69 cars (commercial lot) | `oblique` — "sky at the top of the image (83%)" |
| 5 %, 1.62×, 30 cars (pole aimed down) | `oblique` — "near cars 1.6x taller than far ones" |
| 2 %, —, 3 cars | `top_down` — "no sky and only 3 cars seen at an angle…" |

<details><summary>Try it</summary>

```python
from src.detection.camera_view import decide
print(decide(0.83, 1.58, 69))   # ('oblique', 'sky at the top of the image (83%)')
```
</details>

### S2. Camera-motion compensation

A synthetic textured image; the camera pans **+4 px right, −2 px up** every frame. `CameraMotionCompensator.update()` should find the opposite shift.

| Frame | True camera shift | Estimated H translation (tx, ty) | `camera_dx` this frame |
|---|---|---|---|
| 0 | (0, 0) | (0.00, 0.00) | 0.00 |
| 1 | (4, −2) | (−4.13, 2.42) | −4.13 |
| 2 | (8, −4) | (−8.04, 4.12) | −3.91 |
| 3 | (12, −6) | (−12.45, 5.88) | −4.41 |

Then `transform_polygons()` moves slot `A1` from `(100,100)` to `(87,105)`: the slot follows the ground. Error stays under half a pixel because every frame is matched against the same keyframe.

<details><summary>Try it</summary>

```python
import numpy as np, cv2
from src.detection.motion_compensator import CameraMotionCompensator
img = cv2.cvtColor(cv2.GaussianBlur((np.random.default_rng(0).random((900,1500))*255).astype(np.uint8),(5,5),0), cv2.COLOR_GRAY2BGR)
g = CameraMotionCompensator()
for dx, dy in [(0,0),(4,-2),(8,-4),(12,-6)]:
    H = g.update(img[100+dy:820+dy, 100+dx:1380+dx].copy())
    print(round(float(H[0,2]),2), round(float(H[1,2]),2))
```
</details>

### S3. Ghost filter

`VehicleTracker.containment(inner, outer)` = share of `inner` inside `outer`. A track younger than 0.5 s with containment ≥ 0.6 in an established track is hidden.

| New box | Established car | Containment | Hidden? |
|---|---|---|---|
| roof `(110,105,150,135)` | `(100,100,200,150)` | **1.00** | ✅ yes, a ghost |
| neighbour `(180,100,260,150)` | `(100,100,200,150)` | **0.25** | ❌ no, a real car |

<details><summary>Try it</summary>

```python
from src.detection.tracker import VehicleTracker as V
print(V.containment((110,105,150,135),(100,100,200,150)), V.containment((180,100,260,150),(100,100,200,150)))
```
</details>

### S4. Footprint inside a slot

Slot = square `(100,100)–(200,200)`. `slot_footprint_overlap()` samples a 3×3 grid on the **lower ⅔** of the box (oblique) and counts the share inside the slot.

| Car box | Ground point `get_bottom_contact_point` | Share inside | Vote (≥ 0.30) |
|---|---|---|---|
| `(120,90,180,190)` centred | `(150,190)` | **1.00** | occupied |
| `(160,90,240,190)` half out | — | **0.67** | occupied |

### S5. Occupancy hysteresis

Votes per frame for one slot: 5 × empty, 30 × car, then a noisy `1,0,1,1,0,1`, then 30 × empty. Window 30, thresholds 0.8 / 0.2.

```mermaid
xychart-beta
    title "Slot state flips (window mean of votes)"
    x-axis "frame" [0, 5, 10, 15, 20, 24, 30, 35, 40, 45, 50, 55, 62, 70]
    y-axis "mean vote" 0 --> 1
    line [0, 0.17, 0.55, 0.69, 0.76, 0.8, 0.87, 1.0, 0.93, 0.77, 0.6, 0.43, 0.2, 0.0]
```

| Event | Frame | Window mean | New state |
|---|---|---|---|
| Car arrives at frame 5 | **24** (0.6 s later at 30 fps) | 0.80 | **OCCUPIED** |
| Noisy frames 35–40 | — | stays high | no flicker |
| Car leaves at frame 41 | **62** (0.7 s later) | 0.20 | **FREE** |

Note: the window starts empty, so a slot that has a car **from the very first frame** turns occupied immediately (one vote, mean 1.0). See S6.

### S6. The whole engine on a badly parked car

`SpatialEngine(configs/parking_slots.json)` (6 slots), 30 fps. **Car #7** stopped across slots 4 and 5; **car #3** parked inside slot 1.

| Frame | t (s) | Occupied | Bad-parking alert | Slot 1 dwell |
|---|---|---|---|---|
| 0 | 0.00 | 3 / 6 (slots 1, 4, 5) | — (just started) | 0.00 s, car #3 |
| 14 | 0.47 | 3 / 6 | — | 0.47 s |
| **15** | **0.50** | 3 / 6 | **car #7 on [4, 5], 0.50 s** | 0.50 s |
| 30 | 1.00 | 3 / 6 | car #7 on [4, 5], 1.00 s | 1.00 s |
| 60 | 2.00 | 3 / 6 | car #7 on [4, 5], 2.00 s | 2.00 s |

Both bays count as full from frame 0; the alert fires exactly at the 0.5 s hold.

<details><summary>Try it</summary>

```python
from src.analytics.spatial_engine import SpatialEngine
e = SpatialEngine(config_path="configs/parking_slots.json", fps=30)
cars = [{"id": 7, "bbox": (207, 450, 333, 610), "conf": .9, "cls_name": "car"},
        {"id": 3, "bbox": (130, 110, 250, 270), "conf": .9, "cls_name": "car"}]
for f in range(31):
    out = e.update(cars, current_time=f / 30)
print(out["occupied_count"], out["line_straddle_alerts"][0]["slot_ids"])
```
</details>

### S7. Asphalt classifier

`AsphaltClassifier.predict()` maps the off-asphalt share `s` of a bay to p(occupied) linearly between `lo = 0.2` and `hi = 0.5`.

| Off-asphalt share | 0.05 | 0.20 | 0.30 | 0.35 | 0.50 | 0.80 |
|---|---|---|---|---|---|---|
| p(occupied) | 0.00 | 0.00 | 0.33 | 0.50 | 1.00 | 1.00 |

In `either` mode the vote is `max(car detected, p)`, then hysteresis smooths it.

### S8. Swept-box time-to-contact

`SpatialEngine.time_to_overlap(b1, v1, b2, v2, horizon=1.0, margin=2)`. Car 1 `(0,0,40,20)` moves right at 100 px/s; car 2 is still.

| Car 2 | Result | Why |
|---|---|---|
| `(120,0,160,20)` same lane | **0.76 s** | gap 80 px − 2×2 px margin = 76 px at 100 px/s |
| `(120,60,160,80)` other lane | `None` | paths never meet |
| `(400,0,440,20)` far ahead | `None` | contact after the 1 s horizon |

### S9. Time-to-collision of two discs

`trajectory_features.time_to_collision(p_rel, v_rel, r=1.2)`: solve ‖p + v t‖ = 2r. Capped at 10 s.

| Relative position (m) | Relative velocity (m/s) | TTC |
|---|---|---|
| (10, 0) | (−4, 0) head-on | **1.90 s** = (10 − 2.4) / 4 |
| (10, 0) | (−1, 0) slow | 7.60 s |
| (10, 3) | (−4, 0) offset 3 m > 2.4 m | 10 (never) |
| (10, 0) | (+4, 0) moving apart | 10 (never) |
| (10, 0) | (0, 0) | 10 (never) |

### S10. Collision model: features and LightGBM

Car A reverses out of a bay at 0.8 m/s; car B drives the aisle at 5 m/s and brakes at 4 m/s². `pair_features()` after 1 s:

| d | v_close | ttc | heading_rel | speed A | speed B | decel B | reversing A |
|---|---|---|---|---|---|---|---|
| 1.73 m | 3.14 m/s | **0.58 s** | 1.57 rad (90°) | 0.8 | 3.2 | 4.0 | 0 (a box has no front: heading = direction of travel) |

LightGBM on this scene: v1 → [0.01, 0.07, **0.92**], v3 (`models/collision_lgbm.txt`) → [0.02, 0.06, **0.92**]. Both call it a COLLISION. ✅

The real test is a whole clip, replayed through `CollisionModel` as the app does: positions with 15 cm of tracking jitter, 3-frame hysteresis, keeping the worst alert. The table shows the alert each model raised and the peak p(collision):

| Clip (3 s, 25 fps) | v1 (first model) | v3 (current) |
|---|---|---|
| Two parked cars side by side, 2.5 m | NEAR_MISS 0.50 ❌ | none 0.02 ✅ |
| **Two parked cars 4 m apart** | COLLISION 0.90 ❌ | NEAR_MISS 0.39 ⚠️ |
| Two parked cars 5 m apart | COLLISION 0.94 ❌ | COLLISION 0.88 ❌ |
| Parked facing each other across the aisle | COLLISION 0.92 ❌ | none ✅ |
| Parked across the aisle, 3 m along | COLLISION 0.95 ❌ | none ✅ |
| A car drives past a parked one | COLLISION 0.95 ❌ | NEAR_MISS 0.75 ⚠️ |
| A car drives straight into a parked one | COLLISION ✅ | COLLISION ✅ |
| Reversing into a passing car | COLLISION ✅ | COLLISION ✅ |

On 1,500 held-out simulated clips (v1 → v3, v3's alert thresholds tuned on a separate half):

| | v1 | v3 |
|---|---|---|
| Normal clips with a false alarm | 62 % | **23 %** |
| Parked pairs with a false alarm | 110 / 110 | **8 / 108** |
| Near misses + collisions caught | 98 % | 89 % |
| Collisions caught | 88 % | 84 % |

> 🔎 **What was wrong, and what v3 changed.** Three things, all in the features, none in LightGBM itself:
> 1. **Speed came from two frames.** 15 cm of jitter between two frames 40 ms apart reads as ~5 m/s, so a parked car looked like a moving one and the model leaned on distance alone. Velocity is now a least-squares fit over the last 0.5 s (`TrackHistory.velocity`), and braking compares the two halves of the window.
> 2. **Heading was the simulator's truth in training, but guessed from noisy motion at runtime.** Both now use `TrackHistory.push_position()`: the heading is the smoothed direction of travel, held while the car is slower than 0.5 m/s.
> 3. **Training never showed two still cars at 3–8 m.** The simulator's `parked_pair` scene (20 % of clips) now spaces them anywhere from 2.4 to 8 m, in a row or across the aisle. Frames after an event are labelled NORMAL (see `LABEL_AFTER_S`).
>
> On real video in ML mode: r1 (commercial lot, calibrated) 215 → 65 alerts, where the rules raise 0. j1 (CCTV crash) 504 → 12 alerts, and the real crash is typed **COLLISION** (p 0.93), which the rules never did. Two other j1 alerts are also typed COLLISION and are false.
>
> Still not solved: with jitter, two still cars 5 m apart can occasionally look like a slow approach, and drive-pasts at 1–2 m still raise near misses. This is why rule mode stays the default.

<details><summary>Try it</summary>

```python
import lightgbm as lgb, json, numpy as np
m = lgb.Booster(model_file="models/collision_lgbm.txt")
names = json.load(open("models/collision_lgbm.json"))["feature_names"]
parked = dict(d=4, v_close=0, ttc=10, ttc_min_1s=10, heading_rel=0, speed_a=0, speed_b=0, decel_a=0,
              decel_b=0, reversing_a=0, reversing_b=0, in_aisle_a=1, in_aisle_b=1)
print(m.predict(np.array([[parked[n] for n in names]])))
```
</details>

### S11. Incident log

Frames fed to `IncidentLog.update(rec, t)`:

| t (s) | Frame record |
|---|---|
| 10.0 | car #7 across slots 4, 5 (already held 0.5 s) |
| 10.5 | same, held 1.0 s |
| 11.0 | nothing (a blink) |
| 11.4 | car #7 again, held 1.9 s |
| 12.0 | NEAR_MISS cars #12 ↔ #3 |
| 14.0 | nothing |

Resulting board (`rows()`, newest first):

| # | Start | End | Duration | Type | Vehicles | Slots | Status |
|---|---|---|---|---|---|---|---|
| 2 | 00:12.0 | 00:12.0 | 0.0 s | ⚡ Risque d'accrochage | Car #3 ↔ Car #12 | — | ✅ Terminé |
| 1 | **00:09.5** | 00:11.4 | 1.9 s | ⛔ Mauvais stationnement | Car #7 | Slot 04, Slot 05 | ✅ Terminé |

The blink at 11.0 s did **not** open a second incident (gap < 1 s), and incident 1 starts at **9.5 s** (when the car stopped), not 10.0 s (when the alert fired). `fmt_clock(75.25)` → `01:15.2`, `fmt_clock(3725)` → `1:02:05`.

### S12. Evaluation metrics

`metrics.binary_metrics(truth, pred)` with truth `[1,1,1,0,0,1,0,1]`, pred `[1,1,0,0,0,1,1,1]`:
→ TP 4, TN 2, FP 1, FN 1 → **accuracy 0.75, precision 0.80, recall 0.80, F1 0.80**.

`count_errors([10,12], [9,12])` → MAE 0.5, max 1, bias −0.5 (under-counting).

### S13. Geometric check of an alert

`alert_geometry.assess(track, "oblique")`. Car A is parked; boxes are 60 px wide, sampled every 0.125 s from −1.0 s to +0.5 s around the alert:

| Scene | Verdict | Miss distance | Relative speed | Reason (stored, French) |
|---|---|---|---|---|
| B drives past A, 90 px (1.5 widths) to the side | `false_alarm` | 1.50 widths | 2.00 widths/s | trajectoire de passage : écart prévu 1.5 largeur(s) |
| B drives straight at A | **`keep`** | 0.00 | 1.67 | trajectoire vers l'autre véhicule : écart prévu 0.0 |
| Both parked, 3 px jitter | `false_alarm` | — | 0.03 | les deux véhicules ne bougent pas l'un par rapport à l'autre |
| Camera pans 80 px/s, both parked | `false_alarm` | — | **0.00** | (the pan cancels out) |
| B passes **5 px** from A on screen, pixels only | **`keep`** ❌ | 0.08 | — | looks like contact |
| Same pass, with ground positions (2.7 m apart) | `false_alarm` ✅ | 1.50 | — | trajectoire de passage |

> 🔎 **What this simulation reveals.** Relative motion separates "passing" from "heading for contact" with no model, and a panning drone does not fool it. The last two rows show its limit on an oblique camera: in pixels, a car passing behind a parked one looks like contact. Ground positions from the homography fix it.

<details><summary>Try it</summary>

```python
import numpy as np
from src.collision.alert_geometry import assess
box = lambda x, y, w=60, h=30: [x - w/2, y - h, x + w/2, y]
ts = np.arange(-1.0, 0.51, 0.125)
A = [[t, *box(300, 200)] for t in ts]
print(assess({"A": A, "B": [[t, *box(300 + 120*t, 290)] for t in ts]}))   # passing
print(assess({"A": A, "B": [[t, *box(370 - 100*t, 200)] for t in ts]}))   # heading for A
```
</details>

### S14. Ground homography: pixels to metres

`python tools/mapping/calibrate_ground.py --config configs/commercial_parking_zones.json` fits the image → metres homography on the corners of bays A1–A9 / B1–B9:

```
72 corners: mean error 0.09 m, max 0.92 m
fit on row A, predict row B: mean 0.11 m, max 0.39 m
fit on row B, predict row A: mean 0.14 m, max 1.22 m
```

The same 60 px gap on screen, mapped to the ground with the stored matrix:

| Where in the frame | 60 px is |
|---|---|
| Near the camera (y = 650) | **1.27 m** |
| Middle of the lot (y = 420) | 2.21 m |
| Back of the lot (y = 250) | **4.86 m** |

> 🔎 **What this simulation reveals.** One pixel threshold cannot fit the whole frame: 60 px is a near miss in front and two car lengths at the back. That is why the old pixel rule needed a "same depth" gate, and why at the back the engine only trusts metres when 1 px is 20 cm or less.

<details><summary>Try it</summary>

```python
import json, numpy as np, cv2
H = np.array(json.load(open("configs/commercial_parking_zones.json"))["ground_homography"]["image_to_metres"])
m = lambda p: cv2.perspectiveTransform(np.array([[p]], np.float32), H)[0, 0]
print(np.linalg.norm(m((600, 650)) - m((660, 650))), np.linalg.norm(m((600, 250)) - m((660, 250))))
```
</details>

### S15. The AI dispatcher deciding one incident

A blocked lane (`OBSTRUCTION`) of **75 s**, sent to `llm_decision.ask_model(facts, policy, consigne)` with the shipped rulebook. These are real answers from `qwen3.5:4b` at temperature 0:

| Situation | `comparaison` (written first) | `test_recidive` | Decision | Time |
|---|---|---|---|---|
| First incident of this car | durée 75 s : 30 ≤ 75 < 120 | autres incidents : 0 ; 0 < 2 | **R7 · 🟡 P3 · avertissement** | 2–3 s (15.6 s cold start) |
| Same car, 3 earlier incidents | durée 75 s : 30 ≤ 75 < 120 | autres incidents : 3 ; 3 ≥ 2 | **R7 · 🟠 P2 · avertissement** (repeat offence) | 2.8 s |
| Consigne « livraisons : voie bloquée < 10 min classée sans suite » | 75 secondes … 75 < 600 : condition remplie | sans objet | **CONSIGNE · ⚪ P4 · classer sans suite** | 1.8 s |

Justification stored for the first case: *« L'obstruction dure 75 secondes, ce qui correspond à la règle R7 (entre 30 et 120 secondes). Le véhicule n'est pas en récidive car il n'y a aucun autre incident antérieur. »*

Then the application's checks (`apply_guardrail`), which run on every decision. The outcome each rule prescribes is read from the rulebook text: `rule_outcomes(policy)["R7"]` → `{'base': ('P3', 'avertissement'), 'recidive': ('P2', 'avertissement')}`.

| Model wrote | After the checks | Note stored |
|---|---|---|
| R4 · recidive · P2 · avertissement | R4 · ⚪ P4 · classer sans suite | décision ramenée à celle de la règle R4 (le modèle avait écrit P2 · avertissement) |
| COLLISION, CONSIGNE · P4 · classer sans suite | P4 · **surveiller** | une collision n'est jamais classée sans suite |

> 🔎 **What this simulation reveals.** The model's job is the judgement: which rule, whether the repeat offence counts, whether today's instruction applies. It shows its working before it commits. The first row of the second table is the most common real error: on drone footage the same car appears in many near misses, and the model escalated them although near-miss rules have no repeat-offence line. The check corrects that from the rulebook text, so a wrong copy cannot reach the operator.

<details><summary>Try it (needs Ollama running)</summary>

```python
from src.llm.llm_decision import ask_model, apply_guardrail, DEFAULT_POLICY
policy = DEFAULT_POLICY.read_text(encoding="utf-8")
facts = {"incident": "OBSTRUCTION", "duree_s": 75.0, "vehicules": [58], "places": [],
         "autres_incidents_du_vehicule": 3, "occupation_pct": 64}
d = ask_model(facts, policy).model_dump()
print(d, apply_guardrail("OBSTRUCTION", d, policy))
```
</details>

### End to end: one frame through `FramePipeline.process()`

```mermaid
sequenceDiagram
    autonumber
    participant R as FrameReader
    participant P as FramePipeline
    participant G as GMC (worker thread)
    participant T as VehicleTracker (GPU)
    participant A as SlotAnchor
    participant S as SpatialEngine
    participant V as ParkingVisualizer
    R->>P: 720p frame (+ 4K original)
    par CPU
        P->>G: update(frame, last boxes)
        G-->>P: H frame0→now
    and GPU
        P->>T: track(frame, full_frame)
        T-->>P: [{id, bbox, conf, cls_name, mask}]
    end
    P->>A: refine H on parked cars
    A-->>P: C·H
    P->>S: set_dynamic_slots(warped) then update(tracks, t, ground_H)
    S-->>P: analytics dict
    P->>V: render(frame, analytics, tracks)
    V-->>P: annotated frame + HUD
```

---

## 9. Function reference (every function)

Grouped by file. ▶ marks functions with a simulation above.

### Core package `src/`

<details>
<summary><b><code>tracker.py</code></b> — detection + ByteTrack + ghost filter + 4K tiles</summary>

| Function | What it does |
|---|---|
| `mask_polygons(masks)` | Turns YOLO masks into polygons on the GPU, without copying the full mask stack to the CPU |
| `VehicleTracker.__init__(...)` | Stores model name, thresholds, `aerial`, `fps`, `imgsz`, `far_band`, tile size |
| `_load_aerial()` | Builds the `AerialVehicleDetector` and a standalone `BYTETracker` |
| `_track_aerial(frame)` | Aerial path: detect → BYTETracker → track dicts |
| `load_model()` | Lazy-loads YOLO and resolves vehicle classes |
| `vehicle_classes(names)` | Class ids whose name is a road vehicle (all classes for a custom model without one) |
| `_load_tiled()` | Prepares the detect model + tracker used when a far band is set |
| `_result_arrays(r, offset, scale)` | Boxes, scores, classes, masks of one result mapped to pipeline pixels |
| `far_tiles(full_shape)` | Top-left corners of the native-resolution tiles covering the far band |
| `_detect_far(full, scale, common)` | Runs the model on those tiles, returns small cars in pipeline pixels |
| `new_far_detections(tb, fb)` | Keeps tile boxes the full-frame pass did not already find |
| `estimate_far_band(frame, full, ...)` | Picks the far band for a new camera: rows where 4K tiles find cars the 720p pass misses |
| `_track_tiled(frame, full)` | Full pass + tile pass merged, one ByteTrack for everything |
| ▶ `containment(inner, outer)` | Share of box `inner` inside box `outer` ([S3](#s3-ghost-filter)) |
| ▶ `_drop_ghosts(tracks)` | Hides tracks < 0.5 s old sitting ≥ 60 % inside an established one |
| `track(frame, full_frame)` | Public entry: raw tracks minus ghosts |
| `_track_raw(frame, full_frame)` | Picks the aerial / tiled / plain YOLO path and returns `{id, bbox, conf, cls_name, mask}` |

</details>

<details>
<summary><b><code>aerial_detector.py</code></b> — small top-down cars</summary>

| Function | What it does |
|---|---|
| `AerialVehicleDetector.__init__(...)` | Loads weights; aerial-trained if the label map has no `cell phone` |
| `_tiles(H, W)` | Overlapping square tile grid covering the frame |
| `__call__(frame)` | Full-frame (aerial weights) or tiled (COCO) inference, NMS-merged → boxes, scores |
| `_size_filter(b, s, W)` | Drops boxes too small or too large to be a car |

</details>

<details>
<summary><b><code>motion_compensator.py</code></b> — keyframe GMC</summary>

| Function | What it does |
|---|---|
| `CameraMotionCompensator.__init__(max_features, proc_width)` | ORB detector working on a 640 px copy |
| `_match_homography(kp_a, des_a, kp_b, des_b)` | Hamming matching, top 200, RANSAC 3 px, needs ≥ 25 inliers, else `None` |
| `_ground_mask(shape, boxes, s)` | Feature mask around vehicle boxes (ground plane only) |
| ▶ `update(frame, ground_boxes)` | Homography frame 0 → now against the keyframe; re-anchors when lost ([S2](#s2-camera-motion-compensation)) |
| `get_active_zone_info()` | Zone name and pan offset for the HUD |
| `transform_polygons(slots, w, h, H)` | Warps slot polygons; marks those out of view `is_visible=False` |

</details>

<details>
<summary><b><code>slot_anchor.py</code></b> — keep auto maps on the parked cars</summary>

| Function | What it does |
|---|---|
| `ground_point(bbox)` | Centre of the ground band of an angled car |
| `SlotAnchor.__init__(...)` | Anchor points, RANSAC and sanity limits |
| `update(H, tracked, frame_size)` | Matches predicted anchors to detected cars, fits an affine correction `C`, returns `C·H` |
| `_sane(D, frame_size)` | Rejects a correction that moves any frame corner too far |
| `anchor_slots_of(slots, prefix)` | The slots built from parked cars (`Slot_P*`) |
| `maybe_anchor(slots, enabled)` | Builds a `SlotAnchor` only if enabled and the map has anchors |

</details>

<details>
<summary><b><code>spatial_engine.py</code></b> — the analytics brain</summary>

| Function | What it does |
|---|---|
| `SpatialEngine.__init__(...)` | Loads the map, sets thresholds (hysteresis 30, 0.8/0.2, obstruction 2.5 s, 75/120 px), modes, scale |
| `_load_config()` | Reads either config shape: flat list or `{slots, lane_zones, no_slot_zones, px_per_metre}` |
| `set_dynamic_lane_zones(zones)` | Receives GMC-warped lane zones |
| `set_dynamic_slots(slots)` | Receives GMC-warped slots, keeps per-slot history |
| ▶ `get_bottom_contact_point(bbox)` | Bottom centre of a box ≈ where the car touches the ground ([S4](#s4-footprint-inside-a-slot)) |
| `is_point_in_slot(point, polygon)` | Point-in-polygon test |
| `get_footprint_samples(bbox)` | 3×3 grid on the lower ⅔ (oblique footprint) |
| `get_topdown_samples(bbox)` | 3×3 grid on the inner 60 % (top-down footprint) |
| ▶ `slot_footprint_overlap(bbox, polygon)` | Share of footprint samples inside a slot |
| `slot_mask_overlap(mask, polygon, ground_band)` | Same with the real segmentation mask |
| `vehicle_raster(mask, ground_band)` | Rasterises a car mask once, reused for every nearby slot |
| `raster_slot_overlap(raster, polygon)` | Share of that raster inside a slot |
| ▶ `time_to_overlap(b1, v1, b2, v2, horizon, margin)` | First time two moving boxes touch, or `None` ([S8](#s8-swept-box-time-to-contact)) |
| `compute_bbox_overlap(boxA, boxB)` | IoU-style overlap of two boxes |
| ▶ `update(tracks, t, camera_dx, camera_dy, frame, ground_H)` | One frame of analytics: ownership, straddle, hysteresis, dwell, speeds, obstruction, collisions, counts ([S5](#s5-occupancy-hysteresis), [S6](#s6-the-whole-engine-on-a-badly-parked-car)) |

</details>

<details>
<summary><b><code>slot_classifier.py</code> · <code>slot_appearance.py</code></b> — learned and training-free bay states</summary>

| Function | What it does |
|---|---|
| `SlotClassifier.__init__(weights, device, every_n_frames, imgsz)` | Loads the 2-class YOLO classifier, finds the `occupied` index |
| `_rectify(frame, polygon)` | Perspective-warps a 4-corner bay into an upright crop |
| `predict(frame, slots)` | Batched p(occupied) per slot, refreshed every 3 frames |
| `AsphaltClassifier.__init__(...)` | Shrink factor, colour distance, `lo`/`hi` mapping |
| `_inner_pixels(lab, polygon)` | CIELAB pixels of the inner part of a bay |
| `scores(frame, slots)` | Asphalt reference from the most uniform bays; share of off-asphalt pixels per bay |
| ▶ `predict(frame, slots)` | Maps those shares to p(occupied) ([S7](#s7-asphalt-classifier)) |

</details>

<details>
<summary><b><code>trajectory_features.py</code> · <code>collision_model.py</code></b> — ML collisions</summary>

| Function | What it does |
|---|---|
| `TrackSample` | One car state: `t, x, y, heading` in metres |
| `TrackHistory.push(sample, window_s)` | Adds a sample, keeps the last ~1 s |
| `push_position(t, x, y)` | Adds a position whose heading is unknown (a box): heading = smoothed direction of travel, held below 0.5 m/s. Used by training **and** runtime |
| `latest` | Most recent sample |
| `velocity()` / `speed()` | Least-squares velocity over the last 0.5 s (m/s) and its norm |
| `max_decel_last(window_s)` | Speed drop between the two halves of the last 0.5 s, per second |
| `is_reversing()` | Velocity opposite to heading |
| ▶ `time_to_collision(p_rel, v_rel, r)` | Closed-form TTC of two discs, capped at 10 s ([S9](#s9-time-to-collision-of-two-discs)) |
| ▶ `pair_features(hist_a, hist_b, fps, aisle)` | The 13 features ([S10](#s10-collision-model-features-and-lightgbm)) |
| `FEATURE_NAMES` | Feature order shared by training and runtime |
| `CollisionModel.__init__(path, scale, hysteresis_frames)` | Loads the booster + thresholds from the `.json` |
| `_get_history(track_id)` | History per track, created on demand |
| `update_track(track_id, bbox, t)` | Pushes the bottom-centre in metres, updates heading |
| `predict(pairs, fps, t)` | Probabilities per pair, alert after 3 frames in a row |

</details>

<details>
<summary><b><code>camera_view.py</code></b> — oblique or top-down?</summary>

| Function | What it does |
|---|---|
| `sky_fraction(frame, top)` | Share of smooth, bright-or-blue pixels in the top 15 % |
| `perspective_ratio(boxes)` | Median height of lower-half cars / upper-half cars |
| ▶ `decide(sky, ratio, n_cars)` | View + human-readable reason ([S1](#s1-camera-type-guess)) |
| `guess_view(frame, model, conf)` | Runs YOLO once and decides |
| `guess_view_of_video(path)` | Reads the first frame and calls `guess_view` |

</details>

<details>
<summary><b><code>pipeline.py</code> · <code>video_io.py</code> · <code>model_cache.py</code> · <code>replay_cache.py</code></b> — plumbing and speed</summary>

| Function | What it does |
|---|---|
| `FramePipeline.__init__(engine, tracker, visualizer, ...)` | Wires GMC, anchor, tracker, engine, visualizer; starts the GMC worker |
| `process(frame, t, fps_display, full_frame)` | One frame end to end (see the sequence above) |
| `band_in_view(band, H, h, w)` | Where the frame-0 far band is now (tiles follow the camera) |
| `close()` | Stops the worker thread |
| `fit_pipeline(frame)` | Resizes frames wider than 1280 px to 1280×720 |
| `read_frame_at(path, index)` | One frame of a video, pipeline size |
| `FrameReader.__init__(path, prefetch, keep_full)` | Background decode + resize, optional 4K original |
| `isOpened()` / `read()` / `release()` / `__enter__` / `__exit__` | `cv2.VideoCapture`-like API |
| `_put(item)` / `_run()` | Queue writer and worker loop |
| `get_yolo(path, role)` | One loaded model per (path, role); resets tracker state |
| `_warmup(specs)` / `start_warmup(specs)` | Loads default models + one dummy inference in the background |
| `warmup_ready()` / `wait_warmup(timeout)` | Check / wait for the warm-up |
| `_file_sig(path)` / `_code_fingerprint()` | Size+mtime of a file; hash of `src/` code |
| `make_key(video, config, model, extra_files)` | Replay key: changes when the video, map, weights, settings or code change |
| `ui_record(analytics)` | Compact JSON-safe numbers per frame |
| `ReplayWriter.__init__` / `add` / `commit` / `abort` | Records to a temp folder, publishes atomically, or discards |
| `Replay.__init__` / `frame(i)` / `close()` | Reads a recording |
| `load(key)` / `prune(keep)` | Opens a recording; keeps the 12 most recent |

</details>

<details>
<summary><b><code>visualizer.py</code> · <code>calibrate.py</code> · <code>incident_log.py</code> · <code>metrics.py</code> · <code>presets.py</code></b></summary>

| Function | What it does |
|---|---|
| `_centroid(polygon)` | Fast integer centroid for labels |
| `ParkingVisualizer.__init__(slots)` / `set_dynamic_slots(slots)` | Holds the slots to draw |
| `render(frame, analytics, tracks, zone_info, fps)` | Slots green/red, boxes + IDs, ground dots, HUD, pulsing alert rings |
| `ParkingCalibrator.__init__(source, output, ref_metres)` | Opens a video (or a synthetic lot) for clicking slots |
| `_load_existing_slots()` / `_create_synthetic_parking_frame()` / `load_frame()` | Loading helpers |
| `mouse_callback(...)` / `draw_hud(img)` / `save_to_json()` / `run()` | Click 4 corners per bay, see progress, save JSON (+ px/m) |
| ▶ `fmt_clock(t)` | Seconds → `mm:ss.s` ([S11](#s11-incident-log)) |
| `IncidentLog.__init__(gap_s)` | Empty log, 1 s merge gap |
| `_current(rec)` | Incidents present in one frame, keyed by type + cars |
| ▶ `update(rec, t)` | Opens, extends, pauses or closes incidents |
| `counts()` / `active_count()` / `rows(limit)` | Totals per type, number active, table rows newest first |
| ▶ `binary_metrics(y_true, y_pred)` | TP/TN/FP/FN, accuracy, precision, recall, F1 ([S12](#s12-evaluation-metrics)) |
| `count_errors(gt, pred)` | MAE / max / bias of occupied counts |
| `iou_matrix(a, b)` | Pairwise IoU |
| `mot_metrics(gt, pred, iou, frames)` | MOTA, IDF1, ID switches, FP, FN |
| `read_mot(path, scale)` / `write_mot(path, tracks, scale)` | MOTChallenge file I/O (CVAT) |
| `VIDEO_PRESETS`, `DEFAULT_MODEL`, `DEFAULT_CONF` | Per-video settings shared by the app and the eval tools |

</details>

<details>
<summary><b><code>alert_geometry.py</code></b> — geometric check of collision / near-miss alerts (no model)</summary>

| Function | What it does |
|---|---|
| `_points(boxes, view)` | Ground point of each box: bottom-centre (oblique) or centre (top-down) |
| `features(track, view)` | Relative-motion features from the two cars' boxes; uses metres when the track has ground positions |
| `_features_ground(track)` | Same from `GA` / `GB` positions in metres, unit = 1.8 m car width |
| `_relative_motion(t, p, ...)` | Least-squares relative velocity, distance now, miss distance, time of closest approach |
| ▶ `assess(track, view)` | `false_alarm` (still, or passing > 0.8 widths apart) / `keep` / `unknown`, with a French reason ([S13](#s13-geometric-check-of-an-alert)) |

</details>

<details>
<summary><b><code>event_log.py</code></b> — SQLite history of every analysis (runs + events)</summary>

| Function | What it does |
|---|---|
| `EventLog.__init__(db_path, keyframe_dir)` | Opens / creates `data/events.db` (WAL); adds the decision columns to older databases |
| `connect_readonly()` | Read-only connection, used for the LLM's SQL |
| `start_run(source, kind, ...)` / `end_run(run_id, n_frames, complete)` | One row per analysis; a re-analysed video replaces its old run |
| `run_for_key(run_key)` / `runs(limit)` | Finished run of a replay key; latest runs with their incident counts |
| `log_event(run_id, type, t_start, ...)` | Adds one event (ENTRY, PARKED, LEFT, DWELL_EXCEEDED, STRADDLE, OBSTRUCTION, NEAR_MISS, COLLISION) |
| `update_event(event_id, **fields)` | Sets allowed columns only (end time, keyframes, `llm_*`, `decision_*`) |
| `set_verdict(...)` | Stores the G1 image-check verdict |
| `event(id)` / `events(run_id, types)` / `verdicts(ids)` | Reads events; `verdicts` is the cheap read the live board uses |
| `keyframe_paths(id)` / `strip_path(id)` / `save_keyframes(id, jpegs, strip)` | The 5 JPEG keyframes and the strip of an alert |

</details>

<details>
<summary><b><code>event_recorder.py</code></b> — turns the dashboard's frames into logged events</summary>

| Function | What it does |
|---|---|
| `badge(row, llm_on)` | "Vérification" text: geometric check, plus the AI verdict if any |
| `crop_box(boxes, w, h, ...)` / `render_keyframes(frames, cars, t_alert)` | Crop around the two cars; 5 labelled keyframes + one strip |
| `EventRecorder.__init__(log, run_id, incidents, slots, review, view, decide)` | `review` = queue G1, `decide` = queue the dispatcher |
| `update(t, rec, frame, tracks)` | Logs slot changes and incidents, keeps ~1.2 s of frames, saves keyframes and the cars' track 0.5 s after an alert, asks for a decision when an incident ends. Never raises |
| `finish(complete)` | Saves pending keyframes, closes incidents, decides those still open |
| `badge(inc)` / `decision_badge(inc)` / `refresh_verdicts()` | Board columns, refreshed about once a second |
| `RunViewer` (`badge`, `decision_badge`, `refresh_verdicts`) | Same columns when a cached video is replayed |

</details>

<details>
<summary><b><code>llm_reviewer.py</code></b> — local LLM: image check (G1), reports (G2), questions (G3), background worker</summary>

| Function | What it does |
|---|---|
| `client()` / `status()` / `is_available()` | Ollama client; "is the model there?" cached for 60 s |
| `alert_payload(ev)` | The facts sent about one alert (type, cars, measurements, geometric check) |
| `review_event(log, id)` | G1: keyframe strip + facts → verdict (experimental, off by default) |
| `write_report(log, id)` | G2: French incident report in Markdown |
| `validate_sql(sql)` / `run_readonly(log, sql)` | One SELECT on `runs` / `events` only, read-only connection, 2 s timeout |
| `ask_history(log, question)` | G3: question → SQL (checked) → rows → French answer, one retry after a refused query |
| `ReviewWorker` (`submit`, `submit_decision`, `unload`) / `get_worker(log)` | One background thread for every LLM job (the GPU is shared with YOLO); frees the GPU after a run |

</details>

<details>
<summary><b><code>llm_decision.py</code></b> — G4, the AI dispatcher (the LLM decides)</summary>

| Function | What it does |
|---|---|
| `load_policy` / `save_policy` / `reset_policy` | The rulebook: the operator's copy in `data/`, else `prompts/parking_policy.md` |
| `load_consigne` / `save_consigne` | Today's instruction (passes before the rulebook) |
| `rule_ids(policy, consigne)` | Rules the text defines (`**R1 ·` …) + AUTRE (+ CONSIGNE) |
| ▶ `rule_outcomes(policy)` | Priority / action each rule prescribes, and its repeat-offence line, read from the text |
| `decision_schema(policy, consigne)` | JSON format forced on the model: reasoning fields first, then the rule (only rules that exist) |
| `decision_facts(log, ev)` | Facts measured by the app: type, duration, geometric check, occupancy, earlier incidents of the car |
| `check_consigne(facts, consigne)` | Separate call: does today's instruction cover this incident? |
| ▶ `ask_model(facts, policy, consigne)` | The model's decision ([S15](#s15-the-ai-dispatcher-deciding-one-incident)) |
| ▶ `apply_guardrail(incident, decision, policy)` | Outcome must match the cited rule; a collision is never closed |
| `decide_event(log, id)` | Facts → model → checks → stored in `decision_*`; failures stored, never raised |
| `override(log, id, priority, action, reason)` | Operator's decision (`decision_by = 'operateur'`) |
| `decision_badge(row)` | "🟠 P2 · envoyer un agent" (+ 👤 when overridden) |

</details>

### Entry points

<details>
<summary><b><code>app.py</code></b> — Streamlit dashboard "Parking Watch"</summary>

| Function | What it does |
|---|---|
| `draw_sim_background(w, h)` | Draws the simulated lot for scenarios |
| `episode_frame(ep_id)` / `_thumb_sig` / `episode_image(ep_id, width)` | First frame of an episode → cached thumbnail URL |
| `select_episode` / `start_playing` / `stop_playing` | Session-state callbacks |
| `render_card(ep)` / `render_browse(ep)` | Episode gallery |
| `render_upload_controls()` | Upload a video, choose camera (Auto) and slot layout (Auto) |
| `render_webcam_controls()` | Local webcam or RTSP/HTTP URL |
| `render_player(ep)` | Player page: video, counters, settings popover |
| `encode_jpeg(bgr)` | Frame → JPEG bytes |
| `PlayerUI.__init__` / `show` / `_board` / `alert_bar` / `_panel` / `_alert` | Pushes frames every time; metrics and slot table ~2×/s; one-line alert bar; incident board |
| `effective_occupancy_mode()` | Uploads in rules mode → `either` (car detected or not asphalt) |
| `build_engine()` | Builds `SpatialEngine` with the chosen classifier and collision model, same px/m scale |
| `wait_for_models()` | Waits for GPU warm-up |
| `run_simulation()` | Plays one of the 4 scenarios |
| `run_live()` | Webcam / stream loop |
| `run_video(path)` | Replays if cached, else analyses and records |
| `play_replay(replay, key)` | Streams a recording at the clip's fps, dropping frames if needed |
| `analyse_and_record(path, key, model, imgsz)` | The real pipeline loop + `ReplayWriter` |
| `ensure_auto_slots(path, view)` | Builds (once) and caches the slot map of an uploaded video |
| `upload_settings(view, cfg)` | Tracker/engine settings for an upload, like a preset |
| `detect_view(path)` | Cached camera-type guess + toast |
| `run_dashboard()` | Top-level dispatcher: upload set-up, then scenario / live / video |
| `attach_recorder(ui, engine, source, kind, ...)` | Starts a logged run; wires G1 review and the dispatcher's decisions to the background worker |
| `render_assistant()` | 🤖 Assistant IA: tabs ⚖️ Décisions, Incidents, 📜 Règlement, Questions |
| `render_decisions(run, events, ready)` | Decision queue by priority, one decision's details, (Re)décider, operator override |
| `render_policy_editor()` | Edit / save / reset the rulebook and the consigne du jour |
| `render_alert_detail(alerts, ready)` | Keyframe strip, geometric check, 🔍 Vérifier, 📝 Rédiger le rapport |
| `render_history_qa(ready)` | Question box; shows the SQL and rows under the answer |

</details>

<details>
<summary><b><code>main.py</code></b> — command line</summary>

| Function | What it does |
|---|---|
| `run_scenario_1_proper_parking(engine, vis)` | Car parks cleanly in slot 1; dwell timer starts |
| `run_scenario_2_line_straddling(engine, vis)` | Car parks across slots 4 and 5 → bad-parking alert |
| `run_scenario_3_near_miss(engine, vis)` | Two cars close fast, one brakes → near miss |
| `run_scenario_4_actual_collision(engine, vis)` | Impact in the aisle → collision |
| `run_video_pipeline(source, engine, tracker, vis)` | Real video/webcam in an OpenCV window |
| `main()` | Flags `--source --config --model --scenario` |

</details>

### Tools `tools/`

<details>
<summary><b>Event log and LLM tools</b> — <code>record_events.py</code> · <code>eval_llm_review.py</code> · <code>eval_llm_decisions.py</code> · <code>calibrate_ground.py</code></summary>

| Function | What it does |
|---|---|
| **record_events** `main()` | Runs the dashboard pipeline on a preset or video without the UI and records its events (`--db`, `--collision-model`, `--review`) |
| **eval_llm_review** `load_labels` / `summarize` / `to_markdown` / `main` | Scores the G1 image check against hand labels → `reports/llm_review_eval.md` |
| **eval_llm_decisions** `reference(facts, ...)` | The rulebook transcribed in Python, **for grading only** (the app never uses it) |
| `cases(fresh)` / `final_cases()` / `real_cases(db)` | Tuning cases, unseen cases, final cases, and the facts of every incident in an event log |
| `variant_policy(text)` | Same rulebook with other thresholds (checks that the model reads the text) |
| `run(...)` / `summary(...)` / `main()` | Model alone vs after the checks, per set → `reports/llm_decision_eval.md` |
| **calibrate_ground** `bay_points(slots, ...)` | Image corners of bays A*/B* and their positions in metres (2.4 × 4.8 m bays) |
| `fit(img, gnd)` / `errors(H, img, gnd)` | Homography and its corner errors ([S14](#s14-ground-homography-pixels-to-metres)) |
| `main()` | Fit, cross-check row A ↔ row B, `--write` into the config, `--preview` grid overlay |

</details>

<details>
<summary><b>Slot-map builders</b> — <code>auto_slots_from_detections.py</code> · <code>auto_slots_oblique.py</code> · <code>painted_bays.py</code> · <code>edit_slots.py</code></summary>

| Function | What it does |
|---|---|
| **auto_slots_from_detections** `to_frame0(boxes, H)` | Boxes seen in frame k → frame-0 coordinates |
| `iou_matrix(a, b)` | Pairwise IoU |
| `persistent_boxes(per_frame, min_ratio, iou_thr)` | Clusters boxes across frames; keeps those present in most (parked) |
| `group_columns(boxes, gap_frac)` | Splits cars into columns by x-centre |
| `drop_outliers(boxes)` | Removes boxes with non-car areas |
| `vegetation_mask(img)` | Green, saturated pixels = grass/trees |
| `gap_crosses_vegetation(...)` | Does a gap between two cars cross a grass island? |
| `fill_column(col, ...)` | Inserts empty slots into small regular gaps at the column's pitch |
| `build(video, out, ...)` / `main()` | The whole builder (used by the dashboard) / CLI |
| **auto_slots_oblique** `ground_band_polygon(mask_xy, band_frac)` | Hull of the lowest part of a car mask = its bay |
| `to_frame0(poly, H)` / `poly_overlap(a, b)` | Map to frame 0 / overlap of two polygons |
| `still_flags(o, lag, ...)` | Did a car's ground point stay put (camera motion removed)? |
| `longest_run(flags)` | Longest run of "still" observations |
| `drop_oversized(polys, others, k, max_ratio)` | Drops slots much bigger than their neighbours |
| `_axial_mean(angles)` | Mean of undirected directions |
| `fill_row_gaps(polys, ...)` | Empty bays between parked cars of the same row |
| `build(video, out, base, ...)` / `main()` | Parked-car + painted + gap slots, far band, saved map |
| **painted_bays** `paint_segments(frame, ...)` | White-paint line segments (top-hat + line detector) |
| `_union_find(n, pairs)` | Groups linked segments |
| `merge_twins(seg, ...)` | Merges both edges of one painted line |
| `ladders(seg, ...)` | Groups of parallel separators = rows of bays |
| `straight_rows(...)` / `_split_gaps(...)` | Splits groups into straight rows; cuts at aisles |
| `bays_from_ladder(rungs, ...)` | Quads between consecutive separators |
| `painted_bays(frame, out_width)` / `painted_rows(...)` | All bays / rows in pipeline pixels |
| `rows_near_cars(rows, points, ids, min_cars, reach)` | Keeps rows where ≥ 3 different cars were seen |
| `on_asphalt(gray, row, max_median)` | Rejects rows on bright roofs or pavements |
| **edit_slots** `to_frame0` / `to_frame` / `new_slot` / `load_frames` | Coordinate helpers, id allocation, frames + homographies |
| `SlotEditor.__init__` / `on_mouse` / `on_trackbar` / `undo` / `draw` / `save` / `run`, `main()` | Scrub a video, 4 clicks add a slot, right click deletes, `S` saves (with backup) |

</details>

<details>
<summary><b>Datasets, labelling, training</b> — <code>build_slot_dataset.py</code> · <code>label_slots_interactive.py</code> · <code>finetune_slot_classifier.py</code> · <code>simulate_trajectories.py</code> · <code>train_collision_model.py</code> · <code>download_models.py</code></summary>

| Function | What it does |
|---|---|
| `save_crop` / `assign_split(group, ...)` | Writes a crop; picks train/val/test **by group** (lot, session) |
| `rotated_rect_to_quad` / `warp_quad(img, quad)` | PKLot rotated rect → 4 corners → upright crop |
| `build_from_pklot_xml` / `build_from_cropped_folders` / `build_from_video` | Three dataset sources |
| `print_report(counts)` / `main()` | Class counts per split / CLI |
| `point_in_poly` / `load_slots` / `read_rows` | Labeller helpers |
| `InteractiveLabeler.__init__` / `mouse_callback` / `draw` / `_banner` / `_window_closed` / `_accept` / `run` / `_save`, `main()` | Click bays to cycle empty → occupied → skip; slots follow the camera; writes `labels.csv` |
| `ensure_val_split(root, frac)` / `main()` | Makes a val split if missing; fine-tunes the slot CNN |
| `car_polygon(x, y, heading)` | Car rectangle in metres |
| `ttc_discs(p, v, r)` | TTC used for near-miss labels |
| `simulate_one(rng, id, p_brake_a, p_brake_b)` | One scene: A reverses, B drives, both may brake; exact labels |
| `parse_holdout(expr)` / `main()` | Parses `B_speed>5`; writes the parquet |
| `build_feature_table(parquet)` | Per-frame features + frame labels (look-ahead window) |
| `rule_baseline_predict(df)` | The pixel rule ported to metres, for comparison |
| `mean_lead_time(df, pred)` | Seconds of warning before the event |
| `main()` | Train LightGBM, write model + report |
| `download(name, out)` / `main()` | Fetches geo-trax / VisDrone weights from Hugging Face |

</details>

<details>
<summary><b>Evaluation and baselines</b> — <code>eval_common.py</code> · <code>eval_occupancy.py</code> · <code>eval_tracking.py</code> · <code>eval_id_stability.py</code> · <code>baseline_ultralytics_parking.py</code></summary>

| Function | What it does |
|---|---|
| `add_video_args` / `resolve_video_args` | `--preset r1/r2` or explicit video/config/model |
| `build_tracker(cfg, fps)` / `build_engine(cfg, mode, clf)` | Same objects as the dashboard |
| `NullVisualizer.set_dynamic_slots` / `render` | Draws nothing (headless runs) |
| `describe(cfg)` | One-line description for reports |
| `load_labels(path)` / `score(labels, preds)` | Reads `frame,slot_id,occupied`; compares, skipping out-of-view slots |
| `slot_groups(slots)` / `breakdown(per_slot, groups)` | Scores by slot series and by size (= distance) |
| `run_mode(cfg, labels, mode, weights)` / `to_markdown(...)` / `main()` | Runs rule/cnn/fusion; writes `reports/occupancy_eval_*.md` |
| `native_width(path)` / `run_tracker(cfg, last)` / `main()` | MOTA/IDF1 vs CVAT, or export our tracks |
| `always_parked(labels)` / `stability(seq, fps)` / `run(...)` / `main()` | ID stability of cars parked in every labelled frame |
| `vehicle_class_ids` / `convert_slots` / `main()` | Ultralytics `ParkingManagement` baseline on our slots |

</details>

<details>
<summary><b>Legacy Phase 1 scripts in <code>archive/legacy_scripts/</code></b> (kept for the record; superseded by <code>src/</code> + <code>tools/</code>)</summary>

| File | Functions | Purpose |
|---|---|---|
| `calibrate_slots.py` | `SlotCalibrator` (`mouse_callback`, `calibrate_from_video`, `save_config`), `main` | v2 click calibration |
| `extract_frames.py` | `extract_frames`, `main` | Frames from a video for labelling |
| `semi_auto_annotate.py` | `AnnotationHelper` (`get_images`, `normalize_bbox`, `denormalize_bbox`, `auto_label_image`, `save_labels`, `process_all_images`) | YOLO pre-labels |
| `data_augmentation.py` | `DataAugmenter` (`read/write_yolo_annotation`, `augment_brightness/contrast/rotation/flip/blur/noise/hsv`, `augment_dataset`) | Offline augmentation |
| `debug_dataset.py` | `DatasetDebugger` (`check_directory_structure`, `check_image_label_pairs`, `check_label_format`, `check_image_label_alignment`, `check_class_distribution`, `generate_report`, `run_all_checks`) | Finds dataset problems |
| `fix_dataset_config.py` | `analyze_classes`, `create_corrected_dataset_yaml`, `main` | Repairs `dataset.yaml` |
| `download_dataset.py` | `download_pklot_sample`, `print_colab_download_instructions` | PKLot sample |
| `finetune_model.py` / `finetune_model_old.py` | `ParkingModelTrainer` (`prepare_dataset_yaml`, `finetune`, `validate_model`, `export_model`, `compare_models`) | The collapsed YOLOv8n fine-tune |
| `train_parking.py` | `check_dataset_integrity`, `_generate_fallback_samples`, `run_training_pipeline`, `main` | Frozen-backbone variant |
| `evaluate_model.py` | `ModelEvaluator` (`load_yolo_labels`, `denormalize_bbox`, `compute_iou`, `evaluate_image`, `evaluate_dataset`, `print_results`, `save_results`) | Precision / recall on labelled images |
| `compare_models_v2.py` | `ModelComparator` (`_load_models`, `compare_on_image`, `compare_on_video`) | Baseline vs fine-tuned |
| `model_switcher.py` | `ModelSwitcher` (`_discover_models`, `list_models`, `get_model`, `validate_model`, `compare_models`, `test_model_inference`, `export_model`, `generate_report`) | Manage model versions |
| `benchmark_adaptation.py` | `evaluate_model_on_image`, `draw_detections`, `run_benchmark` | 45° vs 90° camera benchmark |
| `test_v2_model.py` · `test_with_finetuned_model.py` | `process_video`, `main` | Run a fine-tune on video |
| `demo_collisions.py` · `demo_collisions_v2.py` | `run_near_miss_demo(_v2)`, `run_actual_collision_demo` / `run_collision_demo_v2`, `Vehicle` (`update`, `stop`, `crash`, `get_bbox`) | Standalone physics demos |

</details>

---

## 10. How to improve what we built

```mermaid
quadrantChart
    title Next steps by effort and impact
    x-axis Low effort --> High effort
    y-axis Low impact --> High impact
    quadrant-1 Plan carefully
    quadrant-2 Do first
    quadrant-3 Nice to have
    quadrant-4 Only if needed
    Fix collision training data: [0.3, 0.85]
    Ground homography: [0.35, 0.8]
    Tracking ground truth CVAT: [0.45, 0.7]
    Event log SQLite: [0.2, 0.6]
    LLM alert review: [0.55, 0.65]
    Detector fine-tune own lots: [0.8, 0.8]
    Back-row occlusion memory: [0.6, 0.75]
    TensorRT export: [0.35, 0.45]
    Alerts export webhook: [0.15, 0.4]
    Night and rain tests: [0.4, 0.55]
    Occupancy forecast: [0.65, 0.4]
```

<details open>
<summary><b>🥇 Do first</b></summary>
<br/>

- [x] **Fix the collision model's training data** (done in v3, [S10](#s10-collision-model-features-and-lightgbm)): frames after the event are NORMAL, parked neighbours and drive-pasts are simulated, positions carry 15 cm jitter, velocity is smoothed, and ML mode skips pairs that are both parked in slots. False alarms per normal clip fell from 62 % to 23 %.
- [ ] **Collision model, next**: real (not simulated) trajectories from the calibrated commercial lot to measure it, and a per-pair "both still for > 2 s" feature for the remaining parked-pair alerts.
  5. Report **precision** next to recall; tune thresholds 0.6 / 0.5 on the validation split.
- [x] **Ground-plane homography** (add-on A), done for the commercial lot: `tools/mapping/calibrate_ground.py` fits it from the painted bays (mean error 0.09 m); near-miss gaps, speeds and the collision model use metres there ([S14](#s14-ground-homography-pixels-to-metres)). Next: the same for every fixed camera (any lot with painted bays of known size).
- [x] **LLM dispatcher** (G4): the LLM decides priority + action for every incident from an editable rulebook; 98 % on 56 real incidents ([§5](#5-the-llm-layer-built-and-measured)).
- [ ] **Dispatcher, next**: let operators' overrides become the test set (every override is a labelled case); add rules for overstays (`DWELL_EXCEEDED`) and night hours; send P1 decisions as notifications (webhook / SMS).
- [x] **Event log in SQLite** (add-on D): `src/events/event_log.py`, written by every run (done December 2026).

</details>

<details>
<summary><b>🥈 Next</b></summary>
<br/>

- [ ] **Tracking ground truth in CVAT** → real MOTA / IDF1. Use `tools/evaluation/eval_tracking.py --export-only` to pre-fill CVAT with our tracks; only corrections are needed.
- [ ] **LLM alert review from images** (§5): built and evaluated, not reliable with `qwen3.5:4b`, even with motion arrows or thinking mode; replaced by the geometric check. Next: real positive examples, then a stronger free vision model and per-car crops ([findings](../reports/llm_assistant_findings.md)).
- [ ] **Back row of the commercial lot** (most remaining errors: cars hidden behind each other). Options: keep a slot occupied while its car is occluded (longer release window when an occluder overlaps it), or the asphalt test on the visible part of the bay.
- [ ] **Night, rain and shadow test clips**; measure before tuning.

</details>

<details>
<summary><b>🥉 Later</b></summary>
<br/>

- [ ] **Fine-tune the detector the right way**: label frames from **several lots**, one class `car`, validate on a lot never seen in training, start from YOLOv8s-seg or the geo-trax weights, low learning rate. Use our tracker export to pre-label.
- [ ] **Retrain the slot CNN** on PKLot + CNRPark-EXT + crops from our own cameras (via `label_slots_interactive.py`), validated on a held-out lot; or use the asphalt classifier's confident outputs as weak labels.
- [ ] **Speed**: export YOLO to ONNX / TensorRT with FP16, batch the 4K tiles, detect every 2nd frame and let ByteTrack predict in between.
- [ ] **Alerts export** (CSV, webhook) and per-zone statistics.
- [ ] **Occupancy forecast**: once the event log has weeks of data, predict "lot full in 20 min" with a time-series model (LightGBM on hour, weekday, recent trend).
- [ ] **Privacy**: blur faces and plates in any stored keyframe (Tunisian law n° 2004-63).

</details>

**Principle to keep:** every learned part must beat the rule on the **same labelled data** before it becomes the default. That is how we decided every model choice above.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **Bay / slot** | One parking space, stored as a polygon |
| **Oblique camera** | Looks across the lot at an angle (pole, building, tilted drone) |
| **Top-down** | Drone looking straight down |
| **Footprint / ground band** | The part of a car touching the ground: the lower part of its box or mask |
| **Hysteresis** | Two thresholds (0.8 to turn on, 0.2 to turn off) on a 30-frame window, so one bad frame cannot flip a slot |
| **Dwell time** | How long a car has been in a bay |
| **Straddle** | A car parked across two bays |
| **Tripwire** | Virtual line used to count entries |
| **GMC** | Global motion compensation: estimating camera motion to keep slots on the ground |
| **Homography (H)** | 3×3 matrix mapping points of one view (a plane) to another |
| **Keyframe** | Fixed reference frame the GMC matches against |
| **ORB / RANSAC** | Fast image features / robust fitting that ignores bad matches |
| **ByteTrack** | Tracker that also uses low-score detections, so IDs survive occlusion |
| **Ghost track** | Short-lived duplicate track over an already-tracked car |
| **Far band** | Horizontal band of a 4K frame (far rows) processed in native-resolution tiles |
| **TTC** | Time to collision under constant velocity |
| **LightGBM** | Gradient-boosted decision trees for tabular data |
| **PKLot / CNRPark-EXT** | Public parking datasets of labelled bay crops |
| **MOTA / IDF1** | Standard multi-object tracking scores |
| **Ollama** | Free runtime that serves open-weight LLMs locally |
