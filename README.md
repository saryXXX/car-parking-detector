<!-- ═══════════════════════════ HEADER ═══════════════════════════ -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=200&section=header&text=Smart%20Parking%20Monitoring&fontSize=42&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Visual%20Tracking%20%26%20Spatial%20Analytics&descAlignY=58&descSize=18" alt="Smart Parking Monitoring" />
</p>

<p align="center">
  <a href="#-features">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1000&color=36BCF7&center=true&vCenter=true&width=640&lines=Detect+every+car+in+the+lot+%F0%9F%9A%97;Track+it+with+a+persistent+ID+%F0%9F%8E%AF;Map+free+vs+occupied+slots+in+real+time+%F0%9F%9F%A2%F0%9F%94%B4;Measure+dwell+time+%26+flag+bad+parking+%E2%8F%B1%EF%B8%8F;Predict+near-misses+%26+collisions+%F0%9F%92%A5;Works+on+fixed+poles+and+drones+%F0%9F%9A%81" alt="Typing SVG" />
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/YOLO-Ultralytics-111F68?logo=yolo&logoColor=white" />
  <img src="https://img.shields.io/badge/Tracker-ByteTrack-ff6f00" />
  <img src="https://img.shields.io/badge/OpenCV-ORB%20%2B%20RANSAC-5C3EE8?logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/LightGBM-collision%20model-9ACD32" />
  <img src="https://img.shields.io/badge/Shapely-geometry-4B8BBE" />
  <img src="https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/status-in%20development-yellow" />
</p>

<p align="center">
  <a href="#-demo">Demo</a> •
  <a href="#-how-it-works">How it works</a> •
  <a href="#-project-structure">Structure</a> •
  <a href="#-models">Models</a> •
  <a href="#-module-reference-src">Modules</a> •
  <a href="#-tools-reference-tools">Tools</a> •
  <a href="#-algorithms-explained">Algorithms</a> •
  <a href="#-quick-start">Quick start</a> •
  <a href="#-results">Results</a> •
  <a href="#-roadmap">Roadmap</a>
</p>

<p align="center">
  <img src="assets/readme/parking-live.svg" width="100%" alt="Animated parking lot: car ID 17 crosses the tripwire, parks in a free bay, and the counters update"/>
</p>

---

## 📌 About

Ground sensors for parking (magnetic or ultrasonic) are expensive, need civil works, and break down.
This project uses **the surveillance cameras a lot already has** (fixed or drone) to:

- detect and **track every vehicle** with a persistent ID,
- keep a **live map of free 🟢 / occupied 🔴 slots**,
- turn the tracks into useful signals: **dwell time, overstays, badly parked cars, near-misses and collisions**.

> Semester project — *Visual Tracking & Intelligent Applications*.
> The original Phase 1 scoping document lives in [`docs/PHASE1_CADRAGE.md`](docs/planning/PHASE1_CADRAGE.md).

<details>
<summary><b>🧭 New here? Pick a path</b> (click to expand)</summary>
<br/>

| I want to… | Go to |
|---|---|
| See it running in 2 minutes | [🚀 Quick start](#-quick-start) → `streamlit run app.py` |
| Understand the pipeline end to end | [🔄 How it works](#-how-it-works) |
| Know which file does what | [📁 Project structure](#-project-structure) |
| Know which neural nets are used and why | [🧩 Models](#-models) |
| Read the API of a class / function | [🔬 Module reference](#-module-reference-src) |
| Set it up on **my own camera** | [🗺️ Defining parking slots](#-quick-start) → [🔧 Tools](#-tools-reference-tools) |
| Understand the math (hysteresis, TTC, GMC) | [📐 Algorithms explained](#-algorithms-explained) |

</details>

---

## 🎬 Demo

<table>
  <tr>
    <td align="center"><img src="assets/demo/scen1_proper_parking.gif" width="100%"/><br/><b>1 · Proper parking & dwell time</b></td>
    <td align="center"><img src="assets/demo/scen2_line_straddling.gif" width="100%"/><br/><b>2 · Line straddling (bad parking)</b></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/demo/scen3_near_miss.gif" width="100%"/><br/><b>3 · Near-miss in the aisle</b></td>
    <td align="center"><img src="assets/demo/scen4_actual_collision.gif" width="100%"/><br/><b>4 · Confirmed collision</b></td>
  </tr>
</table>

<details>
<summary>📸 Real footage (drone & fixed camera)</summary>
<br/>
<p align="center">
  <img src="assets/drone_full_lot_tracking.jpg" width="80%"/><br/>
  <img src="assets/video_samples/real_tracking_test.jpg" width="80%"/>
</p>
<!-- TODO: replace with a GIF of the real pipeline once detection is stable -->
</details>

<details>
<summary>🗺️ Auto-generated slot maps (preview images)</summary>
<br/>
<p align="center">
  <img src="configs/drone_parking_lot_auto.preview.jpg" width="80%"/><br/><sub>Drone lot — slots built from persistent parked-car detections</sub><br/><br/>
  <img src="configs/commercial_parking_zones.preview.jpg" width="80%"/><br/><sub>Commercial lot (oblique camera) — traced bays + one ground-band slot per parked car</sub>
</p>
</details>

---

## ✨ Features

| | Feature | Status |
|---|---|:---:|
| 🚗 | Vehicle detection (YOLO) — fixed cameras | ✅ |
| 🚁 | Top-down / drone detection (geo-trax aerial YOLOv8s, `aerial` mode) | ✅ |
| 🎯 | Multi-object tracking with persistent IDs (ByteTrack) | ✅ |
| 🅿️ | Slot occupancy map (polygon slots + CNN classifier) | ✅ |
| 🗺️ | Automatic slot map from parked cars (`tools/mapping/auto_slots_from_detections.py`) | ✅ |
| 🚪 | Virtual tripwires: entry / exit counters | ✅ |
| 📊 | Global occupancy rate | ✅ |
| ⏱️ | Dwell time per car + overstay alert | ✅ |
| ↔️ | Line-straddling / double-parking detection | ✅ |
| 💥 | Near-miss & collision prediction (LightGBM on trajectories) | ✅ |
| 🚁 | Camera-motion compensation (keyframe GMC, ~1–4 px ground error) | ✅ |
| 🔭 | Far-band tiling: native-4K tiles for small distant cars (oblique cameras) | ✅ |
| 📊 | Measured accuracy on hand-labelled frames ([Results](#-results)) | ✅ |
| 🖥️ | Streamlit dashboard | ✅ |
| ⚖️ | **LLM dispatcher**: the local model decides priority + action for every incident from an editable French rulebook | ✅ |
| 🤖 | Local LLM assistant: French incident reports, questions on the history (text-to-SQL, read-only) | ✅ |

<sub>✅ working · 🚧 in progress · ⏳ planned</sub>

---

## 🔄 How it works

<p align="center">
  <img src="assets/readme/pipeline.svg" width="100%" alt="Animated pipeline diagram"/>
</p>

```mermaid
flowchart LR
    A[🎥 Video / RTSP / Drone] --> B[Camera-motion<br/>compensation]
    B --> C[YOLO<br/>vehicle detection]
    C --> D[ByteTrack<br/>persistent IDs]
    D --> E[Spatial engine<br/>slot polygons]
    E --> F[Slot classifier<br/>free / occupied]
    D --> G[Trajectory features]
    G --> H[Collision model<br/>LightGBM]
    E --> I[Analytics<br/>dwell · tripwires · alerts]
    F --> I
    H --> I
    I --> J[🖥️ Streamlit dashboard<br/>+ annotated video]
```

<details>
<summary><b>🔁 What happens to a single frame</b> — sequence diagram</summary>
<br/>

This is the loop in [`main.py`](main.py) → `run_video_pipeline()` (the dashboard runs the same steps).

```mermaid
sequenceDiagram
    autonumber
    participant V as Video source
    participant G as CameraMotionCompensator
    participant T as VehicleTracker
    participant S as SpatialEngine
    participant C as SlotClassifier / CollisionModel
    participant R as ParkingVisualizer
    V->>G: frame
    G->>G: ORB features vs keyframe → homography H (frame0 → now)
    G-->>S: slots warped by H (set_dynamic_slots)
    V->>T: frame
    T->>T: YOLO (or tiled aerial detector) → ByteTrack
    T-->>S: [{id, bbox, conf, cls_name, mask}]
    S->>C: slot crops / track pairs (cnn, fusion, ml modes)
    C-->>S: p(occupied) per slot · p(near-miss/collision) per pair
    S->>S: hysteresis · dwell · tripwire · straddle · collision rules
    S-->>R: analytics dict
    R-->>V: annotated frame + HUD
```

</details>

<details>
<summary><b>🧱 Class diagram of the core package</b></summary>
<br/>

```mermaid
classDiagram
    class VehicleTracker {
      +model_name
      +aerial: bool
      +imgsz: int
      +load_model()
      +track(frame) List~Dict~
    }
    class AerialVehicleDetector {
      +tile_frac
      +aerial_trained: bool
      +__call__(frame) boxes, scores
    }
    class CameraMotionCompensator {
      +accumulated_H
      +camera_dx / camera_dy
      +update(frame) H
      +transform_polygons(slots)
      +get_active_zone_info()
    }
    class SpatialEngine {
      +occupancy_mode: rule, cnn, fusion
      +collision_mode: rule, ml
      +top_down / oblique
      +update(tracks, t, ...) Dict
    }
    class SlotClassifier {
      +every_n_frames
      +predict(frame, slots) Dict
    }
    class CollisionModel {
      +hysteresis_frames
      +update_track(id, bbox, t)
      +predict(pairs, fps, t)
    }
    class TrackHistory {
      +velocity()
      +speed()
      +max_decel_last()
      +is_reversing()
    }
    class ParkingVisualizer {
      +render(frame, tracks, analytics)
    }
    VehicleTracker --> AerialVehicleDetector : aerial=True
    SpatialEngine --> SlotClassifier : cnn / fusion
    SpatialEngine --> CollisionModel : ml
    CollisionModel --> TrackHistory : one per track
    ParkingVisualizer ..> SpatialEngine : reads analytics
```

</details>

---

## 📁 Project structure

```mermaid
mindmap
  root((Smart Parking))
    Entry points
      app.py · Streamlit
      main.py · CLI
    src · core pipeline
      tracker
      aerial_detector
      motion_compensator
      spatial_engine
      slot_classifier
      trajectory_features
      collision_model
      visualizer
      calibrate
    tools · build / train / eval
      auto slot maps
      datasets & labelling
      training
      evaluation & baselines
    configs · slot maps
    models · weights & cards
    notebooks · Phase 1 & 2
    tests · pytest
```

<details open>
<summary><b>🌳 Annotated tree</b></summary>
<br/>

```text
.
├── app.py                        # 🖥️ Streamlit dashboard ("Parking Watch"): episodes, upload, webcam, assistant
├── main.py                       # ⌨️ CLI: real video / webcam, or one of the 4 simulation scenarios
├── requirements.txt · requirements-ci.txt · ruff.toml
│
├── src/                          # 🧠 Core code — imported by app.py, main.py and the tools
│   ├── detection/                #   👁️ Seeing the cars
│   │   ├── tracker.py            #     YOLO detection + ByteTrack → persistent IDs (+ seg masks, far-band 4K tiles)
│   │   ├── aerial_detector.py    #     Top-down drone footage (tiled COCO fallback / aerial weights)
│   │   ├── motion_compensator.py #     Keyframe GMC: ORB + RANSAC homography, warps slots with the camera
│   │   ├── camera_view.py        #     Angled (pole) or straight-down (drone) camera?
│   │   └── model_cache.py        #     Load YOLO weights once per process + GPU warm-up
│   ├── slots/                    #   🅿️ Parking slots
│   │   ├── calibrate.py          #     Click-4-corners slot calibration (+ px/metre scale)
│   │   ├── slot_anchor.py        #     Keep an auto map stuck to the parked cars it came from
│   │   ├── slot_classifier.py    #     CNN free/occupied classifier on rectified slot crops
│   │   └── slot_appearance.py    #     Training-free: does the bay look like empty asphalt?
│   ├── analytics/                #   📊 Understanding the lot
│   │   ├── spatial_engine.py     #     Slots ↔ tracks: occupancy, dwell, straddle, lanes, collisions
│   │   ├── pipeline.py           #     One frame end to end (GMC in parallel with detection)
│   │   ├── incident_log.py       #     Per-frame alerts → incidents with a start and an end
│   │   └── metrics.py            #     Occupancy metrics + MOTA / IDF1 / ID switches
│   ├── collision/                #   💥 Collisions and near misses
│   │   ├── trajectory_features.py#     Metric pair features (TTC, closing speed, decel, reversing…)
│   │   ├── collision_model.py    #     Runtime LightGBM predictor with hysteresis
│   │   └── alert_geometry.py     #     Geometric check: do the two paths really come close?
│   ├── events/                   #   🗂️ Memory
│   │   ├── event_log.py          #     SQLite event log (data/events.db)
│   │   └── event_recorder.py     #     Dashboard records → event-log rows + keyframes
│   ├── llm/                      #   🤖 Local LLM (Ollama)
│   │   ├── llm_reviewer.py       #     Reports, history questions, the single LLM worker thread
│   │   └── llm_decision.py       #     ⚖️ The dispatcher: rule, priority, action + guard-rails
│   └── video/                    #   🎞️ Video in and out
│       ├── video_io.py           #     Background frame reader (decode + 4K→720p)
│       ├── replay_cache.py       #     Analyse a clip once, replay it at native fps
│       ├── visualizer.py         #     Overlays: slots, boxes, IDs, HUD, alert pulses
│       └── presets.py            #     Settings of the bundled videos (r1, r2, j1)
│
├── tools/                        # 🛠️ Scripts run by hand
│   ├── mapping/                  #   🗺️ Build and edit slot maps
│   │   ├── auto_slots_from_detections.py  # Drone: slot map from persistent parked cars
│   │   ├── auto_slots_oblique.py          # Pole camera: one ground-band slot per parked car
│   │   ├── painted_bays.py                # Empty bays from the painted lines
│   │   ├── edit_slots.py                  # Add / redraw / delete slots on a moving-camera video
│   │   └── calibrate_ground.py            # Ground homography: pixels → metres
│   ├── training/                 #   🏋️ Data and training
│   │   ├── simulate_trajectories.py       # Synthetic car-park conflicts
│   │   ├── train_collision_model.py       # LightGBM 3-class training + report
│   │   ├── build_slot_dataset.py          # PKLot / folders / video → yolo-classify dataset
│   │   ├── finetune_slot_classifier.py    # Adapt the slot CNN to a new camera
│   │   └── download_models.py             # Fetch the aerial detectors
│   └── evaluation/               #   📏 Measure everything (writes reports/)
│       ├── eval_common.py                 # Shared set-up of the eval tools
│       ├── label_slots_interactive.py     # Hand-label slot occupancy → labels.csv
│       ├── eval_occupancy.py · eval_tracking.py · eval_id_stability.py
│       ├── eval_llm_review.py · eval_llm_decisions.py
│       ├── baseline_ultralytics_parking.py # Ultralytics ParkingManagement baseline
│       └── record_events.py               # Run a video without the dashboard → event log
│
├── tests/                        # 🧪 pytest, one file per module (156 tests)
├── prompts/                      # 💬 LLM instructions + the parking rulebook (parking_policy.md)
├── configs/                      # 🗺️ Slot maps per camera (+ zones, ground homography) and dataset YAMLs
├── models/                       # ⚖️ Weights (git-ignored except LightGBM) + model_cards/
├── reports/                      # 📈 Evaluation results (occupancy, tracking, collision, LLM)
├── notebooks/                    # 📓 Phase 1 simulation, Phase 2 GMC, Phase 2 fine-tuning
├── assets/                       # 🖼️ GIFs, SVGs and images used in docs
├── docs/
│   ├── PROJECT_HANDBOOK.md       #   📘 The full guide
│   ├── planning/                 #   Phase 1 scoping, plan.md, add-ons-plan.md
│   ├── course/                   #   Cahier des charges (PDF) + Phase 1 slides
│   └── archive/                  #   Old v2 / fine-tuning notes
├── archive/legacy_scripts/       # 🧪 Phase 1 / v2 experiments, kept for reference (not maintained)
├── data/ · datasets/ · runs/     # (local) videos, event log, slot crops, Ultralytics runs
└── *.mp4 · *.pt at root          # (local) the two bundled videos and YOLO weights, loaded by name
```

</details>

<details>
<summary><b>🗂️ Config file schema</b> (<code>configs/*.json</code>)</summary>
<br/>

Two shapes are accepted by `SpatialEngine._load_config()`:

```jsonc
// 1. Legacy: a flat list of slots
[
  { "id": 1, "name": "A1", "polygon": [[x,y],[x,y],[x,y],[x,y]], "max_dwell_minutes": 120 }
]

// 2. Full: slots + zones + optional scale
{
  "px_per_metre": 42.0,                     // from src/slots/calibrate.py --ref-metres (fallback 75)
  "slots":         [ { "id", "name", "zone", "polygon", "max_dwell_minutes" } ],
  "lane_zones":    [ { "polygon": [...] } ], // aisles: obstruction + collision checks
  "no_slot_zones": [ { "polygon": [...] } ]  // roads, kiosks — ignored by auto_slots_oblique.py
}
```

| File | Camera | Slots |
|---|---|---|
| `drone_parking_lot_auto.json` | Drone, top-down (4K) | 235 auto-generated |
| `drone_parking_lot.json` | Drone | hand-drawn (superseded, misaligned) |
| `commercial_parking_zones.json` | Oblique pole camera | 73 (traced bays + parked-car slots), 1 lane, 2 no-slot zones |
| `commercial_parking_slots.json` | Oblique pole camera | earlier traced version |
| `parking_slots.json` | Simulation scenarios | 6 |

Every auto-generated map writes a `*.preview.jpg` next to it — **always look at it** before using the config.

</details>

---

## 🧩 Models

Weights are **not committed** (see `.gitignore`), except the small LightGBM model. Put them at the repo root or in `models/`.

| | Model | Task | Architecture | Trained on | Used by |
|---|---|---|---|---|---|
| 🚗 | `yolov8n.pt` · `yolov8n-seg.pt` · `yolov8s-seg.pt` · `yolov8m-seg.pt` | Vehicle detection (+ masks) on fixed / oblique cameras | YOLOv8 detect / segment | COCO (car, motorcycle, bus, truck) | `VehicleTracker` |
| 🚁 | `models/geotrax_yolov8s_1920.pt` | **Aerial vehicle detection** (default for drone) | YOLOv8s, 1920 px | geo-trax drone dataset — CC-BY-4.0 | `AerialVehicleDetector` |
| 🚁 | `models/visdrone_yolov8s.pt` | Aerial alternative | YOLOv8s | VisDrone — AGPL-3.0 | `AerialVehicleDetector` |
| 🅿️ | `runs/classify/train/weights/best.pt` | Slot **free / occupied** | YOLO11n-cls (from `yolo11n-cls.pt`) | PKLot (+ your camera via fine-tune) | `SlotClassifier` |
| 💥 | `models/collision_lgbm.txt` (+ `.json` meta) | NORMAL / NEAR_MISS / COLLISION per car pair | LightGBM, 3 classes, 13 features | Synthetic trajectories (`simulate_trajectories.py`) | `CollisionModel` |
| ⚠️ | `models/yolov8n_parking*.pt` | old parking fine-tune | YOLOv8n | — | **collapsed in training (conf 1.00 on trees/grass) — do not use** |

<details>
<summary><b>🚗 YOLOv8 (COCO) — fixed & oblique cameras</b></summary>
<br/>

- Loaded lazily in `VehicleTracker.load_model()`. Vehicle classes are **resolved by name** from `model.names` (`car`, `motorcycle`, `bus`, `truck`, `van`, `vehicle`…), so a custom checkpoint with different class ids still works. Slot-state labels like `occupied_slot` are deliberately **not** tracked — they produced giant per-row boxes that looked like straddle parking.
- **Segmentation checkpoints** (`*-seg.pt`) also return each car's mask polygon. `SpatialEngine` then measures true footprint overlap with a slot instead of the bbox, which matters on oblique views where the box contains a lot of background.
- `imgsz` defaults to 640; the commercial lot uses **1280** so the 30–40 px cars in the far rows remain detectable.

</details>

<details>
<summary><b>🚁 Aerial detector — drone / top-down footage</b></summary>
<br/>

Stock COCO YOLO misses top-down cars (they're small and it often calls them *cell phones*). `AerialVehicleDetector` has two regimes:

| Regime | When | How |
|---|---|---|
| **Aerial-trained** (geo-trax / VisDrone) | the weights already know `car` | full frame, `imgsz ≥ 1280`, `conf ≥ 0.25` |
| **COCO fallback** | only COCO weights available | overlapping tiles (⅓ of frame width, 20 % overlap) at 1024 px, `conf 0.05`, class-agnostic over top-down look-alikes, merged with `torchvision.ops.nms` |

Both regimes end in a **size filter**: boxes whose long side is outside ~1.6–8.5 % of frame width (pedestrians, merged rows, trees) are dropped.
In aerial mode the tracker uses a standalone `BYTETracker` with `track_buffer ≥ 2 s`, `fuse_score=False`, and lowered thresholds for the COCO fallback so low-score parked cars still get IDs.

Get the weights: `python tools/training/download_models.py` (add `--all` for VisDrone). Model cards in [`models/model_cards/`](models/model_cards).

</details>

<details>
<summary><b>🅿️ Slot classifier — CNN on rectified crops</b></summary>
<br/>

1. Each visible slot polygon (4 corners) is **perspective-warped** into a fixed-size upright crop (`_rectify`).
2. All crops go through **one batched** `yolo classify` call at 224 px.
3. Results are **cached for `every_n_frames` (default 3)** so the dashboard stays real-time with hundreds of slots.
4. Output: `{slot_id: p(occupied)}` → used by `SpatialEngine` in `cnn` or `fusion` mode.

Training path: PKLot → `build_slot_dataset.py` → `yolo classify train` (**99.1 % top-1 on a held-out lot**), then `finetune_slot_classifier.py` adapts it to your camera (15 epochs, `lr0 = 0.0005`; from scratch it's `yolo11n-cls.pt`, 60 epochs, `lr0 = 0.01`).

</details>

<details>
<summary><b>💥 LightGBM collision model</b></summary>
<br/>

- **Input**: 13 features per pair of tracks, computed in metres by `trajectory_features.pair_features()`:
  `d, v_close, ttc, ttc_min_1s, heading_rel, speed_a, speed_b, decel_a, decel_b, reversing_a, reversing_b, in_aisle_a, in_aisle_b`.
- **Labels**: generated by exact geometry (shapely polygon contact / clearance) on noise-free simulated trajectories — never by a hand-tuned rule. Only the 2 s before an event and 0.5 s after carry its label.
- **Training scenes (v3)**: a car reversing out across a moving one, a car driving past a parked one, and two parked cars 2.4–8 m apart. Positions carry 15 cm jitter. Velocity is a least-squares fit over 0.5 s, and the heading is computed the same way in training and at runtime (`TrackHistory.push_position`).
- **Runtime**: `CollisionModel` only scores pairs closer than **8 m** that are not both parked in slots. It alerts at `p(COLLISION) ≥ 0.9` or `p(NEAR_MISS ∨ COLLISION) ≥ 0.9` (tuned per clip on half the held-out clips) and requires **3 consecutive frames**.
- **Evaluation** on a held-out parameter range (car B faster than 5 m/s) — from [`reports/collision_eval.md`](reports/collision_eval.md):

| Method | COLLISION recall | NEAR_MISS recall | Mean lead time |
|---|:---:|:---:|:---:|
| LightGBM v3 | **0.76** | **0.55** | **0.87 s** before the event |
| LightGBM v1 | 0.79 | 0.35 | 0.80 s before the event |
| Pixel rule (ported to metres) | 0.01 | 0.10 | — |

Per clip, replayed like the app does (1,500 held-out simulated clips) and on real video in ML mode:

| | v1 | v3 |
|---|:---:|:---:|
| Simulated normal clips with a false alarm | 62 % | **23 %** |
| Simulated parked pairs with a false alarm | 110 / 110 | **8 / 108** |
| Simulated near misses + collisions caught | 98 % | 89 % |
| Alerts on r1, commercial lot (rules: 0) | 215 | **65** |
| Alerts on j1, CCTV crash (rules: 5) | 504 | **12**, the real crash typed **COLLISION** (p 0.93) |
| Alerts on r2, drone, no calibration | 10,877 | 1,669 |

> ⚠️ Rule mode stays the default: on real footage ML mode still raises far more alerts than the rules. The commercial lot (r1) has a ground homography (`tools/mapping/calibrate_ground.py`, mean error 0.09 m), so its tracks are in real metres. Other cameras fall back to a single px/m scale, which is why the drone video stays noisy. The previous model is kept as `models/collision_lgbm_v1.txt`.

</details>

Datasets used: **PKLot**, **CNRPark-EXT**, synthetic trajectories, and our own drone / fixed-camera clips.

---

## 🔬 Module reference (`src/`)

<details>
<summary><b><code>tracker.py</code> — <code>VehicleTracker</code></b> · detection + tracking</summary>
<br/>

| Member | What it does |
|---|---|
| `__init__(model_name="yolov8n.pt", tracker_type="bytetrack.yaml", conf_threshold=0.35, iou_threshold=0.5, aerial=False, fps=30, imgsz=640)` | Configure the detector; `aerial=True` switches to the tiled/aerial path |
| `load_model()` | Lazy-load YOLO and resolve which class ids are vehicles |
| `track(frame) → List[Dict]` | Run detection + ByteTrack. Each track: `{"id", "bbox": (x1,y1,x2,y2), "conf", "cls_name", "mask"}` |
| `_track_aerial(frame)` | Aerial path: `AerialVehicleDetector` → standalone `BYTETracker` |

</details>

<details>
<summary><b><code>aerial_detector.py</code> — <code>AerialVehicleDetector</code></b> · small top-down cars</summary>
<br/>

| Member | What it does |
|---|---|
| `__init__(model_path, tile_frac=1/3, overlap=0.2, imgsz=1024, conf=0.05, nms_iou=0.4, min_side_frac, max_side_frac, class_agnostic=None)` | Auto-detects whether the weights are aerial-trained (no `cell phone` class) |
| `__call__(frame) → (boxes[N,4], scores[N])` | Full-frame or tiled inference, NMS-merged across tiles |
| `_tiles(H, W)` | Overlapping square tile grid covering the frame edge to edge |
| `_size_filter(boxes, scores, W)` | Drop boxes too small / too large to be a car |

</details>

<details>
<summary><b><code>motion_compensator.py</code> — <code>CameraMotionCompensator</code></b> · moving / drifting cameras</summary>
<br/>

| Member | What it does |
|---|---|
| `__init__(max_features=500, proc_width=640)` | ORB on a 640 px copy (1280 px cost ~45 ms/frame) |
| `update(frame) → H` | Homography **frame 0 → current frame**, matched against a keyframe (see [GMC](#-algorithms-explained)) |
| `_match_homography(...)` | Brute-force Hamming matching, top-200, RANSAC 3 px, needs ≥ 25 inliers |
| `transform_polygons(slots, frame_width, frame_height)` | Warp slot polygons with `H`; flag slots that left the view (`is_visible`) |
| `get_active_zone_info()` | Active zone (entrance / aisle / east wing…) and camera pan offset for the HUD |
| `camera_dx`, `camera_dy` | Per-frame camera shift, used to compute true ground velocity |

</details>

<details>
<summary><b><code>spatial_engine.py</code> — <code>SpatialEngine</code></b> · the analytics brain</summary>
<br/>

Constructor highlights: `hysteresis_window=30`, `occupied_threshold=0.8`, `free_threshold=0.2`, `obstruction_threshold_sec=2.5`, `collision_dist_threshold=75 px`, `near_miss_dist_threshold=120 px`, `occupancy_mode ∈ {rule, cnn, fusion}`, `collision_mode ∈ {rule, ml}`, `top_down`, `oblique`, `px_per_metre`.

| Member | What it does |
|---|---|
| `update(tracked_vehicles, current_time, camera_dx, camera_dy, frame, ground_H) → Dict` | One frame of analytics: slot assignment, occupancy, dwell, tripwire, straddle, obstruction, collisions |
| `set_dynamic_slots(slots)` / `set_dynamic_lane_zones(zones)` | Receive GMC-warped geometry each frame |
| `get_bottom_contact_point(bbox)` | Bottom-centre of a box ≈ where the car touches the ground |
| `get_footprint_samples(bbox)` / `get_topdown_samples(bbox)` | Sample points for oblique (lower ⅔ + bottom edge) vs top-down (whole box) footprints |
| `slot_footprint_overlap(bbox, polygon)` | Share of a car's footprint inside a slot |
| `slot_mask_overlap(mask, polygon, ...)` | Same, using the segmentation mask when available |
| `time_to_overlap(b1, v1, b2, v2, horizon, margin)` | **Swept-box** time until two moving boxes touch (top-down collision rule) |
| `compute_bbox_overlap(boxA, boxB)` | IoU-style overlap of two boxes |
| `is_point_in_slot(point, polygon)` | Point-in-polygon test |

Camera modes: **`top_down`** uses the whole bbox as the footprint and rescales pixel thresholds by observed car length (reference 120 px). **`oblique`** uses the ground band of each car, because roofs project onto the bay behind and boxes overlap through occlusion.

</details>

<details>
<summary><b><code>slot_classifier.py</code> — <code>SlotClassifier</code></b></summary>
<br/>

| Member | What it does |
|---|---|
| `__init__(weights_path, device="cpu", every_n_frames=3, imgsz=224)` | Load a 2-class `yolo classify` model and find the `occupied` index |
| `predict(frame, slots) → {slot_id: p_occupied}` | Batched inference on rectified crops, cached between real passes |
| `_rectify(frame, polygon)` | 4-point perspective warp to a fixed crop |

</details>

<details>
<summary><b><code>trajectory_features.py</code></b> — pure-numpy pair features (unit-tested)</summary>
<br/>

| Member | What it does |
|---|---|
| `TrackSample(t, x, y, heading)` | One timestamped position in metres |
| `TrackHistory.push(sample, window_s=1.0)` | Rolling 1 s history |
| `.velocity()` · `.speed()` | Finite-difference velocity (m/s) |
| `.max_decel_last(window_s=0.5)` | Hardest braking in the last 0.5 s |
| `.is_reversing()` | Moving against its heading |
| `time_to_collision(p_rel, v_rel, r)` | Closed-form TTC for two discs (quadratic root), capped when no contact |
| `pair_features(hist_a, hist_b, fps, aisle_polygon)` | The 13-feature dict listed in [Models](#-models) |
| `FEATURE_NAMES` | Canonical feature order shared by training and runtime |

</details>

<details>
<summary><b><code>collision_model.py</code> — <code>CollisionModel</code></b></summary>
<br/>

| Member | What it does |
|---|---|
| `__init__(model_path, pixel_to_metre_scale, hysteresis_frames=3)` | Load the LightGBM booster + thresholds from the sibling `.json` |
| `update_track(track_id, bbox, t)` | Push a track's bottom-centre (converted to metres) and heading |
| `predict(pairs, fps, t) → List[Dict]` | Class probabilities and debounced alert state for each close pair |

</details>

<details>
<summary><b>⚡ Performance & loading — <code>pipeline.py</code> · <code>video_io.py</code> · <code>model_cache.py</code> · <code>replay_cache.py</code></b></summary>
<br/>

| Member | What it does |
|---|---|
| `FramePipeline(engine, tracker, visualizer).process(frame, t)` | GMC → slot warp → track → engine → render for one frame. GMC (CPU) runs on a worker thread while the tracker waits on the GPU |
| `FrameReader(path)` · `.read() → (ok, frame, pos_ms)` | Decodes and resizes upcoming frames on a background thread (4K decode + resize ≈ 50–60 ms, now hidden) |
| `get_yolo(path, role)` | Process-wide model cache (`track` / `detect` / `classify`); resets tracker state so every run starts at ID 1 |
| `start_warmup(specs)` · `wait_warmup()` | Loads the default detectors + one dummy inference when the dashboard opens (cold start ≈ 15–20 s) |
| `make_key(...)` · `ReplayWriter` · `load(key)` | Records annotated frames + dashboard numbers during the first analysis; later plays stream them at the clip's frame rate. The key covers video, config, weights, settings and `src/` code. Stored in `data/cache/replays/` (12 most recent kept) |
| `ui_record(analytics)` | Compact, JSON-safe per-frame numbers shown by the dashboard |

Thumbnails are written once to `static/thumbs/` and served by Streamlit's static file server (`server.enableStaticServing`).

</details>

<details>
<summary><b><code>visualizer.py</code> — <code>ParkingVisualizer</code></b> · <b><code>calibrate.py</code> — <code>ParkingCalibrator</code></b></summary>
<br/>

| Member | What it does |
|---|---|
| `ParkingVisualizer.render(frame, tracks, analytics, ...)` | Draws visible slots (green/red), minimalist boxes + IDs, ground contact dots, HUD (zone, pan, occupancy) and pulsing collision / near-miss rings |
| `ParkingVisualizer.set_dynamic_slots(slots)` | Use the GMC-warped slots for this frame |
| `ParkingCalibrator.run()` | OpenCV window: click 4 corners per slot, HUD shows progress |
| `ParkingCalibrator.mouse_callback(...)` · `draw_hud(img)` · `save_to_json()` | Interaction, overlay and export to `configs/*.json` |

</details>

<details>
<summary><b>Entry points — <code>main.py</code> & <code>app.py</code></b></summary>
<br/>

**`main.py`** (CLI)

| Function | What it does |
|---|---|
| `run_video_pipeline(source, engine, tracker, visualizer)` | Real video / webcam: GMC → tracker → engine → visualizer, shown in an OpenCV window |
| `run_scenario_1_proper_parking(...)` | Simulated car parks correctly; dwell timer starts |
| `run_scenario_2_line_straddling(...)` | Car parks across two bays → straddle alert |
| `run_scenario_3_near_miss(...)` | Two cars close fast, one brakes → near-miss |
| `run_scenario_4_actual_collision(...)` | Impact in the aisle → confirmed collision |

Flags: `--source` (file or webcam index), `--config`, `--model`, `--scenario 1-4`.

**`app.py`** (Streamlit, "Parking Watch")

| Function | What it does |
|---|---|
| `run_dashboard()` | Main processing loop + live metrics |
| `render_browse(ep)` · `render_card(ep)` · `render_player(ep)` | Episode gallery, cards and the player view |
| `render_upload_controls()` · `render_webcam_controls()` | Upload a clip or use a webcam, choose its slot config |
| `episode_frame()` · `episode_image()` · `draw_sim_background()` | Thumbnails and simulated backgrounds |
| `select_episode()` · `start_playing()` · `stop_playing()` | Session-state callbacks |

The ⚙ **Model settings** popover lets you pick the weights file, the YOLO confidence, **Occupation: Règles / CNN / Fusion** and **Collisions: Règles / ML** (the ML options unlock once their weights exist).

</details>

---

## 🔧 Tools reference (`tools/`)

```mermaid
flowchart TB
    subgraph SLOTS["🗺️ Slot maps"]
      direction LR
      a1[auto_slots_from_detections.py<br/>drone] --> cfg[(configs/*.json)]
      a2[auto_slots_oblique.py<br/>pole camera] --> cfg
      a3[src/slots/calibrate.py<br/>by hand] --> cfg
    end
    subgraph OCC["🅿️ Slot classifier"]
      direction LR
      l[label_slots_interactive.py] --> b[build_slot_dataset.py]
      pk[(PKLot)] --> b
      b --> tr[yolo classify train]
      tr --> ft[finetune_slot_classifier.py]
      ft --> ev[eval_occupancy.py]
    end
    subgraph COL["💥 Collision model"]
      direction LR
      sim[simulate_trajectories.py] --> pq[(trajectories.parquet)]
      pq --> tcm[train_collision_model.py]
      tcm --> lgb[(collision_lgbm.txt)]
    end
    cfg --> l
    dl[download_models.py] --> a1
```

<details>
<summary><b>🗺️ Slot-map builders</b></summary>
<br/>

| Script | How it works | Key functions |
|---|---|---|
| `auto_slots_from_detections.py` | Detects cars on N sampled frames, maps them back to frame 0 with GMC, keeps boxes present on most frames (= parked), groups them into columns, and fills gaps that fit whole slots at the column's pitch. Skips gaps that cross **vegetation** (grass islands). | `to_frame0`, `iou_matrix`, `persistent_boxes`, `group_columns`, `drop_outliers`, `vegetation_mask`, `gap_crosses_vegetation`, `fill_column` |
| `auto_slots_oblique.py` | For oblique cameras: a car whose ground point stays still (in the stabilised frame) long enough is parked; its slot is the **ground band** of its segmentation mask. Slots overlapping traced bays or `no_slot_zones` are skipped. | `ground_band_polygon`, `to_frame0`, `poly_overlap`, `still_flags`, `longest_run` |

</details>

<details>
<summary><b>🅿️ Datasets, labelling & slot-classifier training</b></summary>
<br/>

| Script | Purpose | Key functions |
|---|---|---|
| `edit_slots.py` | Scrub a moving-camera video, click 4 corners to add a slot on whichever frame shows it best (stored in frame-0 coordinates), right-click to delete; keeps lane zones, backs up the config, never reuses ids | `SlotEditor`, `to_frame0` |
| `label_slots_interactive.py` | Click each slot on sampled frames to cycle *empty → occupied → skip*; slots follow the camera (same GMC as the pipeline), `A`/`E` fill the rest; writes `labels.csv` | `InteractiveLabeler.run`, `load_slots` |
| `build_slot_dataset.py` | Builds `train/val/test × occupied/empty` crops from **PKLot XML**, pre-cropped folders, or **your video + labels**; splits by lot/session so validation is honest | `build_from_pklot_xml`, `build_from_cropped_folders`, `build_from_video`, `warp_quad`, `assign_split` |
| `finetune_slot_classifier.py` | Continue training from the PKLot checkpoint at low LR (or from `yolo11n-cls.pt`) | `ensure_val_split`, `main` |
| `eval_occupancy.py` | Runs the full dashboard pipeline (`--preset r1/r2`) and scores **rule / cnn / fusion** against `frame,slot_id,occupied` ground truth: accuracy, F1, occupied-count error, flicker, fps | `load_labels`, `score`, `run_mode` |
| `eval_tracking.py` | Scores the tracker against a CVAT *MOT 1.1* export: MOTA, IDF1, ID switches, FP/FN; `--export-only` writes our tracks for pre-annotation / TrackEval | `run_tracker`, `src.analytics.metrics.mot_metrics` |

</details>

<details>
<summary><b>💥 Collision simulation & training</b></summary>
<br/>

| Script | Purpose | Key functions |
|---|---|---|
| `simulate_trajectories.py` | Metric 2D lot (6 m aisle, 2.5 × 5 m bays, 1.8 × 4.5 m cars). Car A reverses out, car B drives the aisle; either may brake. Labels from exact shapely geometry. Supports a held-out parameter range. | `car_polygon`, `ttc_discs`, `simulate_one`, `parse_holdout` |
| `train_collision_model.py` | Per-frame feature table → 3-class LightGBM → report vs the ported pixel rule | `build_feature_table`, `rule_baseline_predict`, `mean_lead_time` |

</details>

<details>
<summary><b>📦 Utilities & baselines</b></summary>
<br/>

| Script | Purpose |
|---|---|
| `download_models.py` | Downloads geo-trax (default) / VisDrone YOLOv8s weights from Hugging Face into `models/` |
| `baseline_ultralytics_parking.py` | Runs Ultralytics' built-in `ParkingManagement` on our slot polygons for comparison (fixed-camera only — it drifts on moving footage) |

</details>

<details>
<summary><b>🧪 Legacy scripts in <code>archive/legacy_scripts/</code></b> (Phase 1 experiments)</summary>
<br/>

Kept for reference in `archive/legacy_scripts/`; the maintained path is `src/` + `tools/`. They were written to run from the repo root, so they are not maintained after the move.

| Script | What it was for |
|---|---|
| `calibrate_slots.py` | v2 interactive slot calibration (CLI used in Quick start) |
| `train_parking.py` · `finetune_model.py` · `finetune_model_old.py` | YOLOv8n parking fine-tuning (frozen backbone, cosine LR) — produced the collapsed `yolov8n_parking*.pt` |
| `download_dataset.py` · `extract_frames.py` · `semi_auto_annotate.py` · `data_augmentation.py` | Dataset download, frame extraction, YOLO-assisted annotation, augmentation |
| `debug_dataset.py` · `fix_dataset_config.py` | Diagnose / fix the YOLO dataset and its YAML |
| `evaluate_model.py` · `compare_models_v2.py` · `benchmark_adaptation.py` · `model_switcher.py` | Baseline vs fine-tuned comparisons on the 45° and 90° videos |
| `test_v2_model.py` · `test_with_finetuned_model.py` | Run a fine-tuned model on real video |
| `demo_collisions.py` · `demo_collisions_v2.py` | Standalone near-miss vs collision demos |

</details>

---

## 📐 Algorithms explained

<details>
<summary><b>🟢🔴 Slot occupancy with hysteresis</b></summary>
<br/>

A single noisy detection must not flip a slot. Each slot keeps the last **30 frames** of "car present?" votes:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> FREE
    FREE --> OCCUPIED: ≥ 80 % of the last 30 frames vote occupied
    OCCUPIED --> FREE: ≤ 20 % vote occupied
    OCCUPIED --> OCCUPIED: dwell timer runs · overstay if > max_dwell_minutes
```

The per-frame vote depends on `occupancy_mode`:
- **`rule`** — a meaningful share of the car's footprint (bbox samples or seg mask) lies inside the polygon;
- **`cnn`** — `SlotClassifier` probability;
- **`fusion`** — both signals combined.

</details>

<details>
<summary><b>↔️ Line straddling</b></summary>
<br/>

A car is straddling when it has **genuine presence in two or more slots** at the same time *and* it is stopped (below 0.3 car lengths / s) — not just one dominant slot plus a sample point touching a line. Oblique cameras sample the ground band; top-down cameras use the whole box, otherwise every tightly parked car would be flagged.

</details>

<details open>
<summary><b>💥 Near-miss & collision</b></summary>
<br/>

<p align="center"><img src="assets/readme/collision-ttc.svg" width="100%" alt="Animated near-miss: predicted swept boxes overlap, TTC drops, alert fires"/></p>

**Rule mode** (pixels):
- distance between two cars closes by **≥ 20 px within 0.3 s** (windowed, immune to ±2 px YOLO jitter),
- relative speed **≥ 25 px/s**,
- distance under **75 px → collision**, under **120 px → near-miss**,
- parked side-by-side cars are excluded (zero false alarms on static pairs),
- top-down: **swept-box time-to-contact** (`time_to_overlap`) — extend each box along its velocity and solve for the first touch,
- oblique camera: the two cars must be **at the same depth** (bottom edges level within 20 % of a car height) — a car driving
  down the aisle just behind a parked one overlaps it on screen but never meets it (removed all 7 false near misses on the commercial lot),
- bad parking (across two bays) is reported once the car has stayed there **0.5 s**; shorter runs were one-frame blips on distant bays.

**ML mode** (metres): the 13 pair features → LightGBM → 3-frame hysteresis. Time-to-collision models each car as a disc of radius *r* and solves

$$\lVert p_{rel} + v_{rel}\,t \rVert = 2r \;\Rightarrow\; t = \frac{-b - \sqrt{b^2 - 4ac}}{2a},\quad a = v_{rel}\!\cdot\! v_{rel},\; b = 2\,p_{rel}\!\cdot\! v_{rel},\; c = \lVert p_{rel}\rVert^2 - (2r)^2$$

</details>

<details>
<summary><b>🧭 Keyframe global motion compensation (GMC)</b></summary>
<br/>

Drones hover and drift; pole cameras sway. Slot polygons are drawn on frame 0, so they must follow the ground.

```mermaid
flowchart LR
    F[new frame] --> O[ORB on 640 px copy]
    O --> M{match keyframe<br/>≥ 25 RANSAC inliers?}
    M -- yes --> H1[H = H_key→now · H_0→key]
    M -- no --> P[match previous frame]
    P --> H2[H = H_prev→now · H_0→prev]
    H2 --> K[re-anchor keyframe here]
    H1 --> W[warp slots · hide off-screen slots<br/>camera_dx/dy → true ground speed]
    K --> W
```

**Why a keyframe, not frame-to-frame?** Chaining per-frame homographies loses slow drift: a drone drifting ~0.1 px/frame gave ≈ identity at every step and an accumulated motion of 0 px, while the ground had actually moved 15–25 px (the old GMC drifted up to **41 px**). Matching against a fixed keyframe keeps the ground error at **~1–4 px**.

</details>

<details>
<summary><b>🚪 Tripwire, dwell time & lane obstruction</b></summary>
<br/>

- **Tripwire** — a virtual vertical line; each track ID crossing it is counted once (`crossed_ids`) → entries.
- **Dwell time** — starts when a slot turns OCCUPIED with a given car ID, compared against the slot's `max_dwell_minutes` for overstay alerts.
- **Lane obstruction** — a car stopped inside a `lane_zone` for more than **2.5 s** raises an obstruction alert.

</details>

---

## 🚀 Quick start

```bash
# 1. Environment
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install lightgbm             # only for the ML collision mode
python tools/training/download_models.py   # aerial detector for the drone video

# 2. Dashboard
streamlit run app.py

# Optional: local AI assistant (free, offline). Install Ollama from ollama.com, then:
ollama pull qwen3.5:4b           # decisions on incidents, reports, questions on the history (🤖 Assistant IA)
# Optional: the public-domain CCTV crash used to test the AI alert check (preset j1)
curl -L -o data/raw_videos/jilin_cctv_collision_2025-03-11.webm "https://upload.wikimedia.org/wikipedia/commons/3/36/Jilin_Tonghua_car_rear-end_collision_accident%2C_2025-03-11.webm"

# 3. CLI — real video with a slot config
python main.py --source data/raw_videos/my_video.mp4 --config configs/drone_parking_lot.json --model yolov8n.pt

# 4. CLI — simulation scenario (1 to 4)
python main.py --scenario 3
```

### 🎥 Adding a video

**The two real-footage episodes** use free [Pexels](https://www.pexels.com/license/) videos. They are not in the
repository (too large): download the **4K** version and save it in the **project root** under exactly this name —
the slot maps and hand labels are made for these clips.

| Episode | Download | Save as |
|---|---|---|
| 🏬 Commercial lot (r1) | [pexels.com/video/14292633](https://www.pexels.com/video/14292633/) | `14292633_3840_2160_30fps.mp4` |
| 🚁 Drone's eye view (r2) | [pexels.com/video/4196207](https://www.pexels.com/video/4196207/) | `4196207-uhd_3840_2160_24fps.mp4` |

The drone episode also needs its detector: `python tools/training/download_models.py`. Then `streamlit run app.py`, open the
episode and press **Play**. The first play analyses the clip (a few minutes for 4K); every later play replays it at full speed.

**Your own video:**

1. In the dashboard, open **Your Footage** and drop the file (`.mp4`, `.avi` or `.mov`); it is copied to `data/temp/`.
2. Leave **Camera** on **Auto** and **Slot layout** on **🔍 Auto-detect from parked cars**, then press **Play**.
   Nothing else to set:
   - **Camera type.** It is guessed from the first frame: sky at the top of the image, or near cars much bigger
     than far ones, means *angled*; otherwise it is *top-down*. A toast shows the guess and why. Pick
     *Oblique / angled* or *Top-down drone* yourself if the guess is wrong.
   - **Slot map.** It is built for this video and saved in `data/cache/auto_slots/`. Later plays reuse it.
     On an angled camera the map has three kinds of slot:
     - `Slot_P*`: bays where a car stays parked;
     - `Slot_L*`: bays found from the **painted lines**, so empty bays are mapped too. The lines are traced
       every 2 s, so rows that only come into view as the drone moves are mapped as well. Rows can run at an
       angle to their lines. A painted row is kept only if at least 3 different cars were seen next to it,
       which drops rooftop units and fences;
     - `Slot_E*`: empty bays filled in from the gaps between parked cars in the same row.
   - **Full and empty spots.** Every frame, each slot is marked full (red) or free (green). The header shows
     *Places libres / Occupées*. A bay is full when a car is detected in it **or** when it doesn't look like
     empty asphalt (the colour of the inside of each bay is compared with the lot's asphalt). This counts parked
     cars the detector misses on a wide 4K view.
   - **4K footage.** Far cars are detected with native-resolution tiles. The tiled rows are found automatically
     and **follow the camera** as it moves. The slot map is also re-aligned on the parked cars in each frame, so it
     stays on the bays when the drone flies.
   - **Time.** The first play builds the map and analyses the clip: about 10 min for a 15 s 4K fly-over on a laptop
     CPU, with a progress bar. Every later play replays at full speed.
3. What auto-detect cannot do:
   - Bays with faded paint that never hold a car stay unmapped.
   - It may add a few false slots, and slots bigger than their neighbours (a roof or a bus seen as a car) are dropped.
   - A dark oil stain or a shadow inside an empty bay can make it read full.
   - On a fast fly-over, the map can still slip by part of a bay far from the start position.
   Fix the map by clicking on the video, then pick it as the slot layout:
   `python tools/mapping/edit_slots.py --video data/temp/my_video.mp4 --config data/cache/auto_slots/<map>.json`
   (4 left clicks add a slot, right click deletes one, `S` saves; copy the file to `configs/` to keep it).
4. "Lane blocked" alerts need a lane zone in the map (`lane_zones`); without one, real footage raises none.

**Live camera:** open **Live Webcam**; leave the source empty for the local webcam or paste an RTSP / HTTP stream URL.

Good test footage: a fixed camera or a drone hovering in place, daylight, the lot seen whole, cars at least ~30 px long
at 1280×720. Free sources: [Pexels](https://www.pexels.com/search/videos/parking%20lot/),
[Pixabay](https://pixabay.com/videos/search/parking%20lot/), [Mixkit](https://mixkit.co/free-stock-video/parking/).

<details>
<summary>🗺️ Defining parking slots for a new camera</summary>

1. Put a video in `data/raw_videos/`.
2. **Top-down / drone, mostly-full lot:** generate the map from the parked cars, then check the preview image:
   `python tools/mapping/auto_slots_from_detections.py --video data/raw_videos/my_video.mp4 --out configs/my_slots.json`
3. **Oblique / pole camera:** add one slot per parked car on top of any hand-traced bays (cars must stay still ≥ 0.5 s; mark roads or kiosks to ignore as `no_slot_zones` in the JSON):
   `python tools/mapping/auto_slots_oblique.py --video data/raw_videos/my_video.mp4 --base configs/my_slots.json --out configs/my_slots.json`
4. **Otherwise:** draw the slot polygons by hand with
   `python calibrate_slots.py --video data/raw_videos/my_video.mp4 --output configs/my_slots.json`.
5. Pass that JSON with `--config`.
</details>

<details>
<summary>🎓 Training the slot classifier on your camera</summary>

```bash
python src/slots/calibrate.py --source <video_or_rtsp_url> --output configs/my_cam.json
python tools/evaluation/label_slots_interactive.py --source <video_or_rtsp_url> --config configs/my_cam.json --out my_cam_labels.csv --every-sec 5
python tools/training/build_slot_dataset.py --source video --video <video_or_rtsp_url> --config configs/my_cam.json \
       --labels my_cam_labels.csv --group my_cam --out datasets/slots_mycam
python tools/training/finetune_slot_classifier.py --data datasets/slots_mycam --base runs/classify/train/weights/best.pt
```
</details>

<details>
<summary>💥 Retraining the collision model</summary>

```bash
python tools/training/simulate_trajectories.py      # → data/sim/trajectories.parquet
python tools/training/train_collision_model.py      # → models/collision_lgbm.txt + reports/collision_eval.md
```
</details>

<details>
<summary>📏 Measuring accuracy (occupancy & tracking)</summary>

**Occupancy:** label about 10 frames per video. Slots are drawn where the pipeline sees them,
following the camera; predictions are hidden so they can't bias you.

```bash
python tools/evaluation/label_slots_interactive.py --preset r2 --out data/gt/r2_occupancy.csv --every-sec 3
python tools/evaluation/eval_occupancy.py --preset r2 --labels data/gt/r2_occupancy.csv            # → reports/occupancy_eval_*.md
python tools/evaluation/eval_occupancy.py --preset r1 --labels data/gt/r1_occupancy.csv --modes rule cnn fusion
```

**Tracking:** box every vehicle in [CVAT](https://github.com/cvat-ai/cvat) (track mode interpolates
parked cars), export as *MOT 1.1* in the video's native resolution.

```bash
python tools/evaluation/eval_tracking.py --preset r1 --export-only     # optional: our tracks to import into CVAT and correct
python tools/evaluation/eval_tracking.py --preset r1 --gt data/gt/r1_gt.txt   # → reports/tracking_eval_*.md (MOTA, IDF1, IDSW)
```

Unlabelled cars count as false positives: label all of them, or limit the range with `--frames 0-149`.

⚠️ Always validate on a **different video / session / parking lot** than the one used for training — frames from the same clip are near-duplicates and give inflated scores.
</details>

<details>
<summary>📓 Notebooks</summary>

| Notebook | Content |
|---|---|
| `notebooks/01_Phase1_Simulation_Scenarios.ipynb` | The 4 simulated scenarios |
| `notebooks/02_Phase2_Camera_Motion_GMC.ipynb` | Camera-motion compensation experiments |
| `notebooks/03_Phase2_FineTuning_PKLot_Drone.ipynb` | Fine-tuning on PKLot / drone data |
| `notebooks/Smart_Parking_Tracking_Colab_Kaggle.ipynb` | Run the pipeline on Colab / Kaggle GPUs |
</details>

---

## 🧰 Tech stack

| Layer | Library | Used for |
|---|---|---|
| Detection / classification | **Ultralytics** (YOLOv8, YOLO11-cls) | vehicles, masks, slot crops |
| Tracking | **ByteTrack** (via Ultralytics, `lapx`) | persistent IDs |
| Vision | **OpenCV** | ORB, RANSAC homography, perspective warps, drawing |
| Deep learning | **PyTorch / torchvision** | inference backend, NMS across tiles |
| Geometry | **Shapely** · NumPy | polygon overlap, simulated contact labels |
| Tabular ML | **LightGBM** · pandas | collision / near-miss model |
| UI | **Streamlit** · Plotly | dashboard and charts |

---

## 🛣️ Roadmap

- [x] Aerial detector (geo-trax) + ByteTrack for drone footage (0 → ~220 of 241 slots correctly occupied)
- [x] Auto-generated slot map for the drone lot (241 slots, replaces the misaligned hand-drawn one)
- [x] Keyframe-based GMC (old frame-to-frame GMC drifted up to 41 px)
- [x] Top-down rules for straddling / near-miss / collision (swept-box time-to-contact)
- [x] Commercial-lot slots traced from the painted bay lines (18 angled bays) + oblique-camera rules (ground-band footprint, homography-stabilised speeds)
- [x] Auto slot map skips gaps that cross grass islands (no more phantom empty slots)
- [x] Whole commercial lot covered: 54 parked-car slots from `tools/mapping/auto_slots_oblique.py`, YOLO at 1280 px for the far rows
- [ ] Retrain the slot classifier on PKLot + CNRPark with a **held-out parking lot** for validation
- [x] Evaluation tooling: occupancy (accuracy, F1, count error) and tracking (MOTA, IDF1) + CI with 46 tests
- [x] Hand-labelled occupancy on both videos: drone 99.8 %, commercial lot 81.3 % → 87.2 % with far-band tiling ([📊 Results](#-results))
- [x] Label-free ID stability of parked cars; ghost-track fix: drone 89 % → 99.4 % keep one ID
- [ ] Tracking ground truth (CVAT) for MOTA / IDF1 numbers
- [ ] Commercial lot back row: occlusion between packed parked cars
- [ ] Port dwell time, tripwires and collision alerts onto the new base
- [ ] Real-footage demo GIF in this README
- [ ] Alerts export (CSV / webhook)
- [x] Event log (`data/events.db`) + local LLM assistant (Ollama `qwen3.5:4b`, free): French incident reports and questions on the history. The AI check of alerts is experimental and off by default ([findings](reports/llm_assistant_findings.md))
- [x] **LLM dispatcher (G4)**: the local model decides the priority (P1–P4) and the action for every incident by applying the lot's rulebook in plain French (`prompts/parking_policy.md`, editable in the dashboard, plus a « consigne du jour »). Right in 98 % of 56 real incidents ([eval](reports/llm_decision_eval.md))

---

## 📊 Results

Occupancy measured against hand-labelled frames ([`data/gt/`](data/gt)), with the same pipeline and
settings as the dashboard ([`tools/evaluation/eval_occupancy.py`](tools/evaluation/eval_occupancy.py); full reports in
[`reports/`](reports)). A slot counts as correct when its displayed state (occupied / free) matches the label.

| Video | Labelled checks | Accuracy | Precision | Recall | Occupied-count error |
|---|---|---|---|---|---|
| 🚁 Drone, top-down (235 slots, 11 frames) | 2,510 | **99.8 %** | 99.7 % | 100 % | +0.55 cars / frame |
| 🏬 Commercial lot, oblique (135 slots, 8 frames) | 812 | **87.2 %** | 98.6 % | 81.7 % | −11.5 cars / frame |

**Commercial lot, step by step** (rules mode):

| Change | Accuracy | Recall | Far third of the lot | Speed |
|---|---|---|---|---|
| `yolov8n-seg` on 720p frames | 81.3 % | 72.8 % | 61.9 % | 5.8 fps |
| `yolov8m-seg` (3× larger model) | 83.9 % | 76.7 % | 68.6 % | 4.7 fps |
| **`yolov8n-seg` + native-4K tiles over the far band** | **87.2 %** | **81.7 %** | **75.2 %** | 2.2 fps |

What the numbers say:
- **Near and mid-distance slots are right ~95 % of the time**; false alarms are rare on both videos
  (6 in 2,510 and 6 in 812 checks).
- **Far cars were the weak spot**: 92 of 115 missed occupied slots had *no detection at all* — those
  cars are ~20×15 px at the pipeline's 720p. A bigger model barely helps; running the detector on
  native-resolution tiles of the far band does (`far_band` in [`src/video/presets.py`](src/video/presets.py)).
- **What is left** is mostly the back row by the shops, where parked cars hide behind each other.
- **The CNN slot classifier does not transfer** to these cameras (60–91 % vs 87–99.8 % for the
  rules); the rules mode stays the default.
- The slot map covers 135 slots after 62 were added by hand with [`tools/mapping/edit_slots.py`](tools/mapping/edit_slots.py);
  the 73 automatic ones only existed where the detector already saw cars, which hid the far-row problem.

**Tracking: do parked cars keep one ID?** Full MOTA / IDF1 needs every car boxed in CVAT
(not done yet). Without it, [`tools/evaluation/eval_id_stability.py`](tools/evaluation/eval_id_stability.py) uses the occupancy
labels: a slot occupied in every labelled frame holds the same parked car, so each extra ID it gets is a
broken track.

| Video | Parked cars | Kept one ID | IDs per car | ID switches / car / min |
|---|---|---|---|---|
| Drone — before ghost fix | 178 | 89.3 % | 1.85 | 6.5 |
| **Drone** | 178 | **99.4 %** | **1.01** | **0.02** |
| Commercial lot (tiles) — before ghost fix | 24 | 79.2 % | 1.92 | 23.4 |
| **Commercial lot (tiles)** | 24 | **83.3 %** | **1.29** | **7.5** |

The "ID changes" were not lost tracks: every affected bay kept its real car's ID throughout, but
1–3-frame **ghost tracks** (a second, partial detection over the same car) briefly took the bay
over, because the engine credited a bay to whichever overlapping vehicle it checked last. Fixes:
the tracker hides tracks younger than 0.5 s that sit ≥ 60 % inside an established car, and a bay is
credited to the vehicle covering it most (with a bonus for the car already parked there).
Occupancy accuracy is unchanged on both videos.

To reproduce: `python tools/evaluation/eval_occupancy.py --preset r1 --labels data/gt/r1_occupancy.csv`
(add `--far-band off` for the "before" row).

---

## 🧪 Tests

```bash
pytest tests/
```

The tests need no GPU, weights or videos; CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs them with `ruff` on Python 3.10 and 3.12 at every push.

| File | Covers |
|---|---|
| [`test_spatial_engine.py`](tests/test_spatial_engine.py) | Occupancy hysteresis (exact hold / release frame), dropout tolerance, dwell time, out-of-view slots, straddling (stopped vs driving, 0.5 s hold, top-down vs oblique sampling), mask overlap, lane obstruction, tripwire, near-miss → collision ordering, oblique same-depth gate, slow-creep and parked-pair silence, swept-box time-to-overlap |
| [`test_motion_compensator.py`](tests/test_motion_compensator.py) | GMC recovers a known camera pan, accumulates 1 px/frame drift against the keyframe, survives a black frame; slot warping and out-of-view flags |
| [`test_metrics.py`](tests/test_metrics.py) | Accuracy / F1 / count error; IoU; MOTA, IDF1, ID switches, FP/FN on hand-checked cases; MOT file round trip with 4K ↔ 720p scaling |
| [`test_eval_occupancy.py`](tests/test_eval_occupancy.py) | Label scoring, skipped out-of-view labels |
| [`test_replay_cache.py`](tests/test_replay_cache.py) | Record / replay round trip, abort, corrupt index, pruning, cache key invalidation |
| [`test_incident_log.py`](tests/test_incident_log.py) | Dashboard incident board: one row per incident, dropout merging, real start time of held alerts, counts, clock format |
| [`test_features.py`](tests/test_features.py) | Trajectory math: TTC for head-on / parallel / stationary pairs, closed form, reversing |

Each rule test was checked by breaking the rule on purpose and confirming the test fails.

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c5364,50:203a43,100:0f2027&height=100&section=footer" />
</p>
