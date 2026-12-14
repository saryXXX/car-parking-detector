"""
Ground-plane homography (image -> metres) from painted bays of known size.

A double row of perpendicular bays gives many points with known ground positions: the
front row (here A1..A9) and the back row (B1..B9) share their middle line, every bay is
W x L metres (UK standard 2.4 x 4.8). The fit is checked by fitting on one row and
predicting the other row's corners.

Polygon corner order expected (as traced by tools/trace_bays / the slot editor):
  front row bay i: [middle i-1, middle i, outer i, outer i-1]
  back  row bay i: [outer i-1, outer i, middle i, middle i-1]

    python tools/mapping/calibrate_ground.py --config configs/commercial_parking_zones.json
    python tools/mapping/calibrate_ground.py --config ... --write      # store it in the config
    python tools/mapping/calibrate_ground.py --config ... --preview out.jpg --video 14292633_3840_2160_30fps.mp4
"""

import argparse
import json
import sys

import cv2
import numpy as np


# Pairs the corners of front/back-row bays (A*/B*) with their known ground positions in metres; returns img, gnd, row.
def bay_points(slots, front="A", back="B", width=2.4, length=4.8):
    img, gnd, row = [], [], []
    for s in slots:
        name = s["name"].split("_")[-1]
        if not (name[:1] in (front, back) and name[1:].isdigit()):
            continue
        i, poly = int(name[1:]), s["polygon"]
        if len(poly) != 4:
            continue
        if name[0] == front:
            g = [((i - 1) * width, 0), (i * width, 0), (i * width, length), ((i - 1) * width, length)]
        else:
            g = [((i - 1) * width, -length), (i * width, -length), (i * width, 0), ((i - 1) * width, 0)]
        img += poly
        gnd += g
        row += [name[0]] * 4
    return np.float64(img), np.float64(gnd), np.array(row)


# Fits the image-to-metres homography by least squares and normalises it so H[2,2] = 1.
def fit(img, gnd):
    H, _ = cv2.findHomography(img, gnd, 0)
    return H / H[2, 2]


# Returns the per-point distance in metres between projected image corners and their true ground positions.
def errors(H, img, gnd):
    q = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H).reshape(-1, 2)
    return np.hypot(*(q - gnd).T)


# CLI: fits the ground homography, cross-checks row vs row, optionally draws a grid preview and saves it to the config.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--front", default="A")
    ap.add_argument("--back", default="B")
    ap.add_argument("--bay", nargs=2, type=float, default=(2.4, 4.8), metavar=("WIDTH", "LENGTH"))
    ap.add_argument("--write", action="store_true", help="Store the homography in the config")
    ap.add_argument("--preview", help="Write frame 0 with a projected ground grid (needs --video)")
    ap.add_argument("--video")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    img, gnd, row = bay_points(cfg["slots"], args.front, args.back, *args.bay)
    if len(img) < 8 or len(set(row)) < 2:
        sys.exit("error: need bays in both rows")
    H = fit(img, gnd)
    e = errors(H, img, gnd)
    print(f"{len(img)} corners: mean error {e.mean():.2f} m, max {e.max():.2f} m")
    checks = []
    for a, b in ((args.front, args.back), (args.back, args.front)):
        eb = errors(fit(img[row == a], gnd[row == a]), img[row == b], gnd[row == b])
        checks.append(eb.mean())
        print(f"fit on row {a}, predict row {b}: mean {eb.mean():.2f} m, max {eb.max():.2f} m")

    if args.preview and args.video:
        cap = cv2.VideoCapture(args.video)
        ok, frame = cap.read()
        frame = cv2.resize(frame, (1280, 720))
        Hi = np.linalg.inv(H)
        for x in np.arange(-60, 61, args.bay[0]):
            ys = np.linspace(-60, 40, 200)
            p = cv2.perspectiveTransform(np.c_[np.full_like(ys, x), ys].reshape(-1, 1, 2), Hi).reshape(-1, 2)
            cv2.polylines(frame, [p[(p[:, 1] > 0) & (p[:, 1] < 720)].astype(np.int32)], False, (0, 200, 255), 1)
        for y in np.arange(-60, 41, args.bay[1]):
            xs = np.linspace(-60, 60, 200)
            p = cv2.perspectiveTransform(np.c_[xs, np.full_like(xs, y)].reshape(-1, 1, 2), Hi).reshape(-1, 2)
            cv2.polylines(frame, [p[(p[:, 1] > 0) & (p[:, 1] < 720)].astype(np.int32)], False, (255, 80, 255), 1)
        cv2.imwrite(args.preview, frame)
        print(f"preview: {args.preview}")

    if args.write:
        cfg["ground_homography"] = {
            "image_to_metres": [[round(float(v), 10) for v in r] for r in H],
            "image": "frame 0 at 1280x720 (same coordinates as the slot polygons)",
            "method": f"tools/mapping/calibrate_ground.py: corners of the painted bays {args.front}*/{args.back}*, "
                      f"bay {args.bay[0]} m x {args.bay[1]} m",
            "check": f"fit on one row, predict the other: mean corner error "
                     f"{min(checks):.2f}-{max(checks):.2f} m",
        }
        with open(args.config, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        print(f"written to {args.config}")


if __name__ == "__main__":
    main()
