# Track ID stability of parked cars

- Video: `4196207-uhd_3840_2160_24fps.mp4` · model `models/geotrax_yolov8s_1920.pt` · conf 0.25 · imgsz 640 · aerial
- Parked cars: slots labelled occupied in every frame of `data/gt/r2_occupancy.csv`

| parked cars | kept one ID | mean IDs per car | ID switches / car / min | frames with the car tracked | never tracked |
|---|---|---|---|---|---|
| 178 | 89.3% | 1.85 | 6.52 | 100.0% | 0 |

A parked car should keep one ID; every extra ID is a track that broke and restarted.

Most IDs: slot 104 (18 IDs), slot 229 (17 IDs), slot 58 (13 IDs), slot 75 (13 IDs), slot 210 (12 IDs), slot 191 (11 IDs), slot 200 (11 IDs), slot 209 (10 IDs), slot 66 (9 IDs), slot 190 (9 IDs)
