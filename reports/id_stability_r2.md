# Track ID stability of parked cars

- Video: `4196207-uhd_3840_2160_24fps.mp4` · model `models/geotrax_yolov8s_1920.pt` · conf 0.25 · imgsz 640 · aerial
- Parked cars: slots labelled occupied in every frame of `data/gt/r2_occupancy.csv`

| parked cars | kept one ID | mean IDs per car | ID switches / car / min | frames with the car tracked | never tracked |
|---|---|---|---|---|---|
| 178 | 99.4% | 1.01 | 0.02 | 100.0% | 0 |

A parked car should keep one ID; every extra ID is a track that broke and restarted.

Most IDs: slot 75 (2 IDs)
