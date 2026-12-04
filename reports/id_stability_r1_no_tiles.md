# Track ID stability of parked cars

- Video: `14292633_3840_2160_30fps.mp4` · model `yolov8n-seg.pt` · conf 0.25 · imgsz 1280 · oblique
- Parked cars: slots labelled occupied in every frame of `data/gt/r1_occupancy.csv`

| parked cars | kept one ID | mean IDs per car | ID switches / car / min | frames with the car tracked | never tracked |
|---|---|---|---|---|---|
| 24 | 87.5% | 1.79 | 13.14 | 97.6% | 0 |

A parked car should keep one ID; every extra ID is a track that broke and restarted.

Most IDs: slot 45 (11 IDs), slot 20 (6 IDs), slot 50 (5 IDs)
