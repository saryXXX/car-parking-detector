# Collision / near-miss model evaluation
Trained on `data/sim/trajectories_v3.parquet` (v3: smoothed velocity, runtime-style heading, parked pairs 2.4-8 m apart), 1380990 train rows, 338692 held-out-range rows, 144516 random-val rows.
Features used (metric simulator only; `overlap_iou` from the full F1 spec needs real pixel boxes and is added at runtime integration, not here).

## Held-out parameter range (B_speed>5)

### LightGBM
```
              precision    recall  f1-score   support

      NORMAL       1.00      0.91      0.95    322914
   NEAR_MISS       0.19      0.55      0.28      8342
   COLLISION       0.30      0.76      0.43      7436

    accuracy                           0.90    338692
   macro avg       0.50      0.74      0.56    338692
weighted avg       0.96      0.90      0.93    338692

```
Confusion matrix (rows=true, cols=pred, order NORMAL/NEAR_MISS/COLLISION):
```
[[295324  17704   9886]
 [   329   4548   3465]
 [   238   1543   5655]]
```
Mean lead time before t_event: 0.87 s

### Rule (ported to metres)
```
              precision    recall  f1-score   support

      NORMAL       0.95      1.00      0.97    322914
   NEAR_MISS       0.17      0.04      0.07      8342
   COLLISION       0.13      0.00      0.00      7436

    accuracy                           0.95    338692
   macro avg       0.42      0.35      0.35    338692
weighted avg       0.92      0.95      0.93    338692

```
Confusion matrix (rows=true, cols=pred, order NORMAL/NEAR_MISS/COLLISION):
```
[[321420   1390    104]
 [  7980    342     20]
 [  7171    247     18]]
```
Mean lead time before t_event: -0.40 s

## Random validation split

### LightGBM
```
              precision    recall  f1-score   support

      NORMAL       1.00      0.94      0.97    141279
   NEAR_MISS       0.13      0.73      0.22      1258
   COLLISION       0.34      0.74      0.46      1979

    accuracy                           0.94    144516
   macro avg       0.49      0.80      0.55    144516
weighted avg       0.98      0.94      0.96    144516

```
Confusion matrix (rows=true, cols=pred, order NORMAL/NEAR_MISS/COLLISION):
```
[[133010   5676   2593]
 [    40    919    299]
 [    32    488   1459]]
```
Mean lead time before t_event: 0.88 s

### Rule (ported to metres)
```
              precision    recall  f1-score   support

      NORMAL       0.98      0.95      0.96    141279
   NEAR_MISS       0.01      0.03      0.01      1258
   COLLISION       0.01      0.00      0.00      1979

    accuracy                           0.93    144516
   macro avg       0.33      0.33      0.33    144516
weighted avg       0.96      0.93      0.94    144516

```
Confusion matrix (rows=true, cols=pred, order NORMAL/NEAR_MISS/COLLISION):
```
[[134470   6474    335]
 [  1218     37      3]
 [  1900     75      4]]
```
Mean lead time before t_event: -0.43 s

## Feature importance (top 6, gain)
- `v_close`: 9058743
- `d`: 4665233
- `speed_b`: 2692930
- `ttc_min_1s`: 2039760
- `speed_a`: 1522622
- `heading_rel`: 698710
