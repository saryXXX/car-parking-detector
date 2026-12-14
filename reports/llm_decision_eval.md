# LLM dispatcher (G4): does it apply the rulebook?

Model `qwen3.5:4b`, temperature 0. 38 tuning cases per run (the prompts were adjusted while looking at these), 34 fresh cases (never used for tuning). Expected decisions from `reference()` in this script.

## Tuning cases

### Rulebook as shipped

- Model alone (rule + priority + action as written): **33/38** (87 %)
- After the application's checks (outcome of the cited rule, collision safety): **38/38** (100 %)
- Time per decision: median 2.3 s, max 5.0 s

| Incident | Correct |
|---|---|
| COLLISION | 6/6 |
| NEAR_MISS | 6/6 |
| OBSTRUCTION | 16/16 |
| STRADDLE | 10/10 |

### Changed rulebook (10 s / 60 s / 70 %)

- Model alone (rule + priority + action as written): **34/38** (89 %)
- After the application's checks (outcome of the cited rule, collision safety): **38/38** (100 %)
- Time per decision: median 2.3 s, max 3.0 s

| Incident | Correct |
|---|---|
| COLLISION | 6/6 |
| NEAR_MISS | 6/6 |
| OBSTRUCTION | 16/16 |
| STRADDLE | 10/10 |

### Rulebook + consigne du jour (deliveries)

- Model alone (rule + priority + action as written): **31/38** (82 %)
- After the application's checks (outcome of the cited rule, collision safety): **37/38** (97 %)
- Time per decision: median 3.1 s, max 5.2 s

| Incident | Correct |
|---|---|
| COLLISION | 6/6 |
| NEAR_MISS | 6/6 |
| OBSTRUCTION | 15/16 |
| STRADDLE | 10/10 |

Errors:

| Facts | Expected | Got | Justification |
|---|---|---|---|
| OBSTRUCTION, 12.0 s, occ 60, , 0 earlier | CONSIGNE · False · P4 · classer_sans_suite | R8 · False · P4 · classer_sans_suite | durée 12 s : 12 < 30 / L'obstruction dure seulement 12 secondes, ce qui est inférieur au seuil de 30 secondes défini pour la règle R8. Le véhicule n'a aucun incident précédent. |

## Fresh cases (written after tuning round 1; their errors drove round 2)

### Fresh cases, rulebook as shipped

- Model alone (rule + priority + action as written): **29/34** (85 %)
- After the application's checks (outcome of the cited rule, collision safety): **34/34** (100 %)
- Time per decision: median 2.5 s, max 3.0 s

| Incident | Correct |
|---|---|
| COLLISION | 6/6 |
| NEAR_MISS | 6/6 |
| OBSTRUCTION | 12/12 |
| STRADDLE | 10/10 |

### Fresh cases + another consigne (open day: straddling = warning)

- Model alone (rule + priority + action as written): **32/34** (94 %)
- After the application's checks (outcome of the cited rule, collision safety): **34/34** (100 %)
- Time per decision: median 3.3 s, max 4.1 s

| Incident | Correct |
|---|---|
| COLLISION | 6/6 |
| NEAR_MISS | 6/6 |
| OBSTRUCTION | 12/12 |
| STRADDLE | 10/10 |

## Final cases (written after the last prompt change, run once)

### Final cases, rulebook as shipped

- Model alone (rule + priority + action as written): **26/34** (76 %)
- After the application's checks (outcome of the cited rule, collision safety): **34/34** (100 %)
- Time per decision: median 2.4 s, max 2.8 s

| Incident | Correct |
|---|---|
| COLLISION | 6/6 |
| NEAR_MISS | 6/6 |
| OBSTRUCTION | 12/12 |
| STRADDLE | 10/10 |

### Final cases + another consigne (roadworks: blocked lane ≥ 60 s = agent)

- Model alone (rule + priority + action as written): **25/34** (74 %)
- After the application's checks (outcome of the cited rule, collision safety): **33/34** (97 %)
- Time per decision: median 3.5 s, max 4.1 s

| Incident | Correct |
|---|---|
| COLLISION | 6/6 |
| NEAR_MISS | 6/6 |
| OBSTRUCTION | 11/12 |
| STRADDLE | 10/10 |

Errors:

| Facts | Expected | Got | Justification |
|---|---|---|---|
| OBSTRUCTION, 2.0 s, occ 88, , 2 earlier | R8 · True · P3 · surveiller | CONSIGNE · False · P2 · envoyer_agent | Consigne : durée >= 60 s. Incident : 2.0 s (soit 120 s). Condition : 120 >= 60. La condition est remplie. / Consigne du jour appliquée : Consigne : durée >= 60 s. Incident : 2.0 s (soit 120 s). Condition : 120 >= 60. La condition est remplie. |

## Real incidents recorded from our videos (`real_eval.db`)

### 56 real incidents, rulebook as shipped

- Model alone (rule + priority + action as written): **44/56** (79 %)
- After the application's checks (outcome of the cited rule, collision safety): **55/56** (98 %)
- Time per decision: median 2.5 s, max 2.8 s

| Incident | Correct |
|---|---|
| OBSTRUCTION | 15/15 |
| NEAR_MISS | 38/39 |
| STRADDLE | 2/2 |

Errors:

| Facts | Expected | Got | Justification |
|---|---|---|---|
| NEAR_MISS, 0.1 s, occ 94, passage probable, 1 earlier | R4 · False · P4 · classer_sans_suite | R3 · False · P2 · envoyer_agent | Incident NEAR_MISS avec contrôle géométrique « passage probable » et occupation 94 % ≥ 85 %. / Le véhicule présente un risque d'accrochage réel (NEAR_MISS) confirmé par le contrôle géométrique (« passage probable »). La récidive n'est pas atteinte car il n'y a qu'un seul incident précédent pour ce véhicule. |
