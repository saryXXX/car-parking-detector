# Règlement d'exploitation du parking : décisions sur les incidents

Chaque incident reçoit **une priorité** et **une action**.

Priorités : `P1` urgence · `P2` haute · `P3` normale · `P4` basse.

Actions :
- `intervention_immediate` : un agent se rend sur place tout de suite, les secours si besoin ;
- `envoyer_agent` : un agent passe voir dès que possible ;
- `avertissement` : message au conducteur (panneau, haut-parleur, ticket) ;
- `surveiller` : un opérateur regarde les images, sans déplacement ;
- `classer_sans_suite` : rien à faire.

**Récidive** : le véhicule est en récidive quand `autres_incidents_du_vehicule` vaut 2 ou plus.
Seules les règles qui ont une ligne « En récidive » en tiennent compte ; pour les autres, la
récidive ne change rien.

## Règles

**R1 · Collision confirmée.** Incident `COLLISION` et contrôle géométrique « trajectoire de contact possible ».
→ `P1`, `intervention_immediate`.
Cette règle n'a pas de ligne « En récidive ».

**R2 · Collision non confirmée.** Incident `COLLISION` et contrôle géométrique « passage probable ».
→ `P3`, `surveiller`.
Cette règle n'a pas de ligne « En récidive ».

**R3 · Risque d'accrochage réel.** Incident `NEAR_MISS` et contrôle géométrique « trajectoire de contact possible ».
→ `P2`, `envoyer_agent`.
Cette règle n'a pas de ligne « En récidive ».

**R4 · Faux risque d'accrochage.** Incident `NEAR_MISS` et contrôle géométrique « passage probable ».
→ `P4`, `classer_sans_suite`.
Cette règle n'a pas de ligne « En récidive ».

**R5 · Contrôle indisponible.** Incident `COLLISION` ou `NEAR_MISS` et contrôle géométrique « non disponible ».
→ `P3`, `surveiller`.
Cette règle n'a pas de ligne « En récidive ».

**R6 · Voie bloquée longtemps.** Incident `OBSTRUCTION` et durée de 120 s ou plus.
→ `P2`, `envoyer_agent`.
En récidive → `P1`, `envoyer_agent`.

**R7 · Voie bloquée un moment.** Incident `OBSTRUCTION` et durée de 30 s ou plus, mais de moins de 120 s.
→ `P3`, `avertissement`.
En récidive → `P2`, `avertissement`.

**R8 · Arrêt bref.** Incident `OBSTRUCTION` et durée de moins de 30 s.
→ `P4`, `classer_sans_suite`.
En récidive → `P3`, `surveiller`.

**R9 · À cheval sur deux places, parking chargé.** Incident `STRADDLE` et occupation de 85 % ou plus.
→ `P3`, `avertissement`.
En récidive → `P2`, `avertissement`.

**R10 · À cheval sur deux places, parking peu chargé.** Incident `STRADDLE` et occupation de moins de 85 %, ou « inconnue ».
→ `P4`, `surveiller`.
En récidive → `P3`, `surveiller`.

**AUTRE · Cas non prévu.** Aucune règle ne correspond.
→ `P3`, `surveiller`.
