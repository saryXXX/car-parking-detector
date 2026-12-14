# LLM alert review (G1) evaluation

- Model `qwen3.5:4b` via Ollama · images: one strip of 5 crops
- Events: `data/events_eval.db` · labels: `data/gt/llm_review_labels.csv` (42 alerts)
- Mean time per review: 3.7 s

| | |
|---|---|
| False alarms correctly tagged | **3 / 40** |
| Real alerts confirmed | **2 / 2** |
| Real alerts wrongly called false alarm (costly) | **0 / 2** |
| Uncertain or failed | 0 |

Confusion (rows = hand label, columns = LLM):

| true \ LLM | collision | near_miss | false_alarm | uncertain | failed |
|---|---|---|---|---|---|
| collision | 0 | 1 | 0 | 0 | 0 |
| near_miss | 0 | 1 | 0 | 0 | 0 |
| false_alarm | 0 | 37 | 3 | 0 | 0 |
