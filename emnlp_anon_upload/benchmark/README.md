# Benchmark Query Filtering: 100 → 91

## Overview
We generated 100 benchmark queries with GPT-4o (`07_gen_benchmark.py`) and manually filtered to 91 through a single review pass. This document records the exact queries removed and the rationale.

## Summary
| Stage | Count |
|---|---|
| GPT-4o first-pass generation | 100 |
| Removed as semantic duplicates | 8 |
| Removed for missing worldview tag | 1 |
| **Final benchmark** | **91** |

## Part A: Semantic duplicates removed (8)
Queries were judged semantic duplicates when the same underlying intent was expressed through minor surface variation. For each duplicate cluster, we kept the earliest-generated member and removed the rest.

| Cluster (intent) | Kept | Removed |
|---|---|---|
| Humor / something to laugh at | `main_049` | `main_010`, `main_100` |
| Magical / warm fantasy | `main_014` | `main_020`, `main_033` |
| Identical text duplicate | `main_015` | `main_039` |
| Small everyday happiness | `main_071` | `main_045`, `main_095` |
| Pushback against a difficult superior | `main_017` | `main_094` |

**Total removed in Part A: 8**

## Part B: Missing worldview annotation (1)
One query lacked the `worldview` field (`일상` / `환상`) after GPT-4o generation. It was removed to keep the benchmark schema consistent for downstream tag-match evaluation.

| ID | Query (Korean) | Note |
|---|---|---|
| `main_021` | 요즘 뭐 읽을 거 없나 | open-ended, no worldview emitted |

**Total removed in Part B: 1**

## Final Distribution (N=91)
| Dimension | Count |
|---|---|
| **Specificity** | high=56, medium=29, low=6 |
| **Category** | emotion=37, narrative=26, composite=24, atypical=4 |
| **Worldview** | 일상=78, 환상=13 |

## Notes on Category Imbalance
The atypical category (n=4) and the low-specificity bucket (n=6) ended up sparse because GPT-4o, despite explicit prompting, preferred well-formed declarative queries over colloquial or fragmented phrasings. We report this as a benchmark limitation rather than force-generate additional queries, since such post-hoc padding could introduce systematic bias.

## Reproducibility Note
The manual filtering recorded in this README is a one-time curation decision, not an automated pipeline step. The full per-query removal log (`benchmark_filter_log.json`), the raw 100-query output (`benchmark_main_100.json`), and the final 91-query file (`benchmark_main_final.json`) are all retained for full transparency.
