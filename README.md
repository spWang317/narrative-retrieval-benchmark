# Flash Fiction Retrieval: Plot Structure Study

This repository contains the code, data, and benchmark for our ARR submission on whether explicit plot structure annotations (Freytag's 5-act and Giseungjeongyeol's 4-part) improve neural retrieval for Korean flash fiction.

## Quick Reproduction (no API key, no raw text)

The statistical tables in the paper are recomputed from the released files alone:

```bash
pip install -r requirements.txt
python src/13_final_analysis.py                  # main paired tests (Appendix Table 8; P@3 levels in Table 11)
python src/33_label_control_analyze.py           # label-removed control (Appendix I)
python src/36_analyze_rendering.py full_text     # judge-rendering sensitivity (Appendix J)
python src/36_analyze_rendering.py tags_only
python src/37_query_subgroup.py                  # query-subgroup re-analysis (Appendix K)
python src/38_tag_validation_stats.py            # human tag validation (Appendix L)
python src/42_tagmatch_qwen.py                   # tag re-extraction: agreement and P@3 (Appendix M)
python src/36_analyze_rendering.py qwen_tags --judge-file results/judge_rendering_qwen_tags_20260917.json --out-prefix results/analysis_rendering_qwen_tags_20260917
```

## Pipeline Overview

The full pipeline runs in 17 numbered scripts (`src/00` through `src/16`), each documented below, plus two supplementary analysis scripts (`src/17`, `src/30`), seven stage-level / open-judge scripts (`src/18`–`src/24`, Stage 9), five summarizer-replication scripts (`src/25`–`src/29`, Stage 10), eight scripts for the label-removed control, judge-rendering sensitivity, query-subgroup and tag-validation analyses (`src/31`–`src/38`, Stages 11–13), and five scripts for the open-weight tag re-extraction (`src/39`–`src/43`, Stage 14). Expected total runtime on the full corpus: ~14 hours for Stages 1–8 (dominated by Solar API calls during tagging/DB construction and Claude API calls during judgment across all three retrieval systems, plus ~1 hour for the cross-encoder reranking check), plus ~1 hour of GPU time for Stage 9 (stage-level embedding + open-judge), ~8 GPU-hours for Stage 10 (full-corpus re-summarization), ~1 CPU-hour for the mE5 re-encoding in Stage 11, and ~2 hours of Claude API calls for the two judge-rendering variants in Stage 12; the Stage 11–13 analysis scripts (`src/33`, `src/36`–`src/38`) run in minutes from released files (`src/34` needs the withheld summaries). Stage 14 needs ~1 GPU-hour for the re-extraction (`src/40`) and ~1 hour of Claude API calls for the re-judging (`src/43`); its analyses (`src/41`, `src/42`, `src/36`) run from released files.

## Folder Structure

Tags: **[R]** = released in the public repo, **[W]** = withheld (not in the public repo). See [Data Availability](#data-availability) below for rationale.

```
narrative_retrieval_benchmark/
├── src/                             # 44 numbered pipeline scripts (00–43)    [R]
├── .env.example                     # API key names to copy into .env         [R]
├── benchmark/
│   ├── benchmark_main_100.json      # GPT-4o first-pass 100 queries           [R]
│   ├── benchmark_main_final.json    # filtered 91 queries used in experiments [R]
│   ├── benchmark_robust_30.json     # paraphrase variants for robustness spot-checks [R]
│   └── README.md                    # query filtering rationale + removed IDs [R]
├── data/
│   ├── raw/data.csv                 # 2,921 raw flash fiction works           [W] (full text, copyright)
│   ├── processed/                   # filtered + tagged CSVs                  [W] (retain full text column)
│   ├── public/data_public.csv       # text-stripped metadata + tags + one-line summary for 2,558 works [R]
│   └── book_list_summary.csv        # per-book metadata (title, author, publisher, pub_year, isbn, country) for the 133 purchased books; 126 of them contribute works to the filtered corpus [R]
├── chroma_db_solar/                 # Solar embedding DB (5 conditions × 2,558 works) [W] (regenerable via 05_build_db_solar.py)
├── chroma_db_e5/                    # multilingual-E5 embedding DB            [W] (regenerable via 06_build_db_e5.py)
├── results/                         # retrieval + judge + statistical analyses [R]
├── human_annotation_3sys/           # 3-system blind human annotation (900 judgments + 90 duplicates) [R]
└── human_tag_validation/            # author's labels for 60 works (tags, schema fit, summary fidelity) + summary stats [R]
```

## Pipeline Scripts

### Stage 1: Corpus Preparation

**`00_preprocess.py`** — Filter raw corpus
- Input: `data/raw/data.csv` (2,921 works)
- Output: `data/processed/data_filtered.csv` (2,558 works)
- Filter: joint p5–p95 on sentence count AND character count
- Sentence splitting: `kss` library (mecab backend, pecab fallback)

### Stage 2: Annotation

**`01_tag_base.py`** — Tag worldview / narrative / emotion / one-line summary
- Model: `solar-pro2`, temperature=0.3
- Closed vocabularies: 2 worldview, 6 narrative types (≤2 per work), 10 emotions (≤2 per work)
- One-line summary: the prompt asks for ≤20 Korean characters; realized lengths in `data/public/data_public.csv` are mean 20, max 44 (40% exceed 20)
- Output: `data/processed/data_tagged.csv`

**`02_tag_giseungjeongyeol.py`** — Tag 4-part East Asian structure (기/승/전/결)
- Model: `solar-pro2`, temperature=0.2
- Validation: each of 4 stages must be ≥3 characters
- Output: `data/processed/data_giseungjeongyeol_tagged.csv`

**`03_tag_freytag.py`** — Tag 5-act Western structure (발단/상승/절정/하강/결말)
- Model: `solar-pro2`, temperature=0.2
- Validation: each of 5 stages must be ≥3 characters
- Output: `data/processed/data_freytag_tagged.csv`

**`04_tag_flat.py`** — Tag unstructured prose summary (control for conditions D/E)
- Model: `solar-pro2`, temperature=0.2
- Validation: 50–500 chars, structural markers (e.g., "발단:", "1.") rejected on retry
- Output: `data/processed/data_flat_tagged.csv`

### Stage 3: Retrieval Index Construction

**`05_build_db_solar.py`** — Build Solar embedding DB (5 conditions A–E)
- Model: `solar-embedding-1-large-passage` (doc), `solar-embedding-1-large-query` (query)
- 5 conditions: A=full, B=one-line, C=flat, D=Freytag, E=Giseungjeongyeol
- Conditions C/D/E all prepend the one-line summary as prefix
- Document truncation: 7,500 characters

**`06_build_db_e5.py`** — Build multilingual-E5 embedding DB
- Model: `intfloat/multilingual-e5-large` (local GPU)
- Same 5 conditions; `passage:` / `query:` prefixes
- `normalize_embeddings=True`, batch_size=16
- Document truncation: 2,000 characters (within 512-token limit)

**BM25 index** is built inline in `10_retrieval_bm25.py` (no separate DB — `rank_bm25` tokenizes on the fly). Document truncation: 7,500 characters to match Solar.

### Stage 4: Benchmark

**`07_gen_benchmark.py`** — Generate benchmark queries with GPT-4o
- Model: `gpt-4o-2024-11-20`, temperature=0.8
- 100 queries in 4 batches of 25
- Categories: emotion / narrative / compound / atypical
- Specificity: high / medium / low
- Output: `benchmark/benchmark_main_100.json`

**Manual filtering (100 → 91):** See `benchmark/README.md` for removed-ID list and rationale. Final: `benchmark/benchmark_main_final.json`.

### Stage 5: Retrieval Evaluation

**`08_retrieval_solar.py`** — Solar retrieval (91 queries × 5 conditions)
**`09_retrieval_e5.py`** — multilingual-E5 retrieval (same)
**`10_retrieval_bm25.py`** — BM25 baseline (`rank_bm25 BM25Okapi`, k1=1.5, b=0.75)

All three systems use pure cosine similarity (or BM25 score) — no hybrid weighting, no reranking, no query reformulation. Each produces a `results/retrieval_{system}_n91_*.json` file containing top-10 retrieval results per (query, condition) pair.

### Stage 6: Judgment

**`11_llm_judge.py`** — Claude as relevance judge, run separately for each retrieval system
- Judge model: `claude-sonnet-4-5`
- Single-turn JSON evaluation (1–10 integer score + one-sentence reasoning + confidence label)
- Input: a retrieval results file; output: a judge results file
- Per run: 91 queries × 5 conditions × top-3 = 1,365 pairs per system
- Across all three systems: **4,095 calls total; 4,069 valid judgments** (Solar 1,357 / mE5 1,361 / BM25 1,351). The 26 missing pairs (8 / 4 / 14) are judge API rate-limit failures (HTTP 429), recorded verbatim in each judge file's `failures` array; every retriever returned three candidates in every (query, condition) cell, and no query is lost (each affected cell keeps two of its three judgments).

The judge is run three times — once for each retrieval system — with a distinct `--tag` so the outputs land in separate files:

```bash
# Solar judge
python src/11_llm_judge.py \
    --retrieval_results results/retrieval_full_n91_pure_<TS>.json \
    --tag judge_full_n91 \
    --out_dir results/

# mE5 judge
python src/11_llm_judge.py \
    --retrieval_results results/retrieval_e5_n91_<TS>.json \
    --tag judge_full_n91_e5 \
    --out_dir results/

# BM25 judge
python src/11_llm_judge.py \
    --retrieval_results results/retrieval_bm25_n91_<TS>.json \
    --tag judge_full_n91_bm25 \
    --out_dir results/
```

**`12_human_annotation_3sys.py`** — Human annotation interface (3-system blind)
- Single annotator, system-blind across Solar / mE5 / BM25
- 900 judgments (300 per system × 3 systems) + 90 duplicate pairs (30 per system) interleaved
- Intra-annotator Pearson r = 0.769 pooled across 90 duplicate pairs (per-system: Solar 0.635, mE5 0.817, BM25 0.746)
- Used to validate the LLM judge; not a primary evaluation signal
- Modes: `--prepare` (build annotation tasks), `--annotate` (interactive scoring), `--analyze` (compute intra-annotator and judge–human correlations)
- Output: `human_annotation_3sys/annotation_tasks.json`, `human_annotation_3sys/annotations.json`

### Stage 7: Statistical Analysis

**`13_final_analysis.py`** — Per-system paired tests + effect sizes across all three retrieval systems
- Loads all three judge files (Solar, mE5, BM25) and all three retrieval files
- Paired two-sided t-tests on per-query mean judge scores (n=91) across 6 key contrasts (E–D, E–C, D–C, B–A, C–A, C–B), **per system** rather than pooled
- Cohen's d per contrast; bootstrap 95% CIs
- Cross-system consistency check for cultural null (E–D) and compression effect (B–A, C–A, C–B)
- Produces `results/final_summary_<TS>.json` with all per-system numerical results

### Stage 8: Reranking Robustness (Appendix G)

**`14_reranker.py`** — Cross-encoder rerank top-10 → top-3
- Model: `dragonkue/bge-reranker-v2-m3-ko` (278M-parameter Korean cross-encoder)
- Input: `results/retrieval_{system}_*.json` (top-10 per query × condition pair)
- Output: `results/retrieval_{system}_reranked_<TS>.json`
- Each condition reranks against the same document representation used at first stage
- Local GPU; batch_size=64; runs all three systems by default

**`15_judge_reranked.py`** — Claude judge on reranked top-3
- Reuses original judge scores when the (query, doc) pair is already judged
- Fresh API calls only for newly-promoted candidates (~60% of the 4,095 pairs)
- Output: `results/judge_reranked_{system}_<TS>.json`

**`16_reranker_analysis.py`** — Paired t-tests on reranked judge scores
- Mirrors `13_final_analysis.py` for the reranked data
- Six contrasts per system (E–D, E–C, D–C, B–A, C–A, C–B), n=91
- Output: `results/reranker_analysis_<TS>.json` (numbers backing Appendix G Table 7)

### Supplementary Analyses

**`17_supplementary_analyses.py`** — Schema distinctness and equivalence testing
- (1) D vs. E top-3 overlap per system (behavior-level schema distinctness)
- (2) TOST equivalence tests on the per-query E–D judge-score contrast (margins d = 0.2/0.25/0.3, plus one-sided non-superiority)
- Runs end-to-end from the released `results/` files alone — no corpus text, embeddings, or API access required

**`30_representation_distinctness.py`** — Representation-level schema distinctness (Appendix H)
- Same-work C/D/E cosine comparisons read directly from the Chroma indexes, and the lexical (character n-gram TF-IDF) replication with the D/E string-identity count
- Requires withheld artifacts (embedding indexes, tagged CSVs); released for auditability
- `--figure` renders the Appendix H figure (the per-query overlap panel uses released files only)

### Stage 9: Stage-Level Scoring and Open-Judge Replication

Stage-level scoring embeds each plot stage separately and scores documents by stage-level MaxSim (max-over-parts); the open-judge replication re-runs the LLM judge with an open-weight model on the human-validated subsample.

**`18_prepare_stage_segments.py`** — Build the per-condition segment file
- Conditions: `D_stage` (5 vectors) / `E_stage` (4) / `D_merged4` (4; adjacent falling stages merged, vector-count-matched to E) / label-removed and label-shuffled variants / `C_chunk_k` (k=2..6; sentence-boundary equal splits of the flat summary, capacity-matched controls) / no-prefix concatenated baselines / single-stage ablations
- Requires the withheld tagged CSVs (reads only summary/stage columns; the full-text column is excluded at load time)
- Output: `data/processed/stage_segments.json` (withheld — contains stage-summary text)

**`19_embed_stages_e5.py`** — Embed all segments + queries with `multilingual-e5-large` (GPU recommended)

**`20_retrieve_stage_level.py`** — MaxP (primary) and MeanP (secondary) aggregation over per-stage embeddings
- Output: `results/retrieval_stagelevel_me5_<TS>.json` (same schema family as the other retrieval files)

**`21_judge_stage_level.py`** — Claude judgments on top-3 of the contrast conditions
- Same Appendix E prompt and within-system reuse rule as the reranking pass
- Output: `results/judge_stagelevel_me5_<TS>.json`

**`22_analyze_stage_level.py`** — Pre-specified analysis: 6-contrast Holm family (primary: vector-count-matched `E_stage` − `D_merged4`), TOST equivalence, tag-match P@3
- Runs end-to-end from the released `results/` files + `data/public/data_public.csv` alone

**`23_open_judge_qwen.py`** — Open-weight judge replication (`Qwen2.5-14B-Instruct`, greedy decoding, identical prompt) on every unique pair of the human annotation tasks
- Runs from the released `human_annotation_3sys/annotation_tasks.json` alone; GPU required (fp16 ~28 GB)
- Output: `results/open_judge_qwen_<TS>.json`

**`24_analyze_open_judge.py`** — Correlations of the open judge with human scores and with the Claude judge, per system
- Runs end-to-end from released files alone

### Stage 10: Non-Solar Summarizer Replication

Regenerates the D/E stage annotations with a second, non-Solar summarizer (Qwen2.5-14B-Instruct) under identical prompts, decoding parameters, validation, and field construction, then re-runs mE5 retrieval and Claude judging to test whether the E–D schema contrast depends on the annotator model.

**`25_prepare_nonsolar_input.py`** — Select the 2,556 stage-complete works, export Solar stage metadata + summarizer input (both withheld — they contain summary/source text; requires the withheld tagged CSVs)

**`26_summarize_qwen.py`** — Qwen2.5-14B D/E stage summarization (GPU, fp16 ~28 GB; checkpointed; per-batch OOM fallback to single-item decoding)

**`27_retrieve_nonsolar.py`** — mE5 retrieval over the four conditions (D/E × Solar/Qwen) on the shared subcorpus, one-line prefix held fixed
- Output: `results/retrieval_nonsolar_<TS>.json`

**`28_judge_nonsolar.py`** — Claude judgments on top-3, same prompt and within-system reuse rule as Stages 6/9
- Output: `results/judge_nonsolar_<TS>.json`

**`29_analyze_nonsolar.py`** — Paired contrasts (E–D per summarizer, difference-in-differences, summarizer main effects), TOST equivalence, summarizer-swap top-3 overlap, tag-match P@3
- Statistical analysis and manipulation checks run end-to-end from the released `results/` files + `data/public/data_public.csv`; only the summary-length statistics require the withheld summary files

### Stage 11: Label-Removed Prose Control (Appendix I)

Tests whether the mE5 advantage of the stage-labeled conditions over the flat summary comes from the stage labels and segmentation or from the content of the stage summaries. Builds two further conditions from the same stage summaries with the labels removed and the stages joined as one paragraph (D′, E′), re-embeds C, D, D′, E, E′ with mE5 and searches with exact cosine, judges the top-3, and runs five pre-specified paired contrasts.

**`31_label_control_retrieve.py`** — Field construction and exact-cosine mE5 retrieval for the five conditions (requires the withheld stage/flat summaries)
- Output: `results/retrieval_label_ablation_20260916.json`

**`32_label_control_judge.py`** — Claude judgments on top-3 with the Appendix E prompt; (query, document) pairs already judged in the mE5-family judge files are reused
- Output: `results/judge_label_ablation_20260916.json`

**`33_label_control_analyze.py`** — Five pre-specified contrasts (judge score primary, tag-match P@3 secondary), Holm m=5, bootstrap CIs, plus uncorrected sanity contrasts
- Runs from released files. Output: `results/analysis_label_control_20260916.txt`

**`34_content_overlap.py`** — Lexical overlap between the flat summary and the label-stripped stage prose (character n-gram TF-IDF cosine with a permutation baseline; word-form Jaccard and coverage as lower bounds) — requires the withheld summaries; output `results/content_overlap_20260916.txt`

### Stage 12: Judge-Rendering Sensitivity (Appendix J)

Re-judges the released top-3 pairs of the main analysis under two alternative candidate renderings with the same model, prompt, scale, and criteria: tags-only (title, author, tags; one-line summary removed) and full-text (title, author, complete work; no summary or tags). Scores are condition-invariant within each rendering.

**`35_judge_rendering.py`** — Re-judging under `--variant tags_only|full_text` (full-text requires the withheld texts); e.g. `python src/35_judge_rendering.py --variant tags_only --workers 3`. Released outputs contain scores and confidence labels; the judge's rationale sentences are withheld because for the full-text rendering they paraphrase the works
- Output: `results/judge_rendering_<variant>_20260916.json`

**`36_analyze_rendering.py`** (`python src/36_analyze_rendering.py tags_only|full_text`) — Six contrasts of Appendix Table 8 under each rendering against the summary-card rendering (Table 1 in the paper) (released judgments averaged per (query, document) pair, restricted to pairs judged under both), Holm over all 10 pairwise contrasts, bootstrap CIs, and the per-query attenuation test (difference-in-differences, Holm m=6)
- Runs from released files. Output: `results/analysis_rendering_<variant>_20260916.txt/json`

### Stage 13: Query-Subgroup Re-analysis and Human Tag Validation (Appendices K, L)

**`37_query_subgroup.py`** — Schema and structure contrasts within two query subsets defined by benchmark fields (narrative-driven category; narrative-type specified) plus one exploratory label-subset cut; descriptive, no multiplicity correction across subsets. Runs from released files. Output: `results/query_subgroup_20260916.*`

**`38_tag_validation_stats.py`** — Agreement between the author's tags for 60 stratified works (`human_tag_validation/author_labels_60.csv`) and the model tags, tag-match flip rate over the 91 queries, schema-fit and stage-fidelity ratings, and the count of stage summaries stating an event absent from the work. Runs from released files. Output: `human_tag_validation/stats_author60.txt`

### Stage 14: Open-Weight Tag Re-extraction (Appendix M)

Re-extracts the three categorical tags (worldview, narrative type, emotion) for all 2,558 works with Qwen2.5-14B-Instruct under the tagging prompt, closed vocabularies, and parser of `01_tag_base.py`, then re-runs both evaluation metrics with the new tags: tag-match P@3 from the released retrieval outputs and Claude judging of the same 2,856 top-3 pairs with only the tag values changed. The one-line summary is a retrieval field and is held fixed. Design and interpretation rules were fixed before the run.

**`39_tag_reextraction_input.py`** — Export doc_id and text for the 2,558 filtered works (withheld; requires the withheld tagged CSV)
- Output: `data/processed/tag_reextraction_input.csv` (withheld)

**`40_tag_qwen.py`** — Qwen2.5-14B tag extraction (GPU, fp16 ~28 GB; batched, checkpointed; the prompt's md5 is asserted against `01_tag_base.py`; `--limit N` for a smoke test)
- Output: `results/qwen_tags_raw_20260917.jsonl` (one record per attempt: parsed tags; the model output is kept only for failed parses, and the one-line summary the prompt also yields is not stored)

**`41_merge_qwen_tags.py`** — Merge attempts into one tag table; works without a valid parse would keep their Solar tags (none did)
- Output: `results/qwen_tags_20260917.csv`

**`42_tagmatch_qwen.py`** — Agreement between the re-extracted tags, the Solar tags, and the author's 60 labels (including exact McNemar tests); tag-match flip rate and random-tag baseline; P@3 per system and condition with the six pairwise contrasts under both tag sets. Runs from released files.
- Output: `results/analysis_tagmatch_qwen_20260917.*`

**`43_judge_qwen_tags.py`** — Claude re-judging of the 2,856 pairs with the original rendering and the re-extracted tags in the candidate card (score and confidence only are written)
- Output: `results/judge_rendering_qwen_tags_20260917.json`; analyzed with `36_analyze_rendering.py qwen_tags --judge-file ... --out-prefix ...` → `results/analysis_rendering_qwen_tags_20260917.*`

## Running the Pipeline

```bash
# Setup
pip install -r requirements.txt
cp .env.example .env  # fill in API keys

# Run stages 1–5 in order
for script in src/0[0-9]_*.py src/10_*.py; do
    echo "=== Running $script ==="
    python "$script"
done

# Stage 6: Run judge once per retrieval system (see commands above)

# Stage 7: Final analysis
python src/13_final_analysis.py
```

Individual stages can be re-run independently; all scripts either support `--resume` or skip completed outputs.

## Dependencies

See `requirements.txt`. Key packages: `openai`, `anthropic`, `chromadb`, `sentence-transformers`, `pandas`, `kss`, `rank_bm25`, `scipy`.

## API Keys Required

- `UPSTAGE_API_KEY` — for `solar-pro2` tagging and Solar embeddings
- `OPENAI_API_KEY` — for GPT-4o benchmark generation
- `ANTHROPIC_API_KEY` — for Claude judgment (all three retrieval systems)

## Data Availability

### Released artifacts

| Path | Description |
|---|---|
| `src/` | All 44 pipeline scripts |
| `results/qwen_tags_20260917.csv`, `qwen_tags_raw_20260917.jsonl`, `judge_rendering_qwen_tags_20260917.json`, `analysis_tagmatch_qwen_20260917.*`, `analysis_rendering_qwen_tags_20260917.*` | Open-weight tag re-extraction: tag table, per-attempt parsed tags (no text, no summaries), re-judged scores (score and confidence only), and the analyses of Appendix M |
| `human_tag_validation/author_labels_60.csv`, `stats_author60.txt` | The author's labels for 60 stratified works (tags, schema-fit, fidelity, factual-error flags) and the derived statistics (Appendix L); no text |
| `results/*_20260916.*` | Stage 11–13 outputs: label-control retrieval and judgments, rendering-sensitivity judgments (scores only) and analyses, query-subgroup results |
| `benchmark/benchmark_main_100.json` | GPT-4o first-pass 100 queries |
| `benchmark/benchmark_main_final.json` | Filtered 91 queries used in all experiments |
| `benchmark/README.md` | Filtering rationale + removed-ID list |
| `data/public/data_public.csv` | Per-work metadata, tags, and one-line summary for all 2,558 filtered works. **Full text column omitted**; author birth year and gender are not released. |
| `data/book_list_summary.csv` | Per-book metadata (title, author, publisher, publication year, ISBN, country) for all 133 purchased books (126 of which contribute works to the filtered corpus; the length filter removes every work of the other seven). Released as a reproducibility aid in lieu of full text. |
| `results/retrieval_full_n91_pure_*.json`, `retrieval_e5_n91_*.json`, `retrieval_bm25_n91_*.json` | Top-10 first-stage retrieval results per (query, condition) pair for Solar / mE5 / BM25 respectively |
| `results/retrieval_{solar,e5,bm25}_reranked_*.json` | Top-3 reranked results from `dragonkue/bge-reranker-v2-m3-ko` (Appendix G) |
| `results/judge_judge_full_n91{,_e5,_bm25}_*.json` | Claude relevance judgments on first-stage top-3 (4,069 valid scores total) |
| `results/judge_reranked_{solar,e5,bm25}_*.json` | Claude relevance judgments on reranked top-3 (Appendix G) |
| `results/reranker_analysis_*.json` | Paired-test output backing Appendix G Table 7 |
| `results/final_summary_*.json` | Per-system paired t-tests, Cohen's d, bootstrap 95% CIs (Stage 7 output) |
| `human_annotation_3sys/` | Human annotation tasks + scores (900 unique + 90 duplicate judgments) |
| `results/retrieval_stagelevel_me5_*.json` | Top-10 stage-level retrieval results (MaxP and MeanP) for all Stage 9 conditions |
| `results/judge_stagelevel_me5_*.json` | Claude relevance judgments on stage-level top-3 (with reuse flags) |
| `results/open_judge_qwen_*.json` | Qwen2.5-14B-Instruct judgments on the human-validated subsample |
| `results/retrieval_nonsolar_*.json` | Top-10 mE5 retrieval for the summarizer-replication conditions (D/E × Solar/Qwen) |
| `results/judge_nonsolar_*.json` | Claude relevance judgments on summarizer-replication top-3 (with reuse flags) |

### Withheld artifacts

| Path | Reason |
|---|---|
| `data/raw/data.csv` | Full source text of 2,921 flash fiction works; withheld under the source platform's terms of service and author copyright |
| `data/processed/data_filtered.csv`, `data_tagged.csv`, `data_giseungjeongyeol_tagged.csv`, `data_freytag_tagged.csv`, `data_flat_tagged.csv` | All retain a `text` column containing the full work; withheld for the same reason |
| `chroma_db_solar/`, `chroma_db_e5/` | Embedding indexes; omitted because they are (a) large, and (b) fully regenerable from the released data via `05_build_db_solar.py` / `06_build_db_e5.py` — given access to the raw text |
| `data/processed/stage_segments.json` | Per-condition stage segments; contains stage-summary text, withheld with the processed CSVs |
| `data/processed/nonsolar_meta.json`, `nonsolar_input.csv`, `qwen_summaries.jsonl` | Summarizer-replication inputs/outputs; contain summary or source text, withheld for the same reason |
| `me5_stage_embeddings.npz`, `me5_stage_queries.npz` | Stage-level embeddings; large and regenerable via `19_embed_stages_e5.py` |
| `.env` | API keys |
| `_archive/`, `*.bak` | Local intermediate/legacy files |

### Reproducibility from released artifacts

External users cannot re-run Stages 1–4 (corpus preparation, tagging, embedding index construction, benchmark generation) because those stages require the raw source text that is not released. However, the following **are** reproducible end-to-end from the released files alone:

- **Stage 7 (`13_final_analysis.py`)** — reads `results/retrieval_*.json` + `results/judge_*.json` and produces the summary-card paired tests (Appendix Table 8) and the P@3 levels (released rows of Table 11). No raw text needed.
- **Appendix F human validation (`12_human_annotation_3sys.py --analyze`)** — reads `human_annotation_3sys/annotations.json` + `results/judge_*.json` and reproduces the per-system intra-annotator correlations, judge–human Pearson/Spearman correlations, and the Appendix F table (Table 6).
- **Appendix G rerank robustness analysis (`16_reranker_analysis.py`)** — reads `results/judge_reranked_*.json` + `results/judge_judge_full_n91*.json` and reproduces the Appendix G Table 7 numbers.
- **Appendix M (`41_merge_qwen_tags.py`, `42_tagmatch_qwen.py`, `36_analyze_rendering.py qwen_tags`)** — read `results/qwen_tags_raw_20260917.jsonl`, `results/judge_rendering_qwen_tags_20260917.json`, the released retrieval and judge files, `data/public/data_public.csv`, and `human_tag_validation/author_labels_60.csv`, and reproduce every table and statistic in that appendix; the re-extraction itself (`40`) needs the withheld texts and a GPU, and the re-judging (`43`) needs an API key.
- **Appendices I–L (`33_label_control_analyze.py`, `36_analyze_rendering.py`, `37_query_subgroup.py`, `38_tag_validation_stats.py`)** — read the released `results/*_20260916.*` files, `data/public/data_public.csv`, and `human_tag_validation/author_labels_60.csv` and reproduce every table and statistic in those appendices. Regenerating the label-control index, the content-overlap statistics, or the full-text judgments would require the withheld texts.
- **Stage 6 judge re-run (`11_llm_judge.py`)** — if you want to re-judge with a different Claude version, you can do so from the released `results/retrieval_*.json` and `data/public/data_public.csv` (the judge sees only title/author/summary/tags, not full text).
- **Stage 9 analysis (`22_analyze_stage_level.py`)** — reads `results/retrieval_stagelevel_me5_*.json` + `results/judge_stagelevel_me5_*.json` + `data/public/data_public.csv` and reproduces the stage-level contrast table. No raw text needed.
- **Open-judge replication (`23_open_judge_qwen.py` + `24_analyze_open_judge.py`)** — runs entirely from the released `human_annotation_3sys/` and `results/` files with an open-weight model; external users can reproduce the judge-validity check without any API key.
- **Stage 10 analysis (`29_analyze_nonsolar.py`)** — reads `results/retrieval_nonsolar_*.json` + `results/judge_nonsolar_*.json` + `data/public/data_public.csv` and reproduces the summarizer-replication contrasts and manipulation checks (summary-length statistics excepted). No raw text needed.
- **Benchmark re-filtering** — the manual 100→91 filtering in `benchmark/README.md` can be re-derived from `benchmark_main_100.json`.

For full pipeline reproduction with a different corpus, replace `data/raw/data.csv` with an equivalent flash fiction collection and re-run from `00_preprocess.py`.

## License

Released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [LICENSE](./LICENSE) for full terms.

## Citation

[Anonymous submission — citation to be added upon acceptance]
