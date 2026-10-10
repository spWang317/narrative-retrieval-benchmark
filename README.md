# Flash Fiction Retrieval: Plot Structure Study

This repository contains the code, data, and benchmark for our ARR submission on whether explicit plot structure annotations (Freytag's 5-act and Giseungjeongyeol's 4-part) improve neural retrieval for Korean flash fiction.

## Corpus

`data/public/data_public.csv` has 2,558 rows: every work that passes the length filter of `00_preprocess.py`. All analyses restrict to the 2,518 works listed in `data/public/analysis_corpus_ids.txt`; `data/public/excluded_generation_failed.csv` names the 40 excluded works (works for which the flat, Freytag, or giseungjeongyeol summary was not generated). Indexes are built over all 2,558 rows; every ranked list is restricted to the 2,518 works (`47_retrieval_lists_2518.py`).

## Quick Reproduction (no API key, no raw text)

The statistical tables in the paper are recomputed from the released files alone:

```bash
pip install -r requirements.txt

J=solar=results/judge_judge_full_n91_20261011_013825.json,e5=results/judge_judge_full_n91_e5_20261011_013943.json,bm25=results/judge_judge_full_n91_bm25_20261011_014012.json
R=solar=results/retrieval_full_n91_pure_20261011_010640.json,e5=results/retrieval_e5_n91_20261011_010640.json,bm25=results/retrieval_bm25_n91_20261011_010640.json
K=solar=results/judge_reranked_solar_20261011_014028.json,e5=results/judge_reranked_e5_20261011_014204.json,bm25=results/judge_reranked_bm25_20261011_014558.json

python src/13_final_analysis.py --judge $J --retrieval $R     # main paired tests and P@3 levels
python src/17_supplementary_analyses.py --judge $J --retrieval $R   # D/E top-3 overlap, TOST equivalence
python src/16_reranker_analysis.py --orig $J --reranked $K    # reranking robustness
python src/49_human_validation_2518.py --analyze             # human validation table
python src/24_analyze_open_judge.py                          # open-weight judge vs human and Claude
python src/22_analyze_stage_level.py                         # stage-level scoring
python src/29_analyze_nonsolar.py                            # summarizer replication (see the note below)
python src/33_label_control_analyze.py                       # label-removed control
python src/36_analyze_rendering.py tags_only                 # judge-rendering sensitivity
python src/36_analyze_rendering.py full_text
python src/36_analyze_rendering.py qwen_tags
python src/37_query_subgroup.py                              # query-subgroup re-analysis
python src/38_tag_validation_stats.py                        # human tag validation, schema fit, fidelity, errors
python src/42_tagmatch_qwen.py                               # tag re-extraction: agreement and P@3
python src/50_report_numbers.py --results \
    --rendering tags_only=analysis_rendering_tags_only_2518.json,full_text=analysis_rendering_full_text_2518.json,qwen_tags=analysis_rendering_qwen_tags_2518.json \
    --reranked solar=retrieval_solar_reranked_20261011_010652.json,e5=retrieval_e5_reranked_20261011_010754.json,bm25=retrieval_bm25_reranked_20261011_010855.json \
    --retrieval solar=retrieval_full_n91_pure_20261011_010640.json,e5=retrieval_e5_n91_20261011_010640.json,bm25=retrieval_bm25_n91_20261011_010640.json \
    --summary final_summary_20261011_015558.json
```

`13` and `16` write a new `final_summary_<TS>.json` / `reranker_analysis_<TS>.json`; apart from the timestamp field they equal the released `final_summary_20261011_015558.json` and `reranker_analysis_20261011_015600.json`. The stdout of each analysis is in `results/logs/`.

## Pipeline Overview

The pipeline runs in 51 numbered scripts (`src/00` through `src/50`):

| Scripts | Stage |
|---|---|
| `00`–`04` | Corpus preparation and annotation (tags, one-line summary, Freytag / giseungjeongyeol stages, flat summary) |
| `05`–`06`, `10` | Retrieval indexes (Solar, mE5, BM25) |
| `07` | Benchmark queries |
| `08`–`10` | First-stage retrieval over the 2,558-row indexes |
| `11`–`12` | LLM judge; human annotation interface |
| `13` | Main paired tests |
| `14`–`16` | Cross-encoder reranking |
| `17`, `30` | Schema distinctness (behavior and representation level), equivalence tests |
| `18`–`24` | Stage-level scoring; open-weight judge |
| `25`–`29` | Non-Solar summarizer replication |
| `31`–`34`, `44` | Label-removed prose control, content overlap, field lengths |
| `35`–`36` | Judge-rendering sensitivity |
| `37`–`38` | Query-subgroup re-analysis; human tag validation |
| `39`–`43` | Open-weight tag re-extraction |
| `45`–`48` | Analysis corpus: exclusion list, ranked lists over the 2,518 works, main judgments |
| `49`–`50` | Human validation over the analysis corpus; reported figures and gates |

The tagging, embedding, judging, and re-extraction stages call external APIs or need a GPU and take hours; every analysis script runs in minutes on a CPU.

## Folder Structure

Tags: **[R]** = released in the public repo, **[W]** = withheld (not in the public repo). See [Data Availability](#data-availability) below for rationale.

```
narrative_retrieval_benchmark/
├── src/                             # 51 numbered pipeline scripts (00–50)    [R]
├── .env.example                     # API key names to copy into .env         [R]
├── benchmark/
│   ├── benchmark_main_100.json      # GPT-4o first-pass 100 queries           [R]
│   ├── benchmark_main_final.json    # filtered 91 queries used in experiments [R]
│   ├── benchmark_robust_30.json     # paraphrase variants (not used in the paper) [R]
│   └── README.md                    # query filtering rationale + removed IDs [R]
├── data/
│   ├── raw/data.csv                 # 2,921 raw flash fiction works           [W] (full text, copyright)
│   ├── processed/                   # filtered + tagged CSVs                  [W] (retain full text column)
│   ├── public/data_public.csv       # text-stripped metadata + tags + one-line summary, 2,558 rows [R]
│   ├── public/analysis_corpus_ids.txt          # the 2,518 works of the analysis corpus [R]
│   ├── public/excluded_generation_failed.csv   # the 40 excluded works and the summary that was not generated [R]
│   └── book_list_summary.csv        # per-book metadata (title, author, publisher, pub_year, isbn, country) for the 133 purchased books; 126 of them contribute works [R]
├── chroma_db_solar/                 # Solar embedding DB (5 conditions × 2,558 rows) [W] (regenerable via 05_build_db_solar.py)
├── chroma_db_e5/                    # multilingual-E5 embedding DB            [W] (regenerable via 06_build_db_e5.py)
├── results/                         # retrieval lists, judgments, analyses     [R]
│   ├── deep/                        # top-50 first-stage lists (ids and distances/scores only) [R]
│   └── logs/                        # stdout of the analysis scripts           [R]
├── human_annotation_3sys_2518/      # blind human scores over the analysis corpus (900 target slots + 87 repeated slots) [R]
├── human_tag_validation/            # one annotator's tags and stage-summary ratings for 60 works + summary stats [R]
└── fig_distinctness.pdf             # schema-distinctness figure (30_representation_distinctness.py --figure) [R]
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
- One-line summary: the prompt asks for ≤20 Korean characters; over the 2,518 analysis-corpus works the realized length is mean 19.9, max 44, and 41% exceed 20 (`results/report_numbers_2518.txt`)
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

A work enters the analysis corpus only when all three summaries (flat, Freytag, giseungjeongyeol) were generated; `45_exclusion_list.py` writes the corpus list and the 40 exclusions.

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

### Stage 5: First-Stage Retrieval

**`08_retrieval_solar.py`** — Solar retrieval (91 queries × 5 conditions)
**`09_retrieval_e5.py`** — multilingual-E5 retrieval (same)
**`10_retrieval_bm25.py`** — BM25 baseline (`rank_bm25 BM25Okapi`, k1=1.5, b=0.75)

All three systems use pure cosine similarity (or BM25 score) — no hybrid weighting, no reranking, no query reformulation. Each produces a top-10 list per (query, condition) over the 2,558-row index: `results/retrieval_full_n91_pure_20260429_175845.json`, `retrieval_e5_n91_20260429_175903.json`, `retrieval_bm25_n91_20260429_175910.json`. These first-stage lists are inputs of Stage 15, which restricts them to the analysis corpus.

### Stage 6: Judgment

**`11_llm_judge.py`** — Claude as relevance judge
- Judge model: `claude-sonnet-4-5`
- Single-turn JSON evaluation (1–10 integer score + one-sentence reasoning + confidence label)
- Candidate card: title, author, one-line summary, emotion tags, worldview, narrative-type tags; a missing tag renders as an empty field
- The prompt string is read by every later judging script and checked by md5

**`12_human_annotation_3sys.py`** — Human annotation interface (3-system blind)
- Single annotator, system-blind across Solar / mE5 / BM25; the screen shows the same card as the judge
- 20 stratified queries × 5 conditions × top-3 per system, plus repeated pairs for intra-annotator consistency
- Used to validate the LLM judge; not a primary evaluation signal. The scores over the analysis corpus are analyzed by `49_human_validation_2518.py`

### Stage 7: Statistical Analysis

**`13_final_analysis.py`** — Per-system paired tests + effect sizes across all three retrieval systems
- Paired two-sided t-tests (and Wilcoxon) on per-query mean judge scores (n=91) for 6 key contrasts (E–D, E–C, D–C, B–A, C–A, C–B), **per system**; Holm over the 10 pairwise contrasts
- Cohen's d per contrast; bootstrap 95% CIs; P@3 per condition from the retrieval files
- Output: `results/final_summary_<TS>.json` (released: `final_summary_20261011_015558.json`)

### Stage 8: Reranking Robustness

**`14_reranker.py`** — Cross-encoder rerank top-10 → top-3
- Model: `dragonkue/bge-reranker-v2-m3-ko` (278M-parameter Korean cross-encoder)
- Input: the main top-10 lists over the analysis corpus; each condition reranks against the same document representation used at first stage
- Output: `results/retrieval_{system}_reranked_<TS>.json`

**`15_judge_reranked.py`** — Claude judge on reranked top-3
- Reuses a judgment when the (query, condition, document) slot is already judged; fresh API calls only for slots without one
- Output: `results/judge_reranked_{system}_<TS>.json`

**`16_reranker_analysis.py`** — Paired t-tests on reranked judge scores (same six contrasts, n=91)
- Output: `results/reranker_analysis_<TS>.json` (released: `reranker_analysis_20261011_015600.json`)

### Schema Distinctness and Equivalence

**`17_supplementary_analyses.py`** — (1) D vs. E top-3 overlap per system; (2) TOST equivalence tests on the per-query E–D judge-score contrast (margins d = 0.2/0.25/0.3, plus one-sided non-superiority). Runs from released files.

**`30_representation_distinctness.py`** — Same-work C/D/E cosine comparisons read from the Chroma indexes, and the lexical (character n-gram TF-IDF) replication with the D/E string-identity count, over the analysis corpus. Requires withheld artifacts; `--figure` renders `fig_distinctness.pdf`.

### Stage 9: Stage-Level Scoring and Open-Weight Judge

**`18_prepare_stage_segments.py`** — Per-condition segment file: `D_stage` (5 vectors) / `E_stage` (4) / `D_merged4` (4; vector-count-matched to E) / label-removed and label-shuffled variants / `C_chunk_k` (k=2..6, capacity-matched controls) / no-prefix baselines / single-stage ablations. Requires the withheld tagged CSVs; output withheld (stage-summary text).

**`19_embed_stages_e5.py`** — Embed all segments + queries with `multilingual-e5-large` (GPU)

**`20_retrieve_stage_level.py`** — MaxP (primary) and MeanP (secondary) aggregation. Output: `results/retrieval_stagelevel_me5_20261010_195442.json`

**`21_judge_stage_level.py`** — Claude judgments on top-3 of the contrast conditions. Output: `results/judge_stagelevel_me5_20261010_195912.json`

**`22_analyze_stage_level.py`** — Six-contrast Holm family (primary: `E_stage` − `D_merged4`), TOST equivalence, tag-match P@3. Runs from released files.

**`23_open_judge_qwen.py`** — Open-weight judge (`Qwen2.5-14B-Instruct`, greedy decoding, identical prompt) on every unique (query, document) pair of the human-validation tasks. GPU required (fp16 ~28 GB). Output: `results/open_judge_qwen_2518_20261011_011001.json`

**`24_analyze_open_judge.py`** — Correlations of the open judge with human scores and with the Claude judge, per system. Runs from released files.

### Stage 10: Non-Solar Summarizer Replication

Regenerates the D/E stage annotations with a second summarizer (Qwen2.5-14B-Instruct) under identical prompts, decoding parameters, validation, and field construction, then re-runs mE5 retrieval and Claude judging.

**`25_prepare_nonsolar_input.py`** — Select the stage-complete works and export the summarizer input (withheld)

**`26_summarize_qwen.py`** — Qwen2.5-14B D/E stage summarization (GPU)

**`27_retrieve_nonsolar.py`** — mE5 retrieval over the four conditions (D/E × Solar/Qwen), one-line prefix held fixed

**`28_judge_nonsolar.py`** — Claude judgments on top-3 with within-system reuse. Output: `results/judge_nonsolar_2518_20261011_014819.json`

**`29_analyze_nonsolar.py`** — E–D per summarizer, difference-in-differences, summarizer main effects, TOST equivalence, tag-match P@3, and stage-text length statistics. The length block needs the withheld summary files (`data/processed/qwen_summaries.jsonl`, `nonsolar_meta.json`); without them the script prints every other block and skips it. `results/logs/29.log` is the full output; its length block requires the withheld summaries.

### Stage 11: Label-Removed Prose Control

**`31_label_control_retrieve.py`** — Builds C, D, E and the label-removed D′, E′ (same stage texts joined as one paragraph) and retrieves with exact mE5 cosine (requires the withheld summaries)

**`32_label_control_judge.py`** — Claude judgments on top-3 with within-system reuse. Output: `results/judge_label_ablation_2518_20261011_014757.json`

**`33_label_control_analyze.py`** — Five pre-specified contrasts (Holm m=5) plus uncorrected sanity contrasts. Output: `results/analysis_label_control_2518.txt`

**`34_content_overlap.py`** — Lexical overlap between the flat summary and the label-stripped stage prose (requires the withheld summaries). Output: `results/content_overlap_20261011.txt`

**`44_field_lengths.py`** — Character and mE5-token lengths of the C, D and E fields (requires the withheld summaries). Output: `results/field_lengths_20261011.txt`

### Stage 12: Judge-Rendering Sensitivity

Re-judges the 2,846 unique top-3 (query, document) pairs of the main lists with the same model, prompt, scale, and criteria under alternative candidate renderings: tags-only (title, author, tags; one-line summary removed) and full-text (title, author, complete work; no summary or tags). Scores are condition-invariant within each rendering.

**`35_judge_rendering.py`** — `--variant tags_only|full_text` (full-text requires the withheld texts). Released outputs contain scores and confidence labels only. Output: `results/judge_rendering_<variant>_2518.json`

**`36_analyze_rendering.py`** (`tags_only|full_text|qwen_tags`) — The contrasts under each rendering against the summary-card rendering (released judgments averaged per (query, document) pair, restricted to pairs judged under both), Holm over the 10 pairwise contrasts, bootstrap CIs, and the per-query difference-in-differences test. Output: `results/analysis_rendering_<variant>_2518.{txt,json}`

### Stage 13: Query-Subgroup Re-analysis and Human Tag Validation

**`37_query_subgroup.py`** — Schema and structure contrasts within two query subsets defined by benchmark fields plus one exploratory label-subset cut; descriptive. Output: `results/query_subgroup_2518.{txt,json}`

**`38_tag_validation_stats.py`** — Agreement between one annotator's tags for 60 stratified works and the model tags, and the tag-match flip rate over the 91 queries; schema fit of each work to the Freytag and giseungjeongyeol stages (paired t, Wilcoxon, preference), fidelity, and summaries stating an event absent from or contradicted by the work (exact McNemar). Output: `human_tag_validation/stats_author60.txt`

### Stage 14: Open-Weight Tag Re-extraction

Re-extracts the three categorical tags for all 2,558 rows with Qwen2.5-14B-Instruct under the tagging prompt, closed vocabularies, and parser of `01_tag_base.py`, then re-runs both metrics with the new tags. The one-line summary is a retrieval field and is held fixed.

**`39_tag_reextraction_input.py`** — Export doc_id and text (withheld)

**`40_tag_qwen.py`** — Qwen2.5-14B tag extraction (GPU). Output: `results/qwen_tags_raw_20260917.jsonl` (parsed tags per attempt; no text, no summaries)

**`41_merge_qwen_tags.py`** — Merge attempts into one tag table. Output: `results/qwen_tags_20260917.csv`

**`42_tagmatch_qwen.py`** — Tag agreement (re-extracted vs Solar over the analysis corpus; each extractor vs the 60 annotated works, with exact McNemar tests), flip rate, random-tag baseline, and P@3 per system and condition under both tag sets. Output: `results/analysis_tagmatch_qwen_2518.{txt,json}`

**`43_judge_qwen_tags.py`** — Claude re-judging of the 2,846 pairs with the summary card and the re-extracted tags. Output: `results/judge_rendering_qwen_tags_2518.json`, analyzed with `36_analyze_rendering.py qwen_tags`

### Stage 15: Analysis Corpus

**`45_exclusion_list.py`** — Writes `data/public/analysis_corpus_ids.txt` and `excluded_generation_failed.csv` (reads only the summary columns of the withheld CSVs)

**`46_deep_lists.py`** — Top-50 first-stage lists over the indexes (`results/deep/`), with checks that the recomputed distances and scores match the 08–10 lists. Needs the indexes (withheld) and, for Solar, an API key

**`47_retrieval_lists_2518.py`** — `--top3-only`: the top-3 of the 08–10 lists after removing the excluded works, and the restricted label-control and summarizer-replication lists; `--mode main`: the main top-10 lists over the analysis corpus (`results/retrieval_{full_n91_pure,e5_n91,bm25_n91}_20261011_010640.json`), filled from the deep lists in their order

**`48_judge_main_2518.py`** — Summary-card judgments for the main top-3. A slot already judged on the 08–10 lists keeps that judgment; every other slot is judged with `11_llm_judge.py`. Output: `results/judge_judge_full_n91{,_e5,_bm25}_20261011_*.json`

**`49_human_validation_2518.py --analyze`** — Intra-annotator r (repeated slots), judge–human Pearson r / Spearman ρ / MAD per system, pooled intra r. Output: `results/human_validation_2518_<TS>.{txt,json}`

**`50_report_numbers.py`** — `--corpus`: corpus description (needs the withheld texts); `--results`: figures derived from analysis outputs (attenuation, condition shifts, share of reranked slots not in the first-stage top-3, dagger tables, judgment-level vs pair-averaged d, P@3 gate, power of the paired t); `--gate`: structure gate for judge files. Outputs: `results/report_numbers_2518.txt`, `results/report_numbers_2518_results.txt`

## Running the Pipeline

```bash
pip install -r requirements.txt
cp .env.example .env  # fill in API keys
```

Run `00`–`12`, then `45`–`48` (analysis corpus, restricted lists, main judgments), then the remaining scripts. Scripts that take input files accept them as arguments (see each script's docstring); the commands under Quick Reproduction use the released file names.

## Dependencies

See `requirements.txt`. Key packages: `openai`, `anthropic`, `chromadb`, `sentence-transformers`, `pandas`, `kss`, `rank_bm25`, `scipy`.

## API Keys Required

- `UPSTAGE_API_KEY` — for `solar-pro2` tagging and Solar embeddings
- `OPENAI_API_KEY` — for GPT-4o benchmark generation
- `ANTHROPIC_API_KEY` — for Claude judgment

## Data Availability

### Released artifacts

| Path | Description |
|---|---|
| `src/` | All 51 pipeline scripts |
| `benchmark/` | 100 first-pass queries, the 91 filtered queries, robustness paraphrases, filtering rationale |
| `data/public/data_public.csv` | Per-work metadata, tags, and one-line summary for the 2,558 length-filtered rows. **Full text column omitted**; author birth year and gender are not released |
| `data/public/analysis_corpus_ids.txt`, `excluded_generation_failed.csv` | The 2,518 works of the analysis corpus; the 40 excluded works and the summary that was not generated |
| `data/book_list_summary.csv` | Per-book metadata for all 133 purchased books (126 contribute works; the length filter removes every work of the other seven) |
| `results/retrieval_{full_n91_pure,e5_n91,bm25_n91}_20260429_*.json` | First-stage top-10 lists of 08–10 over the 2,558-row index (inputs of 46–48) |
| `results/deep/` | Top-50 first-stage lists and their check files (ids and distances/scores only) |
| `results/retrieval_{full_n91_pure,e5_n91,bm25_n91}_20261011_010640.json` | Main top-10 lists over the analysis corpus |
| `results/judge_judge_full_n91{,_e5,_bm25}_20261011_*.json` | Summary-card judgments of the main top-3 (1,365 per system, one judgment per slot) |
| `results/final_summary_20261011_015558.json` | Main paired tests (output of 13) |
| `results/retrieval_{solar,e5,bm25}_reranked_20261011_*.json`, `judge_reranked_*_20261011_*.json`, `reranker_analysis_20261011_015600.json` | Reranking robustness |
| `results/judge_rendering_{tags_only,full_text,qwen_tags}_2518.json`, `analysis_rendering_*_2518.{txt,json}` | Judge-rendering sensitivity (scores and confidence only) |
| `results/retrieval_label_ablation_2518_*.json`, `judge_label_ablation_2518_*.json`, `analysis_label_control_2518.txt`, `content_overlap_20261011.txt`, `field_lengths_20261011.txt` | Label-removed prose control |
| `results/retrieval_nonsolar_2518_*.json`, `judge_nonsolar_2518_*.json` | Summarizer replication |
| `results/retrieval_stagelevel_me5_20261010_*.json`, `judge_stagelevel_me5_20261010_*.json` | Stage-level scoring |
| `results/open_judge_qwen_2518_*.json` | Open-weight judgments of the human-validation pairs |
| `results/query_subgroup_2518.{txt,json}` | Query-subgroup re-analysis |
| `results/qwen_tags_raw_20260917.jsonl`, `qwen_tags_20260917.csv`, `analysis_tagmatch_qwen_2518.{txt,json}` | Open-weight tag re-extraction |
| `results/human_validation_2518_*.{txt,json}` | Human validation table |
| `results/report_numbers_2518.txt`, `report_numbers_2518_results.txt` | Output of 50 (`--corpus`, `--results`) |
| `results/logs/` | Stdout of 13, 16, 17, 22, 24, 29, 30, 33, 36, 37, 42, 49, 50 `--results` |
| `human_annotation_3sys_2518/` | Human-validation tasks and scores (see below) |
| `human_tag_validation/author_labels_60.csv`, `stats_author60.txt` | One annotator's tags and ratings for 60 stratified works, and the derived statistics (see below) |
| `fig_distinctness.pdf` | Schema-distinctness figure |

**Human-validation files.** `human_annotation_3sys_2518/annotation_tasks_2518.json` holds the 20 sampled queries and, per task, `task_id, system, query_id, query_text, query_category, query_specificity, condition, rank, doc_id, doc_meta` (the card shown), `is_duplicate`. `annotations_2518.json` holds per task `task_id, system, query_id, condition, rank, doc_id, is_duplicate, score` (1–10). There are 900 target slots (300 per system) and 87 repeated slots (`is_duplicate: true`; the task id `DUP_<system>_<n>_<task_id>` names the slot it repeats). Rows are sorted by `task_id`.

**Tag-validation file.** `human_tag_validation/author_labels_60.csv` has one row per work: `doc_id`, `title`, `stratum` (sampling stratum), the annotator's tags (`worldview`, `narrative`, `emotion`), and ratings of the work and its two stage summaries:
- `freytag_fit`, `gsjg_fit` (1–5): how naturally the work divides into the five Freytag stages (exposition, rising action, climax, falling action, resolution), and into the four giseungjeongyeol stages with *jeon* as a moment of turn, realization, or reversal; 1 = not at all, 3 = possible only by forcing, 5 = clear.
- `better` (`F`, `G`, or `=`): the schema that fits better; a fit difference of at least one point decides, otherwise tie.
- `freytag_fidelity`, `gsjg_fidelity` (1–5): how well the model's stage summaries divide the work according to the stage definitions (for Freytag, the climax as the peak of the conflict; for giseungjeongyeol, *jeon* as a moment of turn, realization, or reversal).
- `freytag_errors`, `gsjg_errors`: the number of concrete events, actions, or end-states in the stage summary that are absent from or contradicted by the work. Evaluative or psychological characterizations and misplaced or reordered real events do not count; an invented event repeated across stages counts once.

**Judgment files.** Each row is one (query, condition, rank) slot with `score`, `reasoning`, and `confidence` where available. The `response_model` field is present only on rows produced by a new API call in the step that wrote the file; reused rows do not carry it. The main and reranked judge files are written by different steps, so the same (query, condition, document) slot can carry different scores in the two files.

**Data notes.**
- A missing tag renders as an empty field in every judge card. In the tags-only rendering, works without a narrative-type label (18 in the analysis corpus) show an empty narrative-type line.
- In the re-extracted tags, one work of the analysis corpus has no emotion label; it enters 4 of the 2,846 re-judged pairs.
- The BM25 deep lists break score ties with a stable sort over index order.

### Withheld artifacts

| Path | Reason |
|---|---|
| `data/raw/data.csv` | Full text of 2,921 flash fiction works from purchased books; withheld under the source publications' copyright |
| `data/processed/*.csv` | Retain a `text` column containing the full work, or summaries derived from it |
| `chroma_db_solar/`, `chroma_db_e5/`, `bm25_index/` | Indexes; large and regenerable via `05`, `06`, `10` given the raw text |
| `data/processed/stage_segments.json`, `nonsolar_meta.json`, `nonsolar_input.csv`, `qwen_summaries.jsonl` | Contain summary or source text |
| `me5_stage_embeddings.npz`, `me5_stage_queries.npz` | Stage-level embeddings; large and regenerable via `19_embed_stages_e5.py` |
| First-stage judgments of `11` on the 08–10 lists | Inputs of `15`, `21`, `28`, `32`, `48`, which reuse them; the released judge files contain every score used in the paper |
| Unrestricted label-control and summarizer-comparison lists (outputs of `31` and `27`) | Inputs of `47 --top3-only`; the restricted lists it writes are released |
| `.env` | API keys |

### Reproducibility from released artifacts

External users cannot re-run Stages 1–4 (corpus preparation, tagging, index construction, benchmark generation) because they require the raw source text. The following run end-to-end from the released files alone:

- `13_final_analysis.py`, `16_reranker_analysis.py`, `17_supplementary_analyses.py` — main paired tests, P@3 levels, reranking robustness, D/E overlap and TOST
- `22_analyze_stage_level.py` — stage-level scoring
- `24_analyze_open_judge.py` — open-weight judge vs human and Claude scores
- `29_analyze_nonsolar.py` — summarizer replication; every block except the stage-text length statistics, which need the withheld summary files
- `33_label_control_analyze.py`, `36_analyze_rendering.py`, `37_query_subgroup.py`, `38_tag_validation_stats.py`, `41_merge_qwen_tags.py`, `42_tagmatch_qwen.py`
- `49_human_validation_2518.py --analyze` — the human validation table
- `50_report_numbers.py --results` and `--gate`
- Benchmark re-filtering — the manual 100→91 filtering in `benchmark/README.md` can be re-derived from `benchmark_main_100.json`

The following need withheld inputs (processed CSVs, indexes, or the first-stage judgments): `00`–`06`, `08`–`10`, `14`, `15`, `18`–`21`, `25`–`28`, `30`–`32`, `34`, `35` (full text), `39`, `40`, `44`–`48`, `50 --corpus`. `23_open_judge_qwen.py` runs from the released human-validation tasks with a GPU. The judging scripts that build the candidate card from `data/public/data_public.csv` (`35 --variant tags_only`, `43`) can be re-run with an API key from the released lists; `11`, `15` and `48` read the same card fields (title, author, summary, tags) from the processed CSV.

For full pipeline reproduction with a different corpus, replace `data/raw/data.csv` with an equivalent flash fiction collection and re-run from `00_preprocess.py`.

## License

Released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [LICENSE](./LICENSE) for full terms. The license covers only our annotations, metadata, code, and judgments (including the benchmark queries, tags, one-line summaries, and ratings); it asserts nothing about the underlying literary works, whose copyright remains with their rights holders.

## Citation

[Anonymous submission — citation to be added upon acceptance]
