# GRIT

Minimal single-file implementation of **GRIT** (source-only cross-domain multi-intent detection).

`grit.py` runs the full three-stage pipeline end-to-end without target-domain utterance training:
1. **GPA (Graph Policy Agent)** — trains on source domains (Stage 1: weighted BCE + node contrastive warmup, Stage 2: REINFORCE++ on a held-out source-reward domain).
2. **Source-Domain LoRA SFT** — fine-tunes `Qwen/Qwen3-0.6B` with LoRA on source-domain utterances.
3. **Target Inference & Verification** — runs candidate-exposed SFT over GPA top-20 candidates and selects the final intent set via graph-policy set verification.

## Structure

```text
.
├── grit.py            # Complete training & evaluation script
├── requirements.txt   # Python dependencies
├── data/              # Place dataset JSON/JSONL files here
└── descriptions/      # Place intent description banks here
```

## Installation

Python 3.10+ with a CUDA-enabled GPU is recommended.

```bash
pip install -r requirements.txt
```

> Install the CUDA-matched PyTorch build first if your environment requires a specific CUDA wheel.  
> Pretrained models (`Qwen/Qwen3-0.6B` and `sentence-transformers/all-mpnet-base-v2`) are downloaded automatically from Hugging Face on first run.

## Data Preparation

Datasets and intent descriptions are not included in this repository. Place them under `data/` and `descriptions/` (or pass custom paths with `--data-dir` and `--desc-dir`).

### 1. Datasets (`data/<Dataset>.json`)

Each file can be a JSON array or JSONL where every record contains `split`, `utterance`, and `intent`:

```json
{"domain_id": "BlendATIS.1", "split": "train", "utterance": "show flights from boston to denver and airfare", "intent": ["atis_flight", "atis_airfare"]}
```

- `split`: `"train"`, `"dev"`, or `"test"`
- `intent`: list of intent names (a stringified Python list is also accepted)
- Paper benchmarks use eight datasets: `Blend{ATIS,Banking77,CLINC150,SNIPS}.json` and `Mix{ATIS,Banking77,CLINC150,SNIPS}.json`.

### 2. Intent Descriptions (`descriptions/<Dataset>/intent_descriptions.json`)

Each dataset requires an intent-description bank mapping each intent name to one or more natural-language descriptions:

```json
{
  "atis_flight": ["User asks for available flights between cities."],
  "atis_airfare": ["User asks about ticket prices or fare information."]
}
```

*(Nested format `{"intents": {"intent_name": {"descriptions": [...]}}}` is also supported.)*

## Usage

### Run a paper fold
Hold out `BlendCLINC150` as the unseen target, use `BlendBanking77` as the source-reward domain, and train GPA Stage 1 on `BlendATIS` and `BlendSNIPS` (Qwen SFT trains on all three source domains):

```bash
python grit.py \
  --train BlendATIS,BlendSNIPS \
  --reward BlendBanking77 \
  --test BlendCLINC150
```

### Run on custom datasets & save trained weights

```bash
python grit.py \
  --train DomainA,DomainB \
  --reward DomainC \
  --test DomainD \
  --data-dir data \
  --desc-dir descriptions \
  --save-dir outputs
```

### CLI Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--train` | *(required)* | Comma-separated source datasets for GPA Stage 1 |
| `--reward` | *(required)* | Comma-separated source-reward datasets for GPA Stage 2 |
| `--test` | *(required)* | Unseen target dataset for evaluation |
| `--data-dir` | `data` | Directory containing `<Dataset>.json` files |
| `--desc-dir` | `descriptions` | Directory containing `<Dataset>/intent_descriptions.json` |
| `--s1-epochs` | `100` | Max epochs for GPA Stage 1 (early stops with patience 5) |
| `--s2-epochs` | `300` | Max epochs for GPA Stage 2 (early stops with patience 10) |
| `--sft-epochs` | `1` | Training epochs for Qwen3-0.6B LoRA SFT |
| `--save-dir` | `None` | Optional directory to save `gpa.pt` and `lora_adapter/` |
| `--device` | auto (`cuda`/`cpu`) | Compute device |
