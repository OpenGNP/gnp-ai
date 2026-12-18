# gnp-ai

The AI pipeline for **OpenGNP**. It reads new written answers from the database, splits them into individual points, scores sentiment, flags possible violations, and groups points into topics that the dashboard shows. It talks to [gnp-server](../gnp-server) only through the shared PostgreSQL database.

Set up [gnp-server](../gnp-server) first: this pipeline needs its database and sample data.

For how the pipeline works inside, see [docs/pipeline.md](docs/pipeline.md).

## Prerequisites

| Tool | Version | Check |
| --- | --- | --- |
| Python | **3.10 to 3.13** (not 3.14) | `python3.12 --version` |
| [Ollama](https://ollama.com/download) | any recent | `ollama --version` |
| gnp-server database | running, with sample data | see [gnp-server](../gnp-server) |

Python 3.14 does not work: `numba` (needed by BERTopic) does not build on it.

## Installation

### 1. Install Ollama and the language model

macOS:

```bash
brew install ollama
brew services start ollama
```

Linux:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Then download the model (about 4 GB):

```bash
ollama pull mistral:7b-instruct
```

### 2. Create a virtual environment and install

```bash
cd gnp-ai
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

This installs PyTorch and the other ML libraries, so it takes a few minutes.

### 3. Configure environment

```bash
cp .env.example .env
```

Open `.env` and set these two lines:

```bash
DATABASE_URL=postgres://gnp:gnp@localhost:5432/opengnp_db   # same as gnp-server/.env
OLLAMA_URL=http://localhost:11434/
```

Leave the other values as they are.

### 4. Check the connection

```bash
python -m pipeline.run --ingest-only --dry-run
```

This writes nothing. It lists the answers waiting for the AI, for example:

```
ingest: form 1 · Anything else you'd like to tell us? — 123 unprocessed answer(s)
ingest: dry run, nothing written
```

## Running the pipeline

Process every waiting answer, then build the topics:

```bash
python -m pipeline.run --ingest-only    # split, embed, sentiment, violations
python -m pipeline.run --cluster-only   # group into topics and name them
```

The first run downloads the embedding and classifier models from Hugging Face. Ingest makes one language-model call per answer, so the sample data takes a while on a laptop (roughly 10 to 30 minutes).

Then see what was produced:

```bash
python -m pipeline.run --report
```

Open the dashboard in [gnp-client](../gnp-client) to see the topics.

### Other commands

```bash
python -m pipeline.run --once                  # ingest, then re-cluster forms that are due
python -m pipeline.worker --stage ingest       # run the ingest worker continuously
python -m pipeline.worker --stage cluster      # run the cluster worker continuously
```

In production the two workers run continuously under systemd; see [Deploying in docs/pipeline.md](docs/pipeline.md#deploying).

## Environment variables

| Variable | Description |
| --- | --- |
| `DATABASE_URL` | Same PostgreSQL database as gnp-server (required) |
| `OLLAMA_URL` | Ollama server address (required) |
| `DECOMPOSE_MODEL` | Ollama model for splitting answers and naming topics (`mistral:7b-instruct`) |
| `EMBEDDING_MODEL`, `SENTIMENT_MODEL`, `VIOLATION_ZEROSHOT_MODEL` | Hugging Face models, downloaded automatically |
| `MIN_CLUSTER_POINTS`, `MIN_CLUSTER_SIZE_PCT`, `OUTLIER_THRESHOLD` | Clustering settings |
| `DB_SCHEMA` | Database schema (`public`) |

## Project structure

```
pipeline/   the production pipeline (run.py, worker.py and one module per stage)
scripts/    clustering and decomposition code the pipeline imports (also runnable as experiment CLIs)
docs/       pipeline design
deploy/     systemd unit for the workers
data/       gold dataset for the experiment CLIs, and evaluation reports
```
