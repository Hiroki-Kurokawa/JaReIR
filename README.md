# Analysis of Reasoning-Intensive Retrieval in Japanese

## Overview
This repository contains the code for constructing and evaluating JaReIR, a Japanese benchmark for reasoning-intensive retrieval.

## Contents
- `Dockerfile`, `pyproject.toml`, and `uv.lock`: Files for setting up the development environment using Docker and uv.
- `configs`: YAML configuration files for data paths, annotation settings, model caches, and evaluation outputs.
- `data`: Contains the publicly available portion of the JaReIR dataset.
  - `JaReIR-data`: JaReIR dataset version 1.
    - `excluded_dids.json`: IDs of Wikipedia passages excluded from passage-level retrieval.
- `src` : Source code for data processing, annotation and model evaluation.
  - `annotation` : Code for annotating the dataset.
  - `bright_translation` : Code for translating the BRIGHT dataset into Japanese using LLMs.
  - `model_evaluation` : Code for evaluating IR models on the JaReIR benchmark.
  - `preprocessing` : Code for preprocessing the Yahoo! Chiebukuro data and Wikipedia passages.
    - `annotation_process` : Code for preparing annotation tasks.
    - `wikipedia_process` : Code for processing Wikipedia passages.
    - `yahoo_process` : Code for processing Yahoo! Chiebukuro data.
  - `utils` : Code for loading YAML configuration files.
### Data Availability
In light of the terms of use for the Yahoo! Chiebukuro dataset,
we omit the following files because they contain the original
question text or question IDs.

- `data/JaReIR-data/query.json`: JaReIR queries.
- `data/JaReIR-data/qrels.json`: Binary relevance judgments for query-passage pairs.
- `data/JaReIR-data/query_difficulty.json`: Query difficulty labels and exclusion flags.

The Wikipedia passage corpus is also omitted due to its large size.
## Preparing Annotation Data
0. Prepare the source data and development environment.
  - 0.1 Yahoo! Chiebukuro data: https://www.nii.ac.jp/dsc/idr/yahoo/yahoo-user.html
    - ⚠️ Warning:
      - The National Institute of Informatics (NII) stopped granting
        new access to the Yahoo! Chiebukuro dataset in December 2025.
      - The following steps assume that you already have access to the dataset.
  - 0.2 Wikipedia dump data: https://dumps.wikimedia.org/jawiki/
    - We used the Japanese Wikipedia dump dated August 1, 2025.
  - 0.3 Set the URL for the annotation server.
    - In `src/annotation/lancers/lancers.html`, replace `YOUR_SERVER_URL` with `https://your_annotation_server_url/worker`.
    - Create a `.env` file in the repository root with the following content:
      ```
      ANNOTATION_BASE_URL=https://your_annotation_server_url
      ```
  - 0.4 Set up the development environment using Docker and uv.
    - Build the Docker image:
      ```bash
      docker build -t jareir_env .
      ```
    - Run the Docker container:
      ```bash
      docker run -it -v YOUR_LOCAL_PATH:/app --ipc=host --gpus=all jareir_env /bin/bash
      ```
    - In the container, run `cd /app` and choose one of the following commands.
      - For annotation only, run `uv sync --locked`.
      - For BRIGHT translation or model evaluation on Linux with an NVIDIA GPU, run `uv sync --locked --extra gpu`.

1. Preprocess Yahoo! Chiebukuro data using the code in `src/preprocessing/yahoo_process`.
  - Preprocessing steps include extracting question-answer pairs, filtering based on URL patterns, and removing image-based questions.
  - `analyze_yahoo.py` : Analyze the Yahoo! Chiebukuro dataset to understand its characteristics.
  - `collect_yahoo_qa_pairs.py` : Collect question-answer pairs from the Yahoo! Chiebukuro dataset.
2. Preprocess Wikipedia passages using the code in `src/preprocessing/wikipedia_process`.
  - Preprocessing steps include extracting passages from Wikipedia dump data and cleaning the text.
  - `get_wikipedia_passage.py` : Extract passages from Wikipedia dump data.
  - `analyze_passage.py` : Analyze the extracted Wikipedia passages to understand their characteristics.
3. Create positive-negative passage pairs for annotation using the code in `src/preprocessing/annotation_process/get_pos_neg_candidate.py`.
4. Create annotation data using the code in `src/preprocessing/annotation_process/create_csv.py`.
5. Remove inappropriate questions using the code in `src/preprocessing/annotation_process/remove_query.py`.

## Annotation Process
Run the annotation server and analysis scripts from the repository root (the directory containing `pyproject.toml`).
- `server.py` : Code for setting up the annotation server.
  - The server allows annotators to log in, view tasks, and submit their annotations.
  - Run the server using the command:
    ```bash
    uv run --env-file .env gunicorn -w 9 --threads 2 -b 0.0.0.0:5001 src.annotation.server:app
    ```
- `templates/` : HTML templates for the annotation interface, including guidelines and examples.
- `lancers/` : Contains files related to the Lancers annotation platform.
- `analyze/` contains scripts for processing annotation results.
  - `parse_result.py` converts JSON submissions to `data/annotation_result.csv`.
  - `analyze_result.py` computes inter-annotator agreement and other statistics.
  - `create_qrel.py` generates the JaReIR benchmark files.
- The annotation process can be executed using the following steps:
  1. Start the annotation server (use `server.py`).
  2. Set up tasks on the Lancers platform using the provided HTML templates (See `lancers/SETTINGS.md`).
  3. Annotators complete the tasks on the Lancers platform.
  4. The annotation server saves submissions in `src/annotation/data/outputs/`. The parser reads the JSON files from the same directory.
    - Our annotation outputs are not included in this repository due to privacy concerns.
  5. Analyze the results using the provided analysis code.

## BRIGHT Dataset Translation
The Japanese translation of BRIGHT is available on
[Figshare](https://figshare.com/s/dbf439fde13fe8e6ee7a).

To generate the translated dataset locally, run the following command.

```bash
uv run --extra gpu -m src.bright_translation.translation
```

## Model Evaluation
The `src/model_evaluation/` directory contains the following scripts.

- `retrieval.py`: Passage-level retrieval evaluation on JaReIR.
- `full_retrieval.py`: Article-level retrieval evaluation on JaReIR.
- `retrieval_bright.py`: Retrieval evaluation on the Japanese translation of BRIGHT.

The `models/` directory contains implementations of BM25,
dense retrieval, query expansion, and reranking.

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@inproceedings{kurokawa2026analysis,
  author    = {Kurokawa, Hiroki and Kameko, Hirotaka and Mori, Shinsuke},
  title     = {Analysis of Reasoning-Intensive Retrieval in Japanese},
  booktitle = {Proceedings of the 2026 International ACM SIGIR Conference on Innovative Concepts and Theories in Information Retrieval},
  series    = {ICTIR '26},
  pages     = {187--198},
  year      = {2026},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3805713.3820433}
}
```
