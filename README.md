<p align="center">
  <img src="docs/assets/logo.svg" alt="ABS-logsLLM logo: stacked log lines, one anomalous line in red under a magnifying lens" width="160">
</p>

<h1 align="center">ABS-logsLLM</h1>

<p align="center">
  Log anomaly detection with a large language model.<br>
  BERT reads each log line, Llama 3 decides whether the whole sequence is <i>normal</i> or <i>anomalous</i>.
</p>

<p align="center">
  <a href="https://github.com/ahmad-bensalah/ABS-logsLLM/actions/workflows/ci.yml"><img alt="CI status" src="https://img.shields.io/github/actions/workflow/status/ahmad-bensalah/ABS-logsLLM/ci.yml?branch=master&label=CI&logo=githubactions&logoColor=white"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
  <img alt="Python 3.8+" src="https://img.shields.io/badge/python-3.8%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.4" src="https://img.shields.io/badge/PyTorch-2.4-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Llama 3 8B" src="https://img.shields.io/badge/LLM-Llama%203%208B-6366f1">
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#results">Results</a> ·
  <a href="#reproduce-the-results">Reproduce</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

<br>

ABS-logsLLM builds on **LogLLM** ([guanwei49/LogLLM](https://github.com/guanwei49/LogLLM)), the official code for the paper
*"LogLLM: Log-based Anomaly Detection Using Large Language Models"*. It does not need a log parser.
Fine-tuned adapters for four public datasets ship in this repository. This fork adds a scriptable evaluation
command, JSON metric reports, unit tests and CI.

```mermaid
flowchart LR
    A[Raw logs<br>HDFS · BGL · Liberty · Thunderbird] --> B[Session or<br>sliding windows]
    B --> C[BERT<br>encodes each line]
    C --> D[Projector<br>BERT → Llama space]
    D --> E[Llama 3 8B<br>+ LoRA]
    E --> F{normal /<br>anomalous}
    F --> G[metrics.json]
```

![LogLLM framework](framework.png)

## Quick start

```bash
git clone https://github.com/ahmad-bensalah/ABS-logsLLM.git
cd ABS-logsLLM
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets peft accelerate bitsandbytes safetensors scikit-learn pandas tqdm

python eval.py --dataset BGL \
  --data-path /data/BGL/test.csv \
  --bert-path /models/bert-base-uncased \
  --llama-path /models/Meta-Llama-3-8B \
  --output metrics.json
```

You need a CUDA GPU, plus local copies of [Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B)
and [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased).
To skip the two path flags, set `BERT_PATH` and `LLAMA_PATH` in your environment.

<details>
<summary>All <code>eval.py</code> options</summary>

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | `Liberty` | One of `BGL`, `HDFS_v1`, `Liberty`, `Thunderbird`. Picks `ft_model_<dataset>`. |
| `--data-path` | `/mnt/public/gw/SyslogData/<dataset>/test.csv` | Test CSV to score. |
| `--bert-path` | `$BERT_PATH` | Folder with bert-base-uncased. |
| `--llama-path` | `$LLAMA_PATH` | Folder with Meta-Llama-3-8B. |
| `--ft-path` | `ft_model_<dataset>` | Fine-tuned adapters and projector. |
| `--batch-size` | `32` | Sequences per batch. |
| `--max-content-len` | `100` | Max tokens per log line. |
| `--max-seq-len` | `128` | Max log lines per sequence. |
| `--device` | `cuda:0` if available, else `cpu` | Torch device. |
| `--output` | – | Write the metrics as JSON to this file. |

Shape of `metrics.json` (values are illustrative; the real file also holds the count fields):

```json
{
  "dataset": "BGL",
  "precision": 0.861,
  "recall": 0.979,
  "f1": 0.916,
  "accuracy": 0.985,
  "n_sequences": 9427,
  "n_unparsed": 0
}
```
</details>

## Results

These are the results reported in the LogLLM paper. Bold marks the best score in each column.

|            |                |   HDFS    |   HDFS    |   HDFS    |    BGL    |    BGL    |    BGL    |  Liberty  |  Liberty  |  Liberty  | Thunderbird | Thunderbird | Thunderbird |             |
|:----------:|:--------------:|:---------:|:---------:|:---------:|:---------:|:---------:|:---------:|:---------:|:---------:|:---------:|:-----------:|:-----------:|:-----------:|:-----------:|
|            | **Log Parser** | **Prec.** | **Rec.**  |  **F1**   | **Prec.** | **Rec.**  |  **F1**   | **Prec.** | **Rec.**  |  **F1**   |  **Prec.**  |  **Rec.**   |   **F1**    | **Avg. F1** |
|  DeepLog   |    &#10004;    |   0.835   |   0.994   |   0.908   |   0.166   |   0.988   |   0.285   |   0.751   |   0.855   |   0.800   |    0.017    |    0.966    |    0.033    |    0.506    |
| LogAnomaly |    &#10004;    |   0.886   |   0.893   |   0.966   |   0.176   |   0.985   |   0.299   |   0.684   |   0.876   |   0.768   |    0.025    |    0.966    |    0.050    |    0.521    |
|   PLELog   |    &#10004;    |   0.893   |   0.979   |   0.934   |   0.595   |   0.880   |   0.710   |   0.795   |   0.874   |   0.832   |    0.808    |    0.724    |    0.764    |    0.810    |
| FastLogAD  |    &#10004;    |   0.721   |   0.893   |   0.798   |   0.167   | **1.000** |   0.287   |   0.151   | **0.999** |   0.263   |    0.008    |    0.931    |    0.017    |    0.341    |
|  LogBERT   |    &#10004;    |   0.989   |   0.614   |   0.758   |   0.165   |   0.989   |   0.283   |   0.902   |   0.633   |   0.744   |    0.022    |    0.172    |    0.039    |    0.456    |
| LogRobust  |    &#10004;    |   0.961   |   1.000   |   0.980   |   0.696   |   0.968   |   0.810   |   0.695   |   0.979   |   0.813   |    0.318    |  **1.000**  |    0.482    |    0.771    |
|    CNN     |    &#10004;    |   0.966   |   1.000   |   0.982   |   0.698   |   0.965   |   0.810   |   0.580   |   0.914   |   0.709   |    0.870    |    0.690    |    0.769    |    0.818    |
| NeuralLog  |    &#10008;    |   0.971   |   0.988   |   0.979   |   0.792   |   0.884   |   0.835   |   0.875   |   0.926   |   0.900   |    0.794    |    0.931    |    0.857    |    0.893    |
|   RAPID    |    &#10008;    | **1.000** |   0.859   |   0.924   | **0.874** |   0.399   |   0.548   |   0.911   |   0.611   |   0.732   |    0.200    |    0.207    |    0.203    |    0.602    |
| **LogLLM** |    &#10008;    |   0.994   | **1.000** | **0.997** |   0.861   |   0.979   | **0.916** | **0.992** |   0.926   | **0.958** |  **0.966**  |    0.966    |  **0.966**  |  **0.959**  |

<details>
<summary>Dataset statistics</summary>

|             | Log messages | Log sequences | Train sequences | Train anomalies | Train ratio | Test sequences | Test anomalies | Test ratio |
|:-----------:|:------------:|:-------------:|:---------------:|:---------------:|:-----------:|:--------------:|:--------------:|:----------:|
|    HDFS     |  11,175,629  |    575,061    |     460,048     |     13,497      |    2.93%    |    115,013     |     3,341      |   2.90%    |
|     BGL     |  4,747,963   |    47,135     |     37,708      |      4,009      |   10.63%    |     9,427      |      817       |   8.67%    |
|   Liberty   |  5,000,000   |    50,000     |     40,000      |     34,144      |   85.36%    |     10,000     |      651       |   6.51%    |
| Thunderbird |  10,000,000  |    99,997     |     79,997      |       837       |    1.05%    |     20,000     |       29       |   0.15%    |
</details>

## Reproduce the results

**1. Environment.** Python 3.8 and CUDA 12.1. To create the exact environment, run
`conda install --yes --file requirements.txt`. You may need to reinstall torch with pip to match your CUDA version.

**2. Models.** Download [Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B/tree/main) and
[bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased).

**3. Data.** Get BGL, HDFS_v1 and Thunderbird from [loghub](https://github.com/logpai/loghub). Get Liberty from
[here](http://0b4af6cdc2f0c5998459-c0245c5c937c5dedcca3f1764ecc9b2f.r43.cf2.rackcdn.com/hpc4/liberty2.gz).
Set `data_dir` and `log_name` at the top of the window script, then run it:

| Dataset | Script | Extra setting |
|---|---|---|
| BGL | `sliding_window.py` | – |
| Liberty | `sliding_window.py` | `start_line = 40000000`, `end_line = 45000000` |
| Thunderbird | `sliding_window.py` | `start_line = 160000000`, `end_line = 170000000` |
| HDFS | `session_window.py` | – |

```bash
cd prepareData && python sliding_window.py   # writes train.csv and test.csv into data_dir
```

Test files for [BGL](https://drive.google.com/file/d/1aMKzhrLklnk5RX78UBc3Zx3voIIGnQzo/view?usp=sharing) and
[Liberty](https://drive.google.com/file/d/1-Z2FrsRSm8ojfOW1555obNyU6B_aRDTH/view?usp=sharing) are available
ready-made.

**4. Train (optional).** The fine-tuned weights in `ft_model_<dataset>/` let you skip this step. To train anyway,
set `Bert_path`, `Llama_path`, `dataset_name` and `data_path` in `train.py`, then run `python train.py`.

**5. Evaluate.** Run `python eval.py` with the flags from [Quick start](#quick-start).

## Development

The tests cover the answer parser and the metrics. They don't need a GPU or torch:

```bash
pip install -r requirements-dev.txt
ruff check metrics.py eval.py tests
pytest
```

GitHub Actions runs the same checks on every push and pull request.

## Project layout

| Path | Contents |
|---|---|
| `model.py` | The LogLLM model: BERT encoder, projector, Llama with LoRA. |
| `customDataset.py` | Dataset, collator and log-text normalisation. |
| `train.py` / `eval.py` | Training and evaluation entry points. |
| `metrics.py` | Torch-free answer parsing and scoring. |
| `prepareData/` | Session and sliding-window builders. |
| `ft_model_*/` | Fine-tuned adapters for each dataset. |
| `tests/` | Unit tests. |
| `.github/` | CI workflow and Dependabot config. |

## Credits

The model, training code, fine-tuned weights and reported results come from
[LogLLM](https://github.com/guanwei49/LogLLM) by guanwei (MIT). If you use this work, please cite the LogLLM paper.

## License

[MIT](LICENSE). Built by [ahmad-bensalah](https://github.com/ahmad-bensalah).
