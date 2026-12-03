# llama_rad


**Synthetic Mammography Report Generation using Large Language Models**

`llama_rad` is a Python-based research project for generating synthetic German-language mammography reports using Large Language Models (LLMs).

The project explores fine-tuning Llama models with Low-Rank Adaptation (LoRA), local inference with Ollama, and BI-RADS-aware synthetic report generation.

## Features

- Synthetic mammography report generation using Llama.
- Fine-tuning of Llama 3.1 8B Instruct with LoRA.
- Local inference using Ollama.
- BI-RADS-based report selection and generation.
- Batch generation of synthetic reports.
- Text similarity analysis using TF-IDF.
- Export to JSON, TXT, and Excel formats.

## Repository Structure

| Script | Description |
|---|---|
| `generate_functions.py` | Core report generation and processing functions. |
| `generate_script.py` | Synthetic report generation from Excel datasets. |
| `generate_batch.py` | Batch-based report generation. |
| `generate_with_lora.py` | Inference using a fine-tuned model. |
| `lora.py` | LoRA fine-tuning. |
| `lora_llama3.py` | Fine-tuning Llama 3.1 8B Instruct. |
| `merge_lora.py` | Merging LoRA adapters with the base model. |
| `eval_llama.py` | Model evaluation. |
| `report.py` | Iterative report generation and refinement. |
| `stats_real.py` | Statistical analysis of real reports. |
| `plot_result.py` | Visualization of results. |
| `plot_synthetic.py` | Analysis of synthetic reports. |

## Installation

Clone the repository:

```bash
git clone https://github.com/apadee/llama_rad.git
cd llama_rad
```

Create the Conda environment:

```bash
conda env create -f env.yml
conda activate lora
```

Install Ollama from https://ollama.com/ and ensure the service is running.

## Usage

### Generate synthetic reports

```bash
python generate_script.py
```

### Generate reports in batches

```bash
python generate_batch.py
```

### Fine-tune Llama 3.1

```bash
python lora_llama3.py
```

### Generate reports with the fine-tuned model

```bash
python generate_with_lora.py
```

### Merge LoRA adapters

```bash
python merge_lora.py
```

**Note:** Configure dataset paths, model identifiers, and output directories in the respective scripts before execution.

## Dataset

The project uses mammography reports as training and generation data.

Fine-tuning expects JSON data with `instruction` and `response` fields:

```json
[
  {
    "instruction": "Generate a mammography report.",
    "response": "Mammographie beidseits ..."
  }
]
```

Generation functions also support report datasets provided as Pandas DataFrames with a `text` column.
