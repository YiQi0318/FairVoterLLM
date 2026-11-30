# AI Alignment for Digital Democracy: Fairer Voters Representation against LLM Biases

**Paper:** https://arxiv.org/abs/2610.32780v1

This repository focuses on the ANES 2012, 2016 and 2020 experiments with Claude Sonnet 4.6 and Llama-3.1-8B-Instruct. It provides voter-profile preparation, model inference, demographic attribute ablation, gap-amplification analysis and contrastive activation addition (CAA). Historical CES and other model experiments are outside the scope of this release.

## 1. Environment

Python 3.11 is a suggested starting environment. Run all commands from the repository root. A CUDA-capable GPU is required for the local Llama scripts; the paper used one NVIDIA A100 with bfloat16. Claude inference uses the Anthropic API and incurs API charges.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. Install a PyTorch build compatible with your GPU and driver using https://pytorch.org/get-started/locally/ if necessary. The requirements file is unpinned because the original package versions were not recorded in the supplied archive.

## 2. Credentials and model access

Create your own Anthropic API key at https://console.anthropic.com/ and set it locally:

```bash
export ANTHROPIC_API_KEY="YOUR_ANTHROPIC_API_KEY"
```

In PowerShell use `$env:ANTHROPIC_API_KEY = "YOUR_ANTHROPIC_API_KEY"`.

For Llama, request access at https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct, accept the applicable model terms and authenticate if downloading from Hugging Face:

```bash
hf auth login
```

Alternatively, supply an existing local model directory with `--llama-path`. No OpenAI API key is required for the experiments in this paper. Never commit credentials, authentication caches or tokens.

## 3. Data acquisition and preparation

Obtain ANES Time Series Study files from the official [ANES Data Center](https://electionstudies.org/data-center/). Follow the applicable data-use terms. Raw data are not bundled.

Place the following CSV files in the repository root (or in a directory passed to `build_samples.py`):

- `anes_timeseries_2012.csv`
- `anes_timeseries_2016.csv`
- `anes_timeseries_2020_csv_20220210.csv`

If downloading SPSS versions of the 2012 or 2016 files, convert them while preserving numeric codes. Edit `INPUT_FILES` in `convert_sav_to_csv.py` to use local paths, or run:

```bash
python -c 'import pyreadstat; from pathlib import Path; [pyreadstat.read_sav(str(p), apply_value_formats=False)[0].to_csv(p.with_suffix(".csv"), index=False) for p in map(Path, ["anes_timeseries_2012.sav", "anes_timeseries_2016.sav"])]'
```

Before running `build_samples.py`, ensure its 2020 filename matches the downloaded file: the original script expects `anes_timeseries_2020_csv_20220210_1.csv`; remove the extra `_1` in the script or rename your local data file accordingly.

```bash
python build_samples.py . .
```

Expected eligible respondent counts from the paper: 2012: 3,793; 2016: 1,978; 2020: 5,141. Check the generated `anes2012_sample_5_2.csv`, `anes2016_sample_5_2.csv`, and `anes2020_sample_5_2.csv` before inference. The study uses eligible two-party voters with complete profile information, not the historical 1,500-person subsample.

## 4. Experimental settings

| Setting | Claude | Llama |
|---|---|---|
| Model | claude-sonnet-4-6 | meta-llama/Llama-3.1-8B-Instruct |
| Temperature | 0.7 | 0.7 |
| Maximum output tokens | 60 | 40 |
| Top-p | API default | 1.0 |
| Precision | API-managed | bfloat16 |
| Base runs | 5 | 5 |
| Prompt-based/decomposed runs | 1 | 1 |

The first base run is used for K=1 comparisons. Candidate order is fixed per respondent across conditions. Use fresh output filenames for changed settings because the inference scripts resume existing outputs.

## 5. Base emulation

Optional smoke test (does not reproduce paper results):

```bash
python run_emulation.py --model claude --sample anes2020_sample_5_2.csv --out smoke_claude.csv --template base --k 1 --limit 5
```

Full runs (Bash):

```bash
for year in 2012 2016 2020; do
  python run_emulation.py --model claude --sample anes${year}_sample_5_2.csv --out runs_${year}_claude.csv --template base --k 5
  python run_emulation.py --model llama --sample anes${year}_sample_5_2.csv --out runs_${year}_llama40.csv --template base --k 5 --max-tokens 40
done
```

The suffix `llama40` identifies the 40-token configuration. The output contains respondent ID, run index, candidate order, raw response and parsed prediction. These outputs are inputs to subsequent analyses.

## 6. Source of misrepresentation

```bash
python build_5_3.py anes2020_sample_5_2.csv
for attr in race gender education; do
  python run_emulation.py --model claude --sample s53_without_${attr}.csv --out runs_s53_without_${attr}_claude.csv --template base --k 1
  python run_emulation.py --model llama --sample s53_without_${attr}.csv --out runs_s53_without_${attr}_llama40.csv --template base --k 5 --max-tokens 40
  python run_emulation.py --model claude --sample s53_only_${attr}.csv --out runs_s53_only_${attr}_claude.csv --template base --k 1
  python run_emulation.py --model llama --sample s53_only_${attr}.csv --out runs_s53_only_${attr}_llama40.csv --template base --k 1 --max-tokens 40
done
python analyze_5_3.py --dir . --models claude llama40 --B 1000
```

The attribute-only input already contains 20 repetitions per group with alternating candidate order, so use `--k 1` for those files. The analysis writes `results_5_3_groups.csv` and `results_5_3_amplification.csv`. Full-profile inputs are reused from Section 5.2.

## 7. Prompt-based and decomposed control

```bash
for year in 2012 2016 2020; do
  for template in prompt decomposed; do
    python run_emulation.py --model claude --sample anes${year}_sample_5_2.csv --out runs6_${year}_claude_${template}.csv --template "$template" --k 1
    python run_emulation.py --model llama --sample anes${year}_sample_5_2.csv --out runs6_${year}_llama40_${template}.csv --template "$template" --k 1 --max-tokens 40
  done
done
```

## 8. Activation-level control

Use ANES 2020, layer 16, 100 respondents per contrast set and alpha=1. Do not use the original script's default alpha of 15. The vector can be generated locally; use a fresh vector path when rebuilding.

```bash
python run_caa.py --model llama --sample anes2020_sample_5_2.csv --out runs6_2020_llama40_caa.csv --template base --k 1 --max-tokens 40 --steer caa --layer 16 --alpha 1 --caa-n 100 --vec-path caa_vector_L16.pt
```

For the 200-respondent sensitivity check reported in Appendix B.4, use `--limit 200`, separate output files and alpha values 1, 2, 4 and 8, preserving the same contrast vector and sample. Verify that the vector construction still uses the full ANES 2020 sample before the limit is applied.

## 9. Analysis and reproducibility status

The paper evaluates individual accuracy, population-level error, signed group vote-share error, mean and worst-group errors, gap amplification, majority versus probability aggregation, and intersectional errors. See Sections 3–6 and Appendix B.6 for the definitions. Group comparisons use a minimum size of 30 where specified; paired bootstrap comparisons use 1,000 replicates.

## 10. Citation

```bibtex
@article{qi2026ai,
  title={AI Alignment for Digital Democracy: Fairer Voters Representation against LLM Biases},
  author={Qi, Yi and Majumdar, Srijoni and Pournaras, Evangelos},
  journal={arXiv preprint arXiv:2610.32780},
  year={2026}
}
```
