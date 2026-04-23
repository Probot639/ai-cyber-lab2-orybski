# ai-cyber-lab2-orybski

Lab 2 for CSEC 559/659 (GenAI in Cybersecurity). Baseline ML pipeline for PE malware classification on the EMBER2018 feature set.

## What this is

A small, reproducible starter project. It trains a Random Forest baseline on 2,381-dimensional static PE features and reports accuracy, precision, recall, and F1 on a held-out test split. The repo also includes the bonus work: hyperparameter tuning via `RandomizedSearchCV`, class-imbalance handling through `class_weight='balanced'`, and a side-by-side comparison of Random Forest, Logistic Regression, and LightGBM.

## Dataset

**Source.** EMBER2018 ([elastic/ember](https://github.com/elastic/ember)). Public, released by Elastic/Endgame. The paper is Anderson and Roth, 2018, *EMBER: An Open Dataset for Training Static PE Malware Machine Learning Models*.

**Size.** 900k train rows (800k labeled, 100k unlabeled) and 200k test rows. Labels are benign (0) and malicious (1), split roughly 50/50 in the labeled portion.

**Features.** 2,381 numeric features per sample, extracted from Windows PE headers without executing the binary. Groups include:

- PE general metadata (file size, timestamp, debug flag)
- Section-level stats (size, entropy, virtual address)
- Imported function hashes (bag of hashed import names)
- Exported function hashes
- String statistics (printable string counts, URL/path/registry heuristics)
- Byte and entropy histograms

**Label meaning.** A row is malicious if its originating PE file was flagged by multiple AV engines. The rest are benign-by-consensus.

### Getting the data

The real EMBER files are about 10 GB extracted and aren't in this repo. Download them separately:

```bash
# one-time, ~1.5 GB compressed
wget https://ember.elastic.co/ember_dataset_2018_2.tar.bz2
tar xvjf ember_dataset_2018_2.tar.bz2

# move the vectorized .dat files to the right place
mkdir -p data/raw/ember2018
mv ember2018/X_train.dat ember2018/y_train.dat \
   ember2018/X_test.dat  ember2018/y_test.dat \
   data/raw/ember2018/
```

If those files aren't there, the loader falls back to a synthetic EMBER-shaped dataset generated with `sklearn.datasets.make_classification`. That path is only for verifying the pipeline runs. Don't treat the synthetic numbers as malware-classification results.

## Install

Python 3.10+ works. Tested on 3.12.

```bash
pip install -r requirements.txt
```

If you want the notebook:

```bash
jupyter lab notebooks/01_eda.ipynb
```

## Run the pipeline

From the project root:

```bash
# train RF baseline + LogReg + LightGBM, tune RF, save models
python -m src.train --subsample-train 100000 --subsample-test 25000

# evaluate everything, write results/metrics.json and confusion_matrix.png
python -m src.eval --subsample-train 100000 --subsample-test 25000
```

Flags worth knowing:

- `--subsample-train N` / `--subsample-test N`: cap rows loaded from EMBER. `0` means use all labeled rows. Default 100k/25k keeps training under a minute on a laptop.
- `--skip-tuning` (train only): skip `RandomizedSearchCV` if you just want the untuned baseline.
- `--force-synthetic` (both): use the synthetic fallback even if EMBER files are present. Handy for a quick smoke test.

Outputs land in `results/`:

- `metrics.json`: top-level accuracy/precision/recall/F1 for the best model, plus a `per_model` block comparing all trained models
- `confusion_matrix.png`: confusion matrix for the best model
- `training_summary.json`: dataset shape, timings, tuned RF params
- `*.joblib`: saved models (gitignored)

## Baseline results

Two result sets below. The first is what I got on the synthetic fallback (run automatically if EMBER isn't downloaded). The second slot is reserved for the real EMBER numbers; fill it in after the download.

### Real EMBER2018

Run on a 150k / 40k subsample of the vectorized EMBER2018 release (first ~40k lines from each of the six train JSONL files, first 50k from the test JSONL). Tuning was skipped for this run; the three baseline models are reported.

| Model       | Accuracy | Precision | Recall | F1     | ROC AUC |
|-------------|----------|-----------|--------|--------|---------|
| RF baseline | 0.927    | 0.939     | 0.913  | 0.926  | 0.981   |
| LogReg      | 0.863    | 0.828     | 0.919  | 0.871  | 0.944   |
| LightGBM    | 0.947    | 0.930     | 0.968  | 0.949  | 0.988   |

LightGBM is the best model on this split. The confusion matrix in `results/confusion_matrix.png` is for LightGBM: 18,494 true benign, 1,462 false positives, 641 false negatives, 19,403 true malicious.

### Synthetic fallback (pipeline sanity check)

If the EMBER files are absent, the loader falls back to `sklearn.datasets.make_classification` shaped to EMBER's sparsity. That path exists so `python -m src.train` runs end-to-end on a fresh clone without the 10 GB download. Synthetic numbers are not a real measure of malware detection.

## Project layout

```
ai-cyber-lab2-orybski/
  README.md
  requirements.txt
  .gitignore
  data/
    raw/           # EMBER files live here (gitignored)
    processed/
  notebooks/
    01_eda.ipynb
  src/
    __init__.py
    data.py        # EMBER loader, synthetic fallback
    train.py       # RF baseline, comparison models, RandomizedSearchCV
    eval.py        # metrics.json, confusion_matrix.png
    utils.py       # paths, logging, seeding
  results/
    metrics.json
    confusion_matrix.png
```

## Ethics and safety

A few things worth saying out loud for a malware classifier:

- **Static features only.** EMBER is extracted from PE headers and byte histograms. No code is executed here and no raw binaries are shipped. That makes the project safe to run and reproduce, but it also means attackers can evade detection by obfuscating imports, packing the binary, or padding sections to shift the histograms. A model like this is one layer, not a replacement for dynamic analysis or endpoint telemetry.
- **False positives have real cost.** Flagging a benign executable as malicious can block legitimate software in a production AV setting. The precision column matters as much as recall. That's why the per-model comparison reports both.
- **Dataset bias.** EMBER2018 reflects the malware families visible to its collectors in 2018. Newer families, ransomware variants after that date, or region-specific threats may be underrepresented. A model trained on it should not be deployed as-is against today's threat landscape without retraining.
- **Dual-use.** Published malware datasets help defenders build detectors, but the same data teaches attackers which static features detectors look at. EMBER's authors accepted that tradeoff, and so does this project. Nothing in this repo makes it easier to write malware; everything in it makes it easier to classify what's already out there.
- **Reproducibility and audit.** All randomness is seeded (`RANDOM_STATE = 42`). Training and evaluation read from the same subsample configuration so results are reproducible from the command line.

## References

- Anderson, H. S., and Roth, P. (2018). *EMBER: An Open Dataset for Training Static PE Malware Machine Learning Models*. [arXiv:1804.04637](https://arxiv.org/abs/1804.04637).
- [elastic/ember](https://github.com/elastic/ember) GitHub repository.
- scikit-learn: Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, pp. 2825-2830, 2011.
- LightGBM: Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017.
