# Silent-Speech Decoding from Facial Muscle Signals (HD-sEMG)

**A research study: can a computer read the words you mouth silently, from the electrical signals of your face muscles, without training on each new person?**

Surface EMG sensors on the face pick up muscle activity while someone speaks, even when no sound comes out. This project trains a phoneme decoder on a public research dataset (CSL-EMG_Array: 8 speakers, a 40-channel sensor array at 2048 Hz, audible and silent speech) and tests whether a contrastive learning layer helps it work on speakers it has never seen.

## Result in one line

On a CPU-only budget, the decoder learns phonemes for a speaker it was trained on, but neither method generalizes to new speakers yet, and the contrastive layer gave no gain. The limit is data scale, not the method.

| Method | Speakers held out | Cross-speaker phoneme error rate |
| --- | ---: | ---: |
| CTC baseline | 8 | 94.8% (±5.7) |
| CTC + SupCon contrastive embedding | 8 | 95.0% (±4.2) |

Within one speaker the model reaches 4.2% training error, which shows the signal does carry phoneme information. Silent speech scored about 2 points worse than audible speech for the same speakers.

## What I did

- Built a pipeline that streams only the needed parts of a 30 GB dataset with HTTP range requests.
- Wrote signal processing (bandpass and notch filters, per-channel normalization, frame features).
- Trained a CNN to BiLSTM to CTC model in PyTorch, plus a variant with a supervised contrastive phoneme embedding.
- Ran leave-one-speaker-out evaluation and an audible-to-silent transfer test, and reported the negative result plainly.

## Built with

Python, PyTorch, torchaudio, NumPy, SciPy, NLTK (CMUdict phonemes).

## Pipeline

| Step | Script | What it does |
|------|--------|--------------|
| 1 | `scripts/download_emg.py` | Pulls an EMG-only subset from the remote zip via HTTP range requests (no full 30 GB download). All 8 speakers audible + 4 speakers silent. |
| 2 | `scripts/preprocess.py` | Bandpass+notch filter, per-speaker per-channel z-score, 32 ms/16 ms frame features (RMS/MAV/ZCR/WL), text→ARPAbet (CMUdict). |
| 3 | `scripts/model.py` | CNN→BiLSTM→CTC baseline and V2 with a 64-d phoneme embedding + SupCon loss on forced-aligned frames. |
| 4 | `scripts/train_eval.py` | `sanity` (within-speaker), `loso` (cross-speaker baseline vs SupCon), `transfer` (audible→silent). |

## Run

```bash
pip install -r requirements.txt
python3 scripts/download_emg.py      # ~18 GB subset via range requests
python3 scripts/preprocess.py        # -> data/processed/dataset.npz
python3 scripts/train_eval.py all     # -> results/*.csv
```

Everything is CPU-only (`torch.set_num_threads(4)`).

## Get the full corpus onto your own drive

The cloud session that produced this **cannot** write to your Mac's external
drive. To keep the full corpus locally, run `scripts/download_corpus_local.sh`
in your Mac's Terminal (edit the drive name first).

## Results

See `results/` for the CSVs and `results/research_findings.txt` for the full
write-up, including the binding constraint and next steps.

## Data source / citation
Diener, Roustay Vishkasougheh, Schultz. *CSL-EMG_Array*, Interspeech 2020.
https://csl.uni-bremen.de/ (CC-BY-4.0). Not redistributed here; scripts fetch it.
