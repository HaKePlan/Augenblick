# Compute options

> **Note (15.12.2026):** the full dataset arrives on a physical drive and is not sent over the internet. Heavy video work runs on the Mac or a server in the student's home network. MLMP only for extracted crops, and only if the researchers allow it.

## 1. MacBook Pro (2025, Apple Silicon): default for development

- PyTorch runs on the `mps` backend; TensorFlow/Keras via `tensorflow-metal`.
- Fine-tuning a small pretrained CNN (ResNet-18 / EfficientNet-B0 / MobileNet) on a few thousand to tens of thousands of eye crops takes minutes to about an hour.
- Frame extraction (OpenCV / ffmpeg) is best done here, where the videos are.

## 2. Kaggle (what the course uses)

- The course notebooks run on Kaggle with free GPUs:
  - Object extraction: https://www.kaggle.com/code/toedtlifhsg/giraffenpuzzle-objektextraktion
  - Training: https://www.kaggle.com/code/toedtlifhsg/giraffenpuzzle-training
  - Evaluation: https://www.kaggle.com/code/toedtlifhsg/giraffenpuzzle-evaluation
  - Example dataset: https://www.kaggle.com/datasets/toedtlifhsg/giraffenpuzzle
- Requires uploading the dataset to Kaggle. The footage is **not** to be sent over the internet (full dataset arrives on a physical drive), so Kaggle is out for real data. A private Kaggle dataset is still a third-party upload.
- Useful anyway as a reference for what the lecturer expects (folder-per-class datasets, Keras model, confusion matrix, PR curves).

## 3. BFH MLMP GPU servers (the student already uses them for the master thesis)

Docs: https://mlmp.ti.bfh.ch/ (source: https://gitlab.ti.bfh.ch/infra/mlmp/src). Key page: https://mlmp.ti.bfh.ch/running_code/

- Servers: vertex (2× H200), peak (2× H100), apex (2× A100), summit (2× H200, from 01.01.27), plus smaller/reserved ones and a CPU box (curta).
- **Timeslot booking** via the MLMP Outlook calendar: one GPU per person, blocks Mon–Wed / Thu–Fri / Sat–Sun, no consecutive slots.
- Access: opkssh with Switch edu-ID → `ssh -o "IdentitiesOnly=yes" -i ~/.ssh/bfh_opkssh_access <shortname>@<server>.ti.bfh.ch`. Needs the BFH network or VPN; keys expire (re-run `opkssh login`).
- Docker-based workflow without root (`docker-run-pyenv.sh`, `docker-bash.sh <UUID>` …); `pip install` inside the container; Jupyter on the assigned port.
- Before running: check `nvidia-smi` shows the GPU as free, restrict CUDA to the reserved GPU, tag the process with `setproctitle` (see `cuda_test.py` in the docs).
- Batch processing: "not available yet" per the docs.
- Not documented on the page: storage quotas and data transfer method. Presumably scp/rsync over the same SSH; check with the MLMP team.

**Recommendation:** develop and run the first full pipeline on the Mac. Move to MLMP only if training gets slow (larger models, many experiment runs for mean ± std, the temporal model). Transfer **extracted frames/crops**, not raw videos, unless the full-video inference runs there.

Booking caveat: with the deadline on 31.12., book a slot early. Holiday slots may be free, but the booking rules still apply.
