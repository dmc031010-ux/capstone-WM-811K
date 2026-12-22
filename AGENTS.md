# AGENTS.md — `capstone-WM-811K`

Project-specific rules and operational constraints for WM-811K wafer bin map defect classification. Complements [claude.md](claude.md).

## 1. Project & Class Indexing

- **Task**: WM-811K `96×96` 9-class wafer defect classification under low-label regimes (default baseline: `frac=0.05`, `6,919` labeled / `100,000` SSL unlabeled, `seed=0`).
- **Priority**: Maximize `Val Macro F1` and minority `Scratch` performance (both reducing `Scratch → none` misses and `none → Scratch` false positives).
- **Class Index Order** (`wafer/data.py`):
  `0: Center`, `1: Donut`, `2: Edge-Loc`, `3: Edge-Ring`, `4: Loc`, `5: Random`, `6: Scratch`, `7: Near-full`, `8: none`.

## 2. Runtime Environment & Hardware Constraints

- **Python**: Always use `C:\Users\HoMe\miniconda3\python.exe` (PyTorch + CUDA). Default `python` lacks `torch`.
- **Dataset / Cache**: Always pass `--cache "F:\umm_export\umm_models\wafer_cache"`.
- **Shell**: Windows PowerShell 5.1 (use `;` instead of `&&`).
- **Single-GPU Rule**: RTX 4060 (`8 GB` VRAM) + `16 GB` system RAM → run **only 1 GPU training job at a time**. Running concurrent GPU training triggers WDDM shared-RAM spillover and severe slowdowns. Verify `nvidia-smi` shows idle GPU before launching training.

## 3. Scientific & Evaluation Discipline

- **Primary Metric**: Select models by **`Val Macro F1`**, while always checking `Test Macro F1`, `Val/Test Scratch F1`, `S→none` (`confusion[6][8]`), and `none→S` (`confusion[8][6]`).
- **Reference Baseline (`ver9` / `ver7`, `frac=0.05`, `seed=0`)**:
  - `Val Macro 0.8184` (`Val S_F1 0.4464`, `Val S→none 46`)
  - `Test Macro 0.8314` (`Test S_F1 0.4766`, `Test S→none 41`, `none→S 44`)
- **Single-Variable Ablation**: Change only **1 principle** per comparison run against the baseline so gains/losses are attributable.
- **Confounder Control**: Stratify candidate model analyses by wafer die count (`Small <1200 dies` vs `Large >=1200 dies`) to detect lot/size shortcut bias.

## 4. Experiment Tracking & Repository Hygiene

- **MLflow Sync**: After any completed training or benchmark run, sync metrics into the external local MLflow store:
  ```powershell
  & "C:\Users\HoMe\AppData\Local\mlflow-venv\Scripts\python.exe" "F:\umm_export\capstone-WM-811K\scripts\sync_mlflow.py"
  ```
- **MLflow UI**: Launch with `.\scripts\start_mlflow_ui.ps1` (reads/writes outside the repo at `F:\umm_export\umm_models\mlflow`).
- **Git Hygiene**: Follow `claude.md` for surgical edits. Never commit checkpoints (`*.pt`), arrays (`*.npy`), `LSWMD.pkl`, `runs/**/done`, or unrelated modified files.

## 5. Hybrid Local + Colab GPU Allocation Policy

Account defaults verified via `orca-colab`: `maxConcurrentSessions = 2`, approx CU/hr rates (`T4 = 1.96`, `L4 = 4.82`, `G4 = 6.71`, `A100 = 11.77`, `H100 = 21.20`). Route every run to the lowest-cost tier that satisfies throughput needs:

- **Tier 0 — Local RTX 4060 (`0 CU`)**:
  - Use for all debugging/smoke tests, all `FT 30ep` (`1–3m`), all `SP-WNet` runs (`0.5–3m`), evaluation/stratification, local MLflow sync, and the primary `0-CU` SSL slot (`1` local GPU job at a time).
- **Tier 1 — Colab `T4` (`1.96 CU/hr`) / `L4` (`4.82 CU/hr`)**:
  - Use as secondary parallel SSL or multi-seed (`seed 1, 2`) lanes while Local RTX 4060 is busy. Prefer `T4` for non-urgent/overnight parallel SSL (~`4.2 CU/run`), or `L4` for fast ~70m parallel SSL (~`5.5 CU/run`).
- **Tier 2 — Colab `A100` (`11.77 CU/hr`)**:
  - Reserve for heavy/high-resolution SSL (`k10.3` without `MaxPool`, `k10.6` `deep3` without `chunk_views`, or large batch) where wall-clock speedup justifies higher CU burn.
- **Colab Guardrails & Hygiene**:
  - Avoid `H100` (`21.20 CU/hr`) by default for `96×96` models unless explicitly requested by the user.
  - **Never** create, modify, or delete `.orca/colab.json` (user-owned guardrail file).
  - Always check `credits` before `up`; stage `wm811k_96_packed.npy` on Colab local SSD (`/content/`) rather than reading directly from Google Drive.
  - Immediately after a Colab run ends: `pull` artifacts (`metrics.json`, `*.pt`) → `down` runtime to stop CU burn → run local `sync_mlflow.py`.
