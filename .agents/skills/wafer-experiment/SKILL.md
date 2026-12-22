---
name: wafer-experiment
description: >-
  Enforces the WM-811K wafer defect experiment protocol: pre-registration of a single changed
  variable, GPU/environment pre-flight checks, metric extraction (Val/Test Macro F1, Scratch F1,
  S->none, none->S), keep/discard gating against baseline, and MLflow syncing. Use when planning,
  launching, or evaluating any training or ablation run in capstone-WM-811K.
---

# WM-811K Experiment Protocol

Follow this 4-step discipline before, during, and after every training or ablation run in `capstone-WM-811K`.

## 1. Pre-Register Before Launching

Before modifying code or launching training, state explicitly:
- **Baseline**: e.g., `ver9` (`Val Macro 0.8184`, `Test Macro 0.8314`, `Test S_F1 0.4766`) or `SP-WNet` (`benchmark_summary.csv`).
- **Single Changed Variable**: Exactly one hypothesis/principle being tested (never bundle unrelated tweaks in an ablation).
- **Compute Tier Route**: Assign the run to the proper backend per `AGENTS.md` §5:
  - **Local RTX 4060 (`0 CU`)**: debugging, `FT 30ep`, `SP-WNet`, evaluation, and primary SSL slot.
  - **Colab `T4` (`1.96 CU/hr`) / `L4` (`4.82 CU/hr`)**: secondary parallel SSL or `seed 1, 2` lane when Local GPU is busy.
  - **Colab `A100` (`11.77 CU/hr`)**: heavy/high-res SSL (`k10.3`, `k10.6` w/o `chunk_views`). Avoid `H100` unless explicitly requested.
- **Success Gate**: Target effect on `Val Macro F1`, `Scratch F1`, `S→none` (`cm[6][8]`), and `none→S` (`cm[8][6]`).

## 2. Pre-Flight Check

Verify all runtime invariants before starting GPU work:
- **If Local RTX 4060**:
  1. Run `nvidia-smi` and confirm **no competing GPU training process** is running (strictly 1 GPU job at a time on RTX 4060 8GB).
  2. Confirm exact command uses `C:\Users\HoMe\miniconda3\python.exe`, `--cache "F:\umm_export\umm_models\wafer_cache"`, explicit `--frac` / `--seed`, and PowerShell 5.1 syntax (`;` instead of `&&`).
- **If Colab (`colab` MCP or `run-orca-colab.cmd`)**:
  1. Run `credits` / `status` first to verify CU budget and free concurrent session slots (`maxConcurrentSessions = 2`).
  2. Never create/modify `.orca/colab.json`.
  3. Launch via `up` → `sync` (honors `.colabignore`) → ensure `wm811k_96_packed.npy` sits on Colab local SSD (`/content/`), not Drive I/O → `job_submit` (`--wait` or monitor logs).

## 3. Extract & Compare Metrics

After the run finishes cleanly (`exit code 0`):
- For `runs/**/metrics.json`, read `val` and `test` using class indices (`Scratch=6`, `none=8`):
  - `val.macro_f1`, `val.per_class_f1["Scratch"]`, `val.confusion[6][8]` (`Val S→none`), `val.confusion[8][6]` (`Val none→S`)
  - `test.macro_f1`, `test.per_class_f1["Scratch"]`, `test.confusion[6][8]` (`Test S→none`), `test.confusion[8][6]` (`Test none→S`)
- For `SP-WNet` runs, inspect [benchmark_summary.csv](../../../results/sp_wnet_bench/benchmark_summary.csv) (`val_macro_f1`, `test_argmax_macro_f1`, `test_tuned_macro_f1`, `F1_Scratch`, `TunedF1_Scratch`, `params`, `ms_per_wafer`).
- When promoting a top candidate, verify wafer-size stratification (`Small <1200 dies` vs `Large >=1200 dies`) so `none`/lot confounders are ruled out.

## 4. Sync & Decide (Keep / Discard)

1. **If run on Colab**: `pull` outputs (`metrics.json`, `*.pt`) into local `runs/` → immediately `down` the Colab runtime to stop CU burn.
2. Sync metrics to the external local MLflow tracker:
   ```powershell
   & "C:\Users\HoMe\AppData\Local\mlflow-venv\Scripts\python.exe" "F:\umm_export\capstone-WM-811K\scripts\sync_mlflow.py"
   ```
3. Present a concise comparison table against the baseline (`Val Macro F1` first, alongside `Test Macro F1`, `Scratch F1`, `S→none`, `none→S`).
4. Record a clear **Keep** or **Discard** verdict; update `EXPERIMENTS.md` only after verified completion.
