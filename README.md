# HW4: revisiting FCOS (HW2) and flow matching on MNIST (HW3) with a coding agent

Code for BMI/CS 771 Fall 2026, Homework 4. Each project has a labeled baseline snapshot and the coding agent's final snapshot.

- `assignment2/baseline_reference/` – HW2 baseline (the course reference solution). `assignment2/agent_final/` – starter code plus the agent's `FCOS.inference` and `FCOS.compute_loss` (`det_libs/modeling.py`).
- `assignment3/baseline_team_submission/` – HW3 baseline (our own submission). `assignment3/agent_final/` – starter code plus the agent's `LightningDiT.forward` (`libs/vit.py`) and flow-matching `compute_loss` / `generate` (`libs/fm.py`).
- `setup.sh`, `run_all.sh`, `run_mnist.sh`, `sample_time.py` – scripts used for the cloud runs (one NVIDIA L4 GPU).

Agent: Claude Code, Claude Sonnet 5.5. Only the marked blocks were changed in the agent snapshots; no helper code was modified. Datasets and model checkpoints are not included.
