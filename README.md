# SOUL-MAP — code & data for reproducibility

Companion package for *"SOUL-MAP: Federated Machine Unlearning for UAV-LLM Swarms via Multi-modal Adaptive Pruning and
Zero-Knowledge Verification"* (PAPER023464, IJCNIS 2026).

## What this package is — and is not
| Part | Status |
|---|---|
| `soulmap/` NumPy reference implementation of ALGMP (Eqs. 7-10), CUMM (11-13), FedAvg-Mask / Algorithm 1, LZKV (Pedersen on secp256k1, Merkle spot-checks, Fiat-Shamir Sigma-protocol), FA / MU / MIAR metrics, baselines, Theorem 1-2 numerics, Eq. 22-23 tests | **executed and tested** |
| `data/surrogate/*.csv` | Synthetic multimodal benchmarks with the **sizes and 10 % forget splits of Table 3**. They are *surrogates*, not ToFU / VisDrone / UAVDT / ICU-Bench / UnlearnPII |
| `results/` | Outputs of this code on the surrogates (5 seeds: 42, 137, 271, 314, 999) |
| `data/reported_results/` | The manuscript's Tables 3-13 transcribed verbatim, plus `scripts/verify_reported_tables.py` (arithmetic audit) |
| `torch_llm/` | PyTorch / Flower port for LLaMA-3-8B, CLIP-ViT-L/14, telemetry Transformer. **Not executed** by the package author (no GPU/PyTorch available); validate with `torch_llm/test_equivalence.py` first |

**The numbers in the manuscript (LLaMA-3-8B/CLIP on A100 + Jetson Orin NX) are NOT reproduced by the surrogate runs** and
should not be presented as such. The surrogate results validate the pipeline and the qualitative mechanics; the real-model
numbers require the real corpora and your run logs. Real data: ToFU (HF `locuslab/TOFU`, forget10), VisDrone-DET / UAVDT (official sites).
ICU-Bench and UnlearnPII are described in the manuscript without source / construction details — publish them (or their builders) too.

## Run
    pip install -r requirements.txt
    ./run_all.sh              # or run single experiments: python experiments.py main --datasets ToFU --seeds 42
Datasets are read from `data/surrogate/<name>.csv` (regenerated deterministically if missing; `--scale` shrinks them).
Columns: `sample_id, dataset, split{retain,forget,test,shadow_in,shadow_out}, group_id, y (observed, noisy), y_true, <modality>_<j>`.
`data/partition_manifest_K8_beta0.5.csv` lists the Dirichlet client of every pool sample for each seed.

## Implementation choices where the manuscript is silent (all in `soulmap/config.py`)
* Model: 3 modality encoders + gated cross-modal fusion MLP (not a 3-layer causal Transformer); CE for txt/vis, MSE reconstruction for telemetry.
* Mask aggregation: forget-share-weighted vote, reset if vote >= `vote_nu`=0.3; masks recomputed in the first `mask_rounds`=3 rounds; recovery (Alg. 1 line 10) is applied to the reset coordinates only, so the uplink is *mask + sparse values*.
* `dp_clip`, `dp_sigma` (Theorem 1) are blank in the manuscript and Algorithm 1 has no clipping/noise step: the mechanism is implemented but **off** by default.
* FA (Eq. 3): max over loss / confidence / entropy / gradient-norm threshold attackers calibrated at the non-member median. MIAR (Eq. 6): four attacks, AUC of forget vs unseen samples.
* Baselines are re-implementations from their descriptions (`NSPU*` is a subspace-projection surrogate, `SoUL*` neuron pruning + fine-tune), not the original authors' code.
* Energy: CPU wall-clock x `power_w` (proxy). For real Jetson runs integrate `tegrastats` VDD_IN power instead.
* LZKV proof here is ~22 KB (16 spot-checked 16-parameter blocks, three Merkle openings each), versus 2.1 KB in the manuscript.

## Licence
Code: MIT (suggested). Surrogate data: CC BY 4.0.
