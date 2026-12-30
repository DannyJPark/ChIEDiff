# ChIEDiff: chemistry-gated interaction-energy diffusion for structure-based 3D molecular generation

[Project overview](https://dannyjpark.github.io/research/chiediff/) · [Reproduction notebook](reproduction.ipynb) · [Data and weights](https://doi.org/10.5281/zenodo.23029438)

Manuscript in preparation for the ISMB/ECCB 2027 proceedings.

<p align="center">
  <img src="docs/assets/sampling_trajectory.gif" width="840"
       alt="ChIEDiff sampling one molecule in each of two test pockets, 1AI4 and 14GS, from noise at T = 1000 to the generated molecules">
</p>
<p align="center">
  <sub>Sampling trajectories of the two ChIEDiff molecules in the paper's case study: penicillin G acylase
  (PDB 1AI4, left) and glutathione S-transferase P (PDB 14GS, right). Dashed lines in the last frame are
  the hydrogen bonds and hydrophobic contacts detected by ProLIF.</sub>
</p>

A pocket-conditioned 3D diffusion model that adds a chemistry-gated, Vina-derived
intermolecular energy to the training objective and steers sampling with a learned
affinity-head gradient.

## Installation

```bash
conda env create -f envs/environment-train.yml
conda activate ged-train
pip install --no-build-isolation --no-deps plip==3.0.0
pip install --no-deps -e .
```

Re-measuring needs three more environments and two external binaries, SMINA and GNINA 1.1.
See [`envs/README.md`](envs/README.md).

```bash
conda env create -f envs/environment-vina.yml
conda env create -f envs/environment-posecheck.yml
conda run -n ged-posecheck pip install --no-deps posecheck==1.3.1
conda env create -f envs/environment-posebusters.yml
```

## Data and weights

[10.5281/zenodo.23029438](https://doi.org/10.5281/zenodo.23029438) holds the trained weights,
the generated molecules, our measurement outputs, the test receptors and the processed
training set.

```bash
python tools/download_archive.py --doi 10.5281/zenodo.23029438
gunzip -c archive/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb.gz \
    > data/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb
```

See [`data/README.md`](data/README.md).

## Reproducing the paper's tables

```bash
jupyter notebook reproduction.ipynb
```

The notebook prints the paper's result tables from the summary CSVs in `results/`, with the
paper's rows, columns and rounding: scoring and redocking, interactions and clashes, and the
ablation, then the supplementary tables with the full mean and median statistics and the
cohort sizes. Its last section, Metrics Summary, recomputes this work's
cohort counts, properties, ring sizes and Vina scores from the generated molecules.

## Training

```bash
python bin/train.py --config configs/train.yml --tag myrun
python bin/train.py --config configs/train.yml --tag myrun --resume logs_diffusion/<run dir>
```

The released checkpoint is iteration 1,195,000, batch size 2 with 2 accumulation steps,
reached in 41.8 hours from iteration 0 on one RTX 4090.

## Generating molecules

```bash
bash bin/sample_local.sh --ckpt archive/chiediff_weights_iter1195000.pt --pockets 0-4
python scripts/group_samples.py --base results/generated --out results/myrun.pt
```

A pocket at 100 molecules takes about 2.7 hours on an RTX 3090 and 1.9 hours on an RTX 4090.
Only `head1_only` guidance is implemented, with positions on grad log A-hat and atom types on
grad A-hat.

## Evaluating generated molecules

```bash
bash bin/measure.sh --pt results/myrun.pt --tag myrun --pockets 0-4
```

Runs Vina, SMINA, Vinardo, GNINA, pose RMSD, PoseCheck clashes and UFF strain, ProLIF,
PoseBusters, PLIP, MMFF94s strain and the chemical properties. `--pockets` defaults to 0-4;
pass `0-99` for the full test set.
See [`docs/reproduce.md`](docs/reproduce.md).

## Requirements

Linux, Python 3.9, one NVIDIA GPU. PyTorch 1.11.0 + CUDA 11.3, PyTorch Geometric 2.0.4,
torch-scatter 2.0.9, RDKit 2024.03.6, NumPy 1.23.1, Open Babel 3.1.1. Evaluation adds
AutoDock Vina 1.2.2, Meeko 0.6.1, SMINA, GNINA 1.1, PLIP 3.0.0, PoseCheck 1.3.1,
ProLIF 2.2.0, PoseBusters 0.6.5.

Four things that change the numbers if you get them wrong:

- Set `OMP_NUM_THREADS=1`. The sampler does not reproduce individual molecules in any case.
- ProLIF must be 2.2.0. Version 2.1.0 changed the hydrophobic SMARTS: 2.04 contacts per
  molecule against 1.44.
- Measure against `data/test_set_chainfix`. Twelve receptors encode their chain copies only
  in the segID column, which Biopython ignores.
- Cohorts are not interchangeable: 9,999 sampled, 9,857 exported, 8,340 docking-successful,
  8,069 strict. Each table states its own n.

## Built on

[TargetDiff](https://github.com/guanjq/targetdiff) and
[KGDiff](https://github.com/CMACH508/KGDiff), both MIT, with coordinate-to-molecule
reconstruction from [liGAN](https://github.com/mattragoza/liGAN), GPL-2.0. Per-file
provenance and the compared models' licences are in [`NOTICE.md`](NOTICE.md).

## License

MIT, except `gated_energy_diffusion/utils/reconstruct.py`, which is GPL-2.0.

## Citing

See [`CITATION.cff`](CITATION.cff).

## Contact

Hyoungjoon Park and Sanghyun Park (sanghyun@yonsei.ac.kr), Department of Computer Science,
Yonsei University.
