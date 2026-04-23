# Training Generalist Robots: A Meta-Analytic Survey of Datasets and Foundation Models

> **Paper**: Submitted to *Frontiers in Artificial Intelligence — Robotics and AI* (2026)
>
> **Authors**: Hadush Hailu, Bruk Gebregziabher, Kibrom Gebremedhin, Teklay Asmelash, Daniel Tesfay, Gebremedhin Genet, Siddhartha Gudipudi, Adisalem Hadush

---

## Architecture Overview

<p align="center">
  <img src="figures/fm_architecture.png" width="100%" />
</p>

**Figure**: Generic robot foundation model architecture. Multi-modal inputs (proprioception, language instructions, camera images) are encoded by vision encoders and projected into a shared transformer trunk. The trunk output feeds one of three action head families: **discrete tokens** (RT-2, OpenVLA, SpatialVLA), **continuous decoders** (diffusion or flow matching; π₀, CogACT, GR00T N1), or **heterogeneous heads** (Octo, HPT, CrossFormer). The boundary separates *semantic processing* (vision encoding, language grounding) from the *action head* — the component the meta-analysis identifies as the dominant performance variable.

---

## Key Findings

This survey catalogs **72 datasets** and **18 foundation models**, conducts a meta-analysis of **26 transfer measurements** with reconstructed confidence intervals, and identifies the following:

| Finding | Evidence |
|---------|----------|
| **Action-head design is the #1 factor** | CogACT: +40.5 pp from head swap alone (3/4 confounds held). Larger than any data-scaling or cross-embodiment result. |
| **Data landscape is heavily imbalanced** | 91% of 4.75M deduplicated real-world episodes are manipulation. One embodiment (Franka Panda) dominates. Tactile data is 5,186× scarcer than action-labeled. |
| **Cross-embodiment transfer is conditional** | +40–50 pp on data-scarce targets within a morphological class, but up to −34 pp on data-rich targets and zero on cross-class tasks with incompatible action spaces. |
| **Composition paradox** | Cross-embodiment transfer reuses visual-semantic features, not motor skills. Four mechanisms: gradient interference, capacity dilution, action-space mismatch, representation compromise. |
| **Statistical reporting gaps** | Only 3/18 papers report uncertainty. Evaluation protocol differences alone produce 63 pp swings (Octo: 83% own eval vs. 20% OpenVLA eval). |
| **7/11 multi-robot models lack single-robot baselines** | The central claim of the field — that more diverse data helps — is structurally untestable in a majority of papers. |

### Five Composition Guidelines (ranked by evidence quality)

1. **Choose action head** — Continuous heads for >15 Hz; discrete only if compressed (FAST-style). Evidence: +40–55 pp (3/4 confounds).
2. **Match action spaces** — Per-embodiment heads when action spaces are incompatible. Evidence: 0% → +42 pp (2/4 confounds).
3. **Maximize environments** — Location count > robot count. Evidence: +45 pp from 3 → 104 locations (3/4 confounds).
4. **Filter task relevance** — Same-robot task interference (−34 pp) exceeds most cross-robot effects. Curated subsets beat unfiltered data.
5. **Scale volume last** — Weakest controlled evidence (1/4 confounds). Address steps 1–4 first.

---

## Supplementary Data

### Interactive Catalog

All supplementary catalogs are available as an interactive Google Sheets workbook:

**[📊 Open Google Sheets Workbook](https://docs.google.com/spreadsheets/d/1lQ5zfgHPbxdBs7X7AYkxQZqaCS3ddd9aXH0FNENWPTw)**

The workbook contains:
- **72 datasets** with 32 standardized fields (scale, embodiment, domain, modality, collection method, cost, etc.)
- **18 foundation models** with architecture, data composition, action head, compute, and best controlled ΔP
- **10 data-collection tools** with cost, throughput, and label quality
- **19 simulators** with physics engines, rendering, and robot support
- **64 cross-references** (which model trains on which dataset, at what fraction)

### Forest Plot Data

The forest plot meta-analysis data (26 measurements, 14 models, 5 factor groups) is in [`data/forest_plot_data.csv`](data/forest_plot_data.csv). The generation script is [`figures/generate_forest_plot.py`](figures/generate_forest_plot.py).

---

## Repository Structure

```
├── README.md
├── figures/
│   ├── fm_architecture.png          # Foundation model architecture diagram
│   └── generate_forest_plot.py      # Forest plot generation script
└── data/
    └── forest_plot_data.csv         # Meta-analysis measurements (26 entries)
```

---

## Citation

```bibtex
@article{hailu2026generalist,
  title   = {Training Generalist Robots: A Meta-Analytic Survey of Datasets and Foundation Models},
  author  = {Hailu, Hadush and Gebregziabher, Bruk and Gebremedhin, Kibrom and 
             Asmelash, Teklay and Tesfay, Daniel and Genet, Gebremedhin and 
             Gudipudi, Siddhartha and Hadush, Adisalem},
  journal = {Frontiers in Artificial Intelligence},
  year    = {2026}
}
```

## License

This repository contains supplementary materials for an academic publication. The data catalogs reference publicly available resources; see individual dataset licenses for reuse terms.
