## Multimodal Classification with Missing Modalities

This repository contains the complete submission and reproduction pipeline for the CS3317 Artificial Intelligence final project. The task is an 18-label multimodal classification challenge with image and text features, limited labeled data, and randomly missing modalities at test time.

The final submission achieved **0.6642 F1-macro** and ranked **2nd out of 17 teams**.

### Approach

The solution combines:

- A compact multi-expert classifier with image-only, text-only, and fused prediction routes.
- Cross-modal VAE reconstruction to recover useful features when one modality is missing.
- Post-training expert alignment using labeled and unlabeled examples.
- 5-fold ensembling and validation-tuned per-label thresholds.

### Repository Structure

```text
.
|-- code/                ## Reproduction pipeline
|-- report.pdf           ## Final project report
|-- slides.pptx          ## Editable presentation slides
|-- slides-preview.pdf   ## Rendered presentation slides
`-- README.md
```

### Reproduction

See [`code/README.md`](code/README.md) for detailed commands.
