# DV-QEM: Dual-View Quota-driven Expression-aware Masking for Self-Supervised Dynamic Facial Expression Recognition

This repository provides the official open-source implementation of the paper:

> **DV-QEM: Dual-View Quota-driven Expression-aware Masking for Self-Supervised Dynamic Facial Expression Recognition**

---

## Overview

Dynamic Facial Expression Recognition (DFER) requires modeling subtle and transient facial motions from video sequences, while labeled data remain limited. This repository releases the official code of **DV-QEM**, a self-supervised pre-training framework designed for DFER.

The proposed framework introduces:

- **QEM (Quota-driven Expression-aware Masking)**, which allocates visible tokens according to expression-aware saliency cues;
- **Dual-view pre-training**, which improves representation robustness by learning from complementary masked observations.

### Framework Overview

![DV-QEM Overview](fig/RE-DVQEM_V1.1.png)

*Overall framework of DV-QEM. The method first performs expression-aware saliency extraction to support QEM-based masking, and then conducts dual-view self-supervised pre-training for dynamic facial expression representation learning.*

---

## QEM Visualization

![QEM Visualization](fig/qem_fig.png)

*Visualization of the offline saliency extraction in QEM. For each video frame, facial landmarks are used to construct region-aware and prior-aware saliency cues, which are further combined with motion cues to support expression-aware masking.*

---

## Repository Workflow

The overall code execution pipeline is as follows:

1. **Prepare the VoxCeleb2 dataset** for self-supervised pre-training.
2. If using the proposed **QEM** strategy, you must first run `extract_qem_features.py` to generate the required saliency features.
3. **After `extract_qem_features.py` has finished**, pre-training can be launched.
4. Both **pre-training** and **fine-tuning** are started using scripts under the `/scripts` directory.

In short:

```text
Prepare VoxCeleb2
    ↓
Run extract_qem_features.py
    ↓
Launch pre-training from /scripts
    ↓
Launch fine-tuning from /scripts