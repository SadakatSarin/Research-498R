# Few-Shot Learning Research (CSE498R)

## Overview

This repository documents my research paper reviews, PyTorch/CLIP implementations from scratch, ablation studies, and experimental benchmarks in **Few-Shot Learning (FSL)**—tracing the evolution from classic metric-learning baselines to modern multimodal vision-language approaches.

---

## Research Objectives

- Understand the core paradigms of Few-Shot Learning (metric-based, optimization-based, and multimodal).
- Study and summarize foundational and state-of-the-art research papers.
- Reproduce existing models from scratch in PyTorch on Google Colab and Kaggle.
- Evaluate models across standard single-domain and cross-domain few-shot benchmarks.
- Compare experimental results, identify limitations, and formulate a novel research direction.

---

## Learning Progress

| Topic | Paradigm | Status |
| :--- | :--- | :--- |
| Few-Shot Learning Fundamentals | Core Concepts & Episodic Training | Completed |
| Metric Learning (`Prototypical Networks`) | Distance-Based Embeddings | Completed |
| Multimodal FSL (`MPA: AAAI 2026`) | Vision-Language + LLM Augmentation | Completed |
| Optimization-Based Meta-Learning (`MAML`) | Gradient-Based Adaptation | Planned |
| Attention-Based FSL (`Matching Networks`) | Memory & Cosine Attention | Planned |

---

## Research Papers Reviewed & Implemented

| Paper | Venue | Method | Status |
| :--- | :--- | :--- | :--- |
| **Prototypical Networks for Few-Shot Learning** (Snell et al.) | NeurIPS 2017 | Metric Learning (Euclidean Prototypes) | **Completed** (`01_ProtoNet_2017/`) |
| **MPA: Multimodal Prototype Augmentation for Few-Shot Learning** (Wu et al.) | AAAI 2026 | Frozen CLIP + LLM Text + Multi-View + AUCA | **Completed** (`02_MPA_AAAI2026/`) |
| **Model-Agnostic Meta-Learning (MAML)** (Finn et al.) | ICML 2017 | Optimization-Based Meta-Learning | Planned |
| **Matching Networks for One Shot Learning** (Vinyals et al.) | NeurIPS 2016 | Attention-Based Metric Learning | Planned |

---

## Models Implemented & Reproduced Results

### 1. Prototypical Networks (`01_ProtoNet_2017/`)
- **Implementation:** 4-block Convolutional Encoder trained episodically from scratch in PyTorch (`Google Colab`).
- **Additional Experiments:** t-SNE cluster visualization, Euclidean vs. Cosine distance metric ablation, and cross-dataset evaluation on color images (`CIFAR-FS`).
- **Reproduced Benchmark:** **`98.60%`** 5-way 5-shot test accuracy on **Omniglot**.

### 2. MPA: Multimodal Prototype Augmentation (`02_MPA_AAAI2026/`)
- **Implementation:** Frozen Hugging Face `CLIP (ViT-B/32)` backbone with **LMSE** (multi-variant semantic text prompts), **HMA** (hierarchical naturalistic & geometric image views), **AUCA** (adaptive uncertain class interpolation + Gaussian noise), and `scikit-learn` Logistic Regression (`Kaggle T4 GPU`).
- **Reproduced Benchmark:** **`87.28%`** 5-way 1-shot test accuracy across 100 unseen episodes on **CIFAR-FS**.

| Model | Year | Backbone | Dataset | Setting | Reproduced Accuracy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Prototypical Networks** | 2017 | 4-Layer CNN (From Scratch) | Omniglot | 5-Way 5-Shot | **`98.60%`** |
| **MPA (LMSE + HMA + AUCA)** | 2026 | Frozen CLIP `ViT-B/32` | CIFAR-FS | 5-Way 1-Shot | **`87.28%`** |

---

## Datasets Used

- **Omniglot:** Handwritten characters across 50 alphabets (standard grayscale meta-learning benchmark).
- **CIFAR-FS:** 100-class color object recognition split into 64 train / 16 val / 20 test classes (64–99 unseen evaluation).
- **Mini-ImageNet:** Planned for cross-model comparison.

---

## Technologies

- **Deep Learning & Vision-Language:** Python, PyTorch, Torchvision, Hugging Face `transformers` (CLIP)
- **Machine Learning & Analysis:** Scikit-learn, NumPy, Matplotlib
- **Compute & Environment:** Google Colab, Kaggle Notebooks (NVIDIA T4 GPU)
# Few-Shot Learning (FSL) – Research Paper Review


| **Paper Name** | **Paper Rank** | **Method Used** | **Feature Used** | **Research Gap** |
|---|---|---|---|---|
| **Matching Networks for One Shot Learning (2016)** | **NeurIPS 2016 (CORE A\*)** | **Matching Networks:** Uses attention and similarity matching to compare a new sample with available support samples and predict its class based on the most similar examples. | • **Image Embeddings:** Features extracted from input images.<br><br>• **Support-Set Features:** Features from the available labeled training examples.<br><br>• **Attention-Based Similarity Scores:** Measures similarity between a query sample and support samples. | Depends on the available support examples and may struggle when training samples are limited or visually similar. |
| **Prototypical Networks for Few-shot Learning** (Snell, Swersky, & Zemel, 2017) | **NeurIPS 2017 (CORE A\*)** | **Prototypical Networks:** Uses metric learning to learn a common feature space. It calculates the average feature (prototype) of each class using a few training examples. Then, it classifies new samples by finding the closest class prototype using Euclidean distance. | • **Omniglot:** 28×28 grayscale images with a 4-block CNN and 90° image rotation.<br><br>• **miniImageNet:** 84×84 RGB images with a 4-block CNN.<br><br>• **CUB-200:** Image features extracted using GoogLeNet and bird attribute information. | • Uses only one prototype (average feature) for each class, which may not represent different types of samples within the same class.<br><br>• Mainly uses squared Euclidean distance instead of exploring other distance methods.<br><br>• Performance depends on episode settings, such as the number of classes (ways) and training examples per class (shots). |
| **Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks (Finn et al., 2017)** | **ICML 2017 (CORE A\*)** | **MAML:** Learns a good starting point (initial model weights) so that a model can quickly learn a new task using only one or a few training steps. It uses gradient-based learning to update the model. It also tests a simpler version that reduces computation. | • **Image Features:** Features learned by CNN layers using Batch Normalization and ReLU.<br><br>• **Regression Features:** Features learned by fully connected neural networks.<br><br>• **RL Features:** Learned representations used for reinforcement learning tasks. | Previous meta-learning methods often need extra learning components, specific network architectures, or are designed for only one type of task. They cannot easily work across different tasks such as classification, regression, and reinforcement learning. |
| **MPA: Multimodal Prototype Augmentation for Few-Shot Learning (Wu et al., 2026)** | **AAAI-26 (CORE A\*)** | • **LMSE:** Uses GPT-4 to rewrite class descriptions in different ways.<br><br>• **HMA:** Creates different image versions using cropping, rotation, color changes, and flipping.<br><br>• **AUCA:** Handles uncertain samples by combining existing features and adding random noise.<br><br>• **Logistic Regression:** Classifies samples into different classes. | • **Frozen CLIP Embeddings:** Extracts features using a pretrained CLIP model without changing its weights.<br><br>• **Visual Features:** Features from original and modified images.<br><br>• **Textual Features:** Class descriptions and four rewritten versions of each description.<br><br>• **Synthetic Features:** Artificial features created by combining existing features with random noise. | Most existing few-shot learning methods use only image features from a single view. They do not fully use text information, different image views, or handle uncertainty when classes have similar features and only a few training samples are available. |
# Few-Shot Learning (FSL) – Research Paper Summary

## Research Paper Review

| **Paper Name** | **Paper Rank** | **Method Used** | **Feature Used** | **Research Gap** |
|---|---|---|---|---|
| **Matching Networks for One Shot Learning (2016)** | **NeurIPS 2016 (CORE A\*)** | **Matching Networks:** Uses attention and similarity matching to compare a new sample with available support samples and predict its class based on the most similar examples. | • **Image Embeddings:** Features extracted from input images.<br><br>• **Support-Set Features:** Features from the available labeled training examples.<br><br>• **Attention-Based Similarity Scores:** Measures similarity between a query sample and support samples. | Depends on the available support examples and may struggle when training samples are limited or visually similar. |
| **Prototypical Networks for Few-shot Learning** (Snell, Swersky, & Zemel, 2017) | **NeurIPS 2017 (CORE A\*)** | **Prototypical Networks:** Uses metric learning to learn a common feature space. It calculates the average feature (prototype) of each class using a few training examples. Then, it classifies new samples by finding the closest class prototype using Euclidean distance. | • **Omniglot:** 28×28 grayscale images with a 4-block CNN and 90° image rotation.<br><br>• **miniImageNet:** 84×84 RGB images with a 4-block CNN.<br><br>• **CUB-200:** Image features extracted using GoogLeNet and bird attribute information. | • Uses only one prototype (average feature) for each class, which may not represent different types of samples within the same class.<br><br>• Mainly uses squared Euclidean distance instead of exploring other distance methods.<br><br>• Performance depends on episode settings, such as the number of classes (ways) and training examples per class (shots). |
| **Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks (Finn et al., 2017)** | **ICML 2017 (CORE A\*)** | **MAML:** Learns a good starting point (initial model weights) so that a model can quickly learn a new task using only one or a few training steps. It uses gradient-based learning to update the model. It also tests a simpler version that reduces computation. | • **Image Features:** Features learned by CNN layers using Batch Normalization and ReLU.<br><br>• **Regression Features:** Features learned by fully connected neural networks.<br><br>• **RL Features:** Learned representations used for reinforcement learning tasks. | Previous meta-learning methods often need extra learning components, specific network architectures, or are designed for only one type of task. They cannot easily work across different tasks such as classification, regression, and reinforcement learning. |
| **MPA: Multimodal Prototype Augmentation for Few-Shot Learning (Wu et al., 2026)** | **AAAI-26 (CORE A\*)** | • **LMSE:** Uses GPT-4 to rewrite class descriptions in different ways.<br><br>• **HMA:** Creates different image versions using cropping, rotation, color changes, and flipping.<br><br>• **AUCA:** Handles uncertain samples by combining existing features and adding random noise.<br><br>• **Logistic Regression:** Classifies samples into different classes. | • **Frozen CLIP Embeddings:** Extracts features using a pretrained CLIP model without changing its weights.<br><br>• **Visual Features:** Features from original and modified images.<br><br>• **Textual Features:** Class descriptions and four rewritten versions of each description.<br><br>• **Synthetic Features:** Artificial features created by combining existing features with random noise. | Most existing few-shot learning methods use only image features from a single view. They do not fully use text information, different image views, or handle uncertainty when classes have similar features and only a few training samples are available. |
| **DVLA-RL: Dual-Level Vision-Language Alignment with Reinforcement Learning Gating for Few-Shot Learning** | **ICLR 2026 (Conference Paper)** | **DSC:** Uses an LLM to extract important attributes, selects the most useful features using CLIP, and creates shorter descriptions. **RLA:** Uses reinforcement learning to decide how much information from visual and text features should be combined. It then uses a prototype-based classifier. | Uses visual features from **Visformer-Tiny** and text features from **CLIP ViT-B/16**. It combines low-level features (small details) and high-level features (overall class meaning). | Previous methods usually use only one type of text information, such as attributes or descriptions. They also combine visual and text features in a fixed way. They cannot adaptively connect small visual details with the overall meaning of an object. |

## Repository Structure

```text
├── 01_ProtoNet_2017/        # Prototypical Networks (NeurIPS 2017): Paper PDF, Colab notebook, ablation & README
├── 02_MPA_AAAI2026/         # MPA (AAAI 2026): Paper PDF, Kaggle notebook, reproduction results & README
└── README.md                # Main research overview, progress tracker, and benchmark comparison
