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
| **DVLA-RL: Dual-Level Vision-Language Alignment with Reinforcement Learning Gating for Few-Shot Learning** | **ICLR 2026 (CORE A\*)** | **DSC:** Uses an LLM to extract important attributes, selects the most useful features using CLIP, and creates shorter descriptions. **RLA:** Uses reinforcement learning to decide how much information from visual and text features should be combined. It then uses a prototype-based classifier. | Uses visual features from **Visformer-Tiny** and text features from **CLIP ViT-B/16**. It combines low-level features (small details) and high-level features (overall class meaning). | Previous methods usually use only one type of text information, such as attributes or descriptions. They also combine visual and text features in a fixed way. They cannot adaptively connect small visual details with the overall meaning of an object. |
| **From Few-way to Many-way: Rethinking Few-shot Fine-grained Image Classification**|( **CVPR 2026 (CORE A\*)**  | **SCEG:** Has three main parts: (1) extracts features independently and collaboratively, (2) improves learning using both episode-based and global optimization, and (3) uses a special loss function (I²L) to make different classes easier to distinguish. | Uses **ResNet-12** to extract image features at three levels: shallow (basic details), intermediate (middle-level patterns), and deep (high-level information). It combines these features using convolution, attention-based gating, and pooling. | Existing few-shot methods mainly train with a small number of classes (usually 5-way). They focus mostly on comparing support and query images. They do not fully use global feature information or explain theoretically how the model can recognize a large number of new classes. |
| **Bidirectional Multimodal Prompt Learning with Scale-Aware Training for Few-Shot Multi-Class Anomaly Detection (AnoPLe)**| **CVPR 2026 (CORE A\*)** | **AnoPLe:** Uses a CLIP ViT-B/16+ model. It connects image and text information in both directions using prompts. It uses different image sizes, including the whole image (240×240) and four smaller image sections taken from a 480×480 image. It also uses a simple decoder to detect abnormal areas. Different loss functions (Dice, focal, contrastive, and local-global alignment) help improve detection. It creates artificial normal and abnormal examples during training and combines the results with a memory bank of normal visual features. | **Text Features:** Uses class names (`[class]`, `[abnormal] [class]`) and learnable text prompts without using defect descriptions. **Visual Features:** Uses image patch features, the `[CLS]` token, learnable visual prompts, scale-aware prompt tokens, and a memory bank containing normal image features. | Previous few-shot multi-class anomaly detection methods using vision-language models depend on detailed, class-specific defect descriptions, which can cause confusion between different classes. Some methods also use complex additional components, such as Q-Former, sliding windows, and multiple vision-language model passes. Vision-only methods do not use text information to understand images and may perform worse when detecting anomalies in new, unseen categories. |
| **VT-FSL: Bridging Vision and Text with LLMs for Few-Shot Learning** | **NeurIPS 2025** | **Cross-modal Iterative Prompting (CIP):** Uses a four-stage LLM reasoning process: Strategy, Perception, Refinement, and Conclusion. It also generates images using an LLM and selects the best images through pairwise ranking. **Cross-modal Geometric Alignment (CGA):** Combines image and text features using a 2-layer MLP and Multi-Head Self-Attention (MSA). It uses an RBF kernel-based contrastive loss to learn relationships between features. | Uses visual features from support images and generated images (Visformer-Tiny). It also uses text features from class descriptions encoded using CLIP ViT-B/16. | Existing semantic-based few-shot learning methods mainly use class names or simple LLM prompts without properly using support images. This can lead to incorrect information, noisy guidance, and expensive corrections. Also, pairwise contrastive learning does not properly capture the overall nonlinear relationships among all three types of features. |
| **MoEMeta: Mixture-of-Experts Meta Learning for Few-Shot Relational Learning** | **NeurIPS 2025** | Uses a meta-learning framework with a Mixture-of-Experts model. It has 32 MLP experts, and the model selects the top 5 experts for each task. It also uses task-specific projection adaptation (`p_h`, `p_r`, `p_t`) and a margin-based loss function. | Uses entity and relation embeddings pretrained with TransE. It also uses gated attention to combine information from 1-hop neighboring entities (up to 50 neighbors) and relation information from the support set. | Previous few-shot relational learning methods treat each task independently and do not use shared relational information across tasks. They also depend on a single global initialization, which makes it difficult to adapt to different relation patterns, such as 1-N and N-N. MoEMeta also requires some additional training time, and more advanced task-specific projection methods are left for future work. |
| **Few-Shot Learning from Gigapixel Images via Hierarchical Vision-Language Alignment and Modeling (HiVE-MIL)** | **NeurIPS 2025** | Uses two-stage Text-Guided Dynamic Filtering (TGDF) to select important image patches. It also uses a Hierarchical Heterogeneous Graph (HHG) with relation-specific GraphSAGE and Modality-Scale Attention (MSA). It uses Hierarchical Text Contrastive Loss (HTCL) and cross-entropy loss to improve learning. | Uses multi-scale Whole Slide Image (WSI) patches: 5× low-scale patches and 20× high-scale patches (1-to-16 mapping). It uses PLIP, QuiltNet, and CONCH to extract image features. It also uses hierarchical text prompts describing morphological features, generated by GPT-4o, along with learnable context tokens. | Existing multi-scale vision-language models for Multiple Instance Learning (VLM-MIL) have two main limitations: (1) They do not properly connect features across different scales within images and text, from general information to fine details. (2) They do not strongly match image patches with their corresponding text descriptions, which can lead to mismatched pairs. Additionally, TGDF uses fixed thresholds for each slide instead of learning them, and the LLM-generated text hierarchies have not been properly validated. |
| **Evolving and Regularizing Meta-Environment Learner for Fine-Grained Few-Shot Class-Incremental Learning** (Authors: Li-Jun Zhao, Zhen-Duo Chen, Yongxin Wang, Xin Luo, Xin-Shun Xu) | **NeurIPS 2025** (39th Conference on Neural Information Processing Systems; CORE A\*) | Uses a **Meta-Environment Learner (MEL)** guided by a PAC-Bayes generalization bound. It has three main parts: **1. Evolving:** Updates meta-categories using cosine attention and class-proportion scaling (α) to avoid retraining the whole model and reduce changes in the model. **2. Regularizing:** Uses residual feature transformations and bidirectional KL-divergence loss (`L_mutual`) to maintain consistency between low-level and high-level features. **3. Incremental Inference:** Replaces the fully connected classification layers with prototype-based classifiers (`w_c`). It classifies test images using only the cosine similarity of high-level features (`f_high`). | Uses multi-level features from **ResNet-12** (also tested with ResNet-18, ResNet-50, and ViT-B/16). **Low-level features (**`F_low`**&#x20;/&#x20;**`f_low`**):** Captures local image details using four sigmoid attention masks (N=4), controlled by a learnable meta-category vector (`m`). **High-level features (**`F_high`**&#x20;/&#x20;**`f_high`**):** Captures the overall meaning of images. These features are combined using residual transformations and used alone during testing to reduce complexity while maintaining accuracy. | **Existing Gap:** Traditional fine-grained few-shot class-incremental learning methods freeze the backbone after the initial training session. As a result, they cannot learn relationships between similar sub-categories in later sessions. **Remaining Gaps:** MEL assumes that base and new classes come from the same domain. It does not test cross-domain learning. The experiments use only one random seed (seed=1), without reporting error bars or result variations. The effects of larger models on computational cost and testing speed are also not fully studied. |
## Repository Structure

```text
├── 01_ProtoNet_2017/        # Prototypical Networks (NeurIPS 2017): Paper PDF, Colab notebook, ablation & README
├── 02_MPA_AAAI2026/         # MPA (AAAI 2026): Paper PDF, Kaggle notebook, reproduction results & README
└── README.md                # Main research overview, progress tracker, and benchmark comparison
