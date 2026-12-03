# Paper Review 03: Model-Agnostic Meta-Learning (MAML)

> **Paper:** *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks*  
> **Authors:** Chelsea Finn, Pieter Abbeel, and Sergey Levine  
> **Venue:** Proceedings of the 34th International Conference on Machine Learning (ICML 2017), Proceedings of Machine Learning Research (PMLR), Volume 70, pp. 1126–1135  
> **Paper:** [PMLR](https://proceedings.mlr.press/v70/finn17a.html) · [arXiv:1703.03400](https://arxiv.org/abs/1703.03400)  
> **Official implementation:** [cbfinn/maml](https://github.com/cbfinn/maml)

---

## Table of Contents

- [1. Research Summary](#1-research-summary)
- [2. Problem and Motivation](#2-problem-and-motivation)
- [3. Main Contributions](#3-main-contributions)
- [4. Mathematical Formulation](#4-mathematical-formulation)
- [5. MAML Training Workflow](#5-maml-training-workflow)
- [6. Experimental Setup](#6-experimental-setup)
- [7. Original Paper Results](#7-original-paper-results)
- [8. First-Order MAML (FOMAML)](#8-first-order-maml-fomaml)
- [9. Advantages and Limitations](#9-advantages-and-limitations)
- [10. Comparison with Previously Reviewed Methods](#10-comparison-with-previously-reviewed-methods)
- [11. Reproduction Plan and Results](#11-reproduction-plan-and-results)
- [12. Key Takeaways](#12-key-takeaways)
- [13. References](#13-references)

---

## 1. Research Summary

Model-Agnostic Meta-Learning (**MAML**) is an optimization-based meta-learning algorithm. It trains a model's initial parameters so that the model can adapt quickly to a new task using only a small number of examples and a few gradient-descent steps.

The central idea is to learn a good **initialization**, rather than learning a separate feature metric, memory module, or optimizer. At meta-test time, the model starts from this learned initialization and performs ordinary gradient-based fine-tuning on the new task.

MAML is described as model-agnostic because it can be applied to different models that are trained with gradient-based optimization. The paper demonstrates it on supervised regression, few-shot image classification, and policy-gradient reinforcement learning.

## 2. Problem and Motivation

### 2.1 Research Problem

Deep neural networks generally need substantial training data to learn a new task. When a model is fine-tuned using only a few examples, it may not adapt effectively and can overfit those examples.

The research question is:

**Can a model be trained across many tasks so that it can learn a new task quickly from only a small amount of data?**

### 2.2 Motivation

Earlier meta-learning approaches commonly used one or more of the following:

1. A specialized architecture, such as a recurrent model or a Siamese network.
2. A memory mechanism that stores information from previous examples.
3. A learned optimizer or update rule that determines how model parameters should change.

MAML takes a different approach. It keeps the base model and the gradient-descent adaptation rule, but learns the model's initial parameters across a distribution of tasks.

This makes the learned initialization useful for rapid adaptation to new tasks drawn from a related task distribution.

## 3. Main Contributions

1. **Model- and task-agnostic approach:** MAML can be applied to different gradient-trained models and learning problems, including classification, regression, and reinforcement learning.
2. **Learned initialization:** It optimizes the initial parameters so that a small number of gradient updates can produce good performance on a new task.
3. **No additional meta-learner parameters:** Unlike methods that learn a separate update network, MAML does not require an additional learned optimizer or a specialized meta-learning architecture.
4. **Broad experimental evaluation:** The paper evaluates MAML on sinusoid regression, Omniglot and MiniImageNet classification, and reinforcement-learning tasks.
5. **First-order approximation:** The paper evaluates a first-order approximation that avoids differentiating through the inner-loop gradient and reduces computational cost.

---

## 4. Mathematical Formulation

### 4.1 Task Distribution

Let:

- \(f_\theta\) be a model with parameters \(\theta\).
- \(p(\mathcal{T})\) be a distribution over tasks.
- \(\mathcal{T}_i\) be a task sampled from that distribution.
- \(\mathcal{D}_i\) be the support set used for adaptation.
- \(\mathcal{D}'_i\) be the query set used to evaluate the adapted model.
- \(\alpha\) be the inner-loop learning rate.
- \(\beta\) be the meta-learning rate.

During meta-training, MAML samples tasks from \(p(\mathcal{T})\). For each task, it adapts the model using the support data and evaluates the adapted model using separate query data.

In an \(N\)-way, \(K\)-shot classification task, there are \(N\) classes and \(K\) support examples per class.

### 4.2 Inner Loop: Task Adaptation

For a sampled task \(\mathcal{T}_i\), MAML starts with the shared initialization \(\theta\) and performs gradient descent using that task's support set.

For one gradient update:

\[
\theta'_i =
\theta -
\alpha \nabla_\theta
\mathcal{L}_{\mathcal{T}_i}(f_\theta;\mathcal{D}_i)
\]

Here, \(\theta'_i\) represents the task-specific adapted parameters.

For multiple inner-loop updates, the same process is repeated using the current task-specific parameters.

### 4.3 Meta-Learning Objective

The goal is to find an initialization \(\theta\) that performs well **after adaptation** on tasks sampled from the task distribution.

For a meta-batch of tasks, the objective can be written as:

\[
\min_\theta
\sum_{\mathcal{T}_i \sim p(\mathcal{T})}
\mathcal{L}_{\mathcal{T}_i}
\left(f_{\theta'_i};\mathcal{D}'_i\right)
\]

The important point is that the query loss is evaluated using the adapted parameters \(\theta'_i\), while the optimization is performed with respect to the original initialization \(\theta\).

### 4.4 Outer Loop: Meta-Update

After adapting to each task, MAML evaluates the query loss and updates the shared initialization:

\[
\theta \leftarrow
\theta -
\beta \nabla_\theta
\sum_{\mathcal{T}_i \sim p(\mathcal{T})}
\mathcal{L}_{\mathcal{T}_i}
\left(f_{\theta'_i};\mathcal{D}'_i\right)
\]

The meta-gradient flows through the inner-loop update. In full MAML, this requires differentiating through a gradient operation, which introduces second-order derivative terms.

### 4.5 Why Second-Order Derivatives Are Needed

The adapted parameters \(\theta'_i\) depend on the original parameters \(\theta\). Therefore, differentiating the query loss with respect to \(\theta\) requires accounting for how the inner-loop gradient changes as \(\theta\) changes.

This is the source of the second-order computation in full MAML. It can be implemented using automatic differentiation and Hessian-vector products.

---

## 5. MAML Training Workflow

The algorithm has two nested optimization loops.

### 5.1 Meta-Training

1. Initialize the shared model parameters \(\theta\).
2. Sample a batch of tasks from \(p(\mathcal{T})\).
3. For each task, calculate the loss using its support set.
4. Adapt a copy of the model parameters using one or more gradient steps.
5. Evaluate each adapted model on that task's query set.
6. Combine the query losses across the sampled tasks.
7. Update the shared initialization \(\theta\) using the meta-gradient.
8. Repeat until meta-training is complete.

### 5.2 Meta-Testing

1. Select a new task that was not used during meta-training.
2. Start from the learned initialization \(\theta\).
3. Fine-tune the model using the new task's small support set.
4. Evaluate the adapted model on query examples from the new task.

### 5.3 Simplified Pseudocode

```text
Initialize model parameters θ

Repeat:
    Sample a batch of tasks T₁, T₂, ..., Tᵦ

    For each task Tᵢ:
        Calculate support-set loss
        Compute task-specific parameters:
            θᵢ' = θ - α × gradient of support loss

        Calculate query-set loss using θᵢ'

    Update θ using the combined query losses
    and the meta-learning rate β

Return the learned initialization θ
```

---

## 6. Experimental Setup

The original paper evaluates MAML across supervised regression, image classification, and reinforcement learning. The following details focus on the regression and few-shot classification experiments.

### 6.1 Sinusoid Regression

| Item | Experimental setting |
|---|---|
| Task | Regression on sinusoidal functions |
| Amplitude | \(A \in [0.1, 5.0]\) |
| Phase | \(\phi \in [0, \pi]\) |
| Input range | \(x \in [-5.0, 5.0]\) |
| Model | MLP with 2 hidden layers |
| Hidden units | 40 per layer |
| Activation | ReLU |
| Inner-loop updates during training | 1 |
| Inner-loop learning rate | \(\alpha = 0.01\) |
| Support examples during training | 10 |
| Meta-optimizer | Adam |

Each task corresponds to a sinusoidal function with a different amplitude and phase. The experiment tests whether a model can adapt to a new function using only a few input-output examples.

### 6.2 Omniglot Classification

| Item | Experimental setting |
|---|---|
| Dataset | Omniglot |
| Number of characters | 1,623 |
| Number of alphabets | 50 |
| Image format | \(28 \times 28\), grayscale |
| Evaluation settings | 5-way and 20-way classification |
| Training examples | 1-shot and 5-shot |
| Main convolutional model | 4-layer convolutional network |

The paper uses Omniglot for few-shot character recognition. The reported convolutional MAML results are shown in Section 7.

The supplementary material reports that the 5-way convolutional model was trained with one inner-loop update and \(\alpha = 0.4\), while the 20-way convolutional model used five updates and \(\alpha = 0.1\).

### 6.3 MiniImageNet Classification

| Item | Experimental setting |
|---|---|
| Dataset | MiniImageNet |
| Number of classes | 100 |
| Images per class | 600 |
| Image format | \(84 \times 84\), RGB |
| Class split | 64 train, 16 validation, 20 test |
| Evaluation setting | 5-way classification |
| Training shots | 1-shot and 5-shot |
| Inner-loop updates during training | 5 |
| Inner-loop learning rate | \(\alpha = 0.01\) |
| Query examples | 15 per class |
| Meta-batch size | 4 tasks for 1-shot; 2 tasks for 5-shot |
| Training iterations | 60,000 |
| Test-time inner-loop updates | 10 |

The MiniImageNet experiment evaluates whether MAML can adapt to previously unseen image classes using only one or five labeled examples per class.

### 6.4 Convolutional Backbone

For the few-shot image-classification experiments, the paper uses a four-layer convolutional network. The convolutional layers use \(3 \times 3\) filters, batch normalization, ReLU activations, and pooling as described in the experimental setup.

The exact model configuration differs across the Omniglot and MiniImageNet experiments. The architecture should therefore not be treated as one universal Conv4 configuration for every experiment.

---

## 7. Original Paper Results

The following values are taken from Table 1 of Finn et al. (2017). Values are mean test accuracy with 95% confidence intervals where reported.

### 7.1 Omniglot Results

| Method | 5-way 1-shot | 5-way 5-shot | 20-way 1-shot | 20-way 5-shot |
|---|---:|---:|---:|---:|
| MANN, no conv | 82.8% | 94.9% | — | — |
| MAML, no conv | 89.7 ± 1.1% | 97.5 ± 0.6% | — | — |
| Siamese Networks | 97.3% | 98.4% | 88.2% | 97.0% |
| Matching Networks | 98.1% | 98.9% | 93.8% | 98.5% |
| Neural Statistician | 98.1% | 99.5% | 93.2% | 98.1% |
| Memory-Augmented Networks | 98.4% | 99.6% | 95.0% | 98.6% |
| **MAML (convolutional)** | **98.7 ± 0.4%** | **99.9 ± 0.1%** | **95.8 ± 0.3%** | **98.9 ± 0.2%** |

### 7.2 MiniImageNet Results

| Method | 5-way 1-shot | 5-way 5-shot |
|---|---:|---:|
| Fine-tuning baseline | 28.86 ± 0.54% | 49.79 ± 0.79% |
| Nearest Neighbor baseline | 41.08 ± 0.70% | 51.04 ± 0.65% |
| Matching Networks | 43.56 ± 0.84% | 55.31 ± 0.73% |
| Meta-Learner LSTM | 43.44 ± 0.77% | 60.60 ± 0.71% |
| **MAML, first-order approximation** | **48.07 ± 1.75%** | **63.15 ± 0.91%** |
| MAML, full second-order | 48.70 ± 1.84% | 63.11 ± 0.92% |

### 7.3 Result Interpretation

- On Omniglot, convolutional MAML achieves 98.7% accuracy in 5-way 1-shot classification and 99.9% in 5-way 5-shot classification.
- On MiniImageNet, full MAML achieves 48.70% in 1-shot and 63.11% in 5-shot classification.
- The first-order approximation performs very similarly to full MAML on MiniImageNet.
- The results demonstrate that learning an initialization for rapid adaptation can be effective across different few-shot classification tasks.

**Important note:** The original paper reports the first-order comparison on MiniImageNet. It does not report the corresponding first-order values for the Omniglot columns in Table 1. The Omniglot first-order results should therefore not be inferred from the MiniImageNet comparison.

---

## 8. First-Order MAML (FOMAML)

Full MAML differentiates through the inner-loop gradient. This requires second-order derivative computation and increases computational cost.

First-Order MAML (**FOMAML**) simplifies the meta-gradient by ignoring the second-order terms. It approximates the derivative of the adapted parameters with respect to the initial parameters as the identity:

\[
\frac{\partial \theta'_i}{\partial \theta}
\approx I
\]

The resulting approximation uses the query-loss gradient evaluated at the adapted parameters:

\[
\nabla_{\theta'_i}
\mathcal{L}_{\mathcal{T}_i}
\left(f_{\theta'_i};\mathcal{D}'_i\right)
\]

### 8.1 Full MAML vs. FOMAML

| Dimension | Full MAML | FOMAML |
|---|---|---|
| Inner-loop adaptation | Gradient descent | Gradient descent |
| Second-order derivatives | Included | Ignored |
| Computational cost | Higher | Lower |
| Meta-gradient | Differentiates through the inner update | Uses a first-order approximation |
| MiniImageNet 1-shot accuracy | 48.70 ± 1.84% | 48.07 ± 1.75% |
| MiniImageNet 5-shot accuracy | 63.11 ± 0.92% | 63.15 ± 0.91% |

The paper reports that omitting the second-order computation produced approximately a **33% speed-up in network computation** in its MiniImageNet comparison, while achieving nearly the same accuracy.

---

## 9. Advantages and Limitations

### 9.1 Advantages

1. **Flexible architecture:** MAML does not require a specific meta-learning architecture. It can be used with fully connected, convolutional, and recurrent networks.
2. **Multiple learning domains:** The paper demonstrates MAML in regression, classification, and reinforcement learning.
3. **Fast adaptation:** A model can adapt to a new task using a small number of examples and gradient updates.
4. **No separate learned optimizer:** MAML does not introduce an additional learned update network.
5. **Further fine-tuning:** Since MAML learns an initialization, the model can continue adapting with additional data and gradient steps.

### 9.2 Limitations and Practical Considerations

1. **Computational cost:** Full MAML requires differentiating through the inner-loop update, which introduces second-order computation.
2. **Memory requirements:** Retaining the computation graph for inner-loop updates can increase memory usage during meta-training.
3. **Hyperparameter sensitivity:** Performance depends on choices such as the inner-loop learning rate, number of adaptation steps, and meta-learning rate.
4. **Task-distribution dependence:** MAML learns an initialization for a particular distribution of tasks. If test tasks are substantially different from the meta-training tasks, adaptation may be less effective.
5. **Training complexity:** The nested inner and outer optimization loops make implementation and debugging more involved than ordinary supervised training.

The task-distribution and hyperparameter points are practical considerations of the method; they should not be interpreted as additional numerical findings from the paper's Table 1.

---

## 10. Comparison with Previously Reviewed Methods

This section compares MAML with Prototypical Networks and MPA, which were reviewed earlier in this project. The MPA description follows the project's earlier review; consult that paper's original source before using the comparison as a formal literature claim.

| Dimension | Prototypical Networks (2017) | MPA (2026) | MAML (2017) |
|---|---|---|---|
| Main approach | Metric-based meta-learning | Multimodal prototype augmentation | Optimization-based meta-learning |
| Main idea | Learns an embedding space and represents each class using a prototype | Enriches visual prototypes with semantic and multimodal information | Learns an initialization that can be rapidly fine-tuned |
| Test-time adaptation | Computes class prototypes; no gradient-based model update is required | Uses augmented features and a classifier, as described in the earlier project review | Updates model parameters using gradient descent |
| Main modality | Vision | Vision and text, according to the earlier project review | Depends on the task and model |
| Task scope | Primarily few-shot classification | Few-shot image classification, according to the earlier project review | Classification, regression, and reinforcement learning |
| Main trade-off | Simple and efficient inference, but does not fine-tune the feature extractor for each task | Uses semantic information but depends on additional pretrained components | Flexible adaptation, but meta-training can be computationally expensive |

### 10.1 Key Difference

The main difference is how the methods adapt to a new task:

- **Prototypical Networks** classify examples by comparing their embeddings with class prototypes.
- **MPA** enriches prototype representations using additional semantic information, as summarized in the earlier project review.
- **MAML** updates the model's parameters through gradient descent, starting from a meta-learned initialization.

MAML is therefore an optimization-based method, while Prototypical Networks are metric-based.

---

## 11. Reproduction Plan and Results

The following table is a tracking template for the local Colab reproduction. The entries marked as pending are **not results from the original paper**.

### 11.1 Planned Experiments

| Experiment | Dataset | Setting | Planned inner-loop setup | Status |
|---|---|---|---|---|
| Run 01 | Omniglot | 5-way 1-shot | 1 update, \(\alpha = 0.4\) | Pending |
| Run 02 | Omniglot | 5-way 5-shot | 1 update, \(\alpha = 0.4\) | Pending |
| Run 03 | MiniImageNet | 5-way 1-shot | 5 training updates, \(\alpha = 0.01\) | Not started |
| Run 04 | MiniImageNet | 5-way 5-shot | 5 training updates, \(\alpha = 0.01\) | Not started |

### 11.2 Results Tracking

| Experiment | Original paper accuracy | Our reproduction accuracy | Difference |
|---|---:|---:|---:|
| Omniglot 5-way 1-shot | 98.7 ± 0.4% | Pending | Pending |
| Omniglot 5-way 5-shot | 99.9 ± 0.1% | Pending | Pending |
| MiniImageNet 5-way 1-shot | 48.70 ± 1.84% | Pending | Pending |
| MiniImageNet 5-way 5-shot | 63.11 ± 0.92% | Pending | Pending |

### 11.3 Reproduction Notes

For a meaningful comparison with the paper:

- Keep the training, validation, and test classes separate.
- Use the same N-way and K-shot evaluation protocol.
- Record the number of inner-loop updates and both learning rates.
- Evaluate on held-out tasks rather than tasks used for meta-training.
- Report the mean accuracy and confidence interval across evaluation tasks.
- Record the random seed, training iterations, runtime, and hardware.
- Clearly label any deviations from the original experimental setup.

**Reproduction status:** No local accuracy values are claimed in this review until the Colab experiments have been run and evaluated.

---

## 12. Key Takeaways

1. MAML learns a model initialization that is easy to adapt to new tasks.
2. It uses ordinary gradient descent for task-specific adaptation.
3. Its meta-objective evaluates the model after adaptation, using query data.
4. Full MAML uses second-order derivatives, while FOMAML removes these terms to reduce computational cost.
5. The original paper demonstrates the method on regression, few-shot classification, and reinforcement learning.
6. On MiniImageNet, FOMAML achieves accuracy close to full MAML while reducing computation.

**Overall conclusion:** MAML is an important optimization-based meta-learning method because it learns not simply to perform well on existing tasks, but to become easy to fine-tune on new tasks.

---

## 13. References

1. **Finn, C., Abbeel, P., & Levine, S. (2017).** Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML)*, PMLR 70, 1126–1135. [Paper](https://proceedings.mlr.press/v70/finn17a.html) · [arXiv:1703.03400](https://arxiv.org/abs/1703.03400)

2. **Snell, J., Swersky, K., & Zemel, R. (2017).** Prototypical Networks for Few-shot Learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 30. [arXiv:1703.05175](https://arxiv.org/abs/1703.05175)

3. **Vinyals, O., et al. (2016).** Matching Networks for One Shot Learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 29. [arXiv:1606.04080](https://arxiv.org/abs/1606.04080)

4. **Ravi, S., & Larochelle, H. (2017).** Optimization as a Model for Few-Shot Learning. *International Conference on Learning Representations (ICLR)*. [arXiv:1606.04474](https://arxiv.org/abs/1606.04474)

5. **Nichol, A., Achiam, J., & Schulman, J. (2018).** On First-Order Meta-Learning Algorithms. [arXiv:1803.02999](https://arxiv.org/abs/1803.02999)

---

*This review distinguishes the results reported in the original MAML paper from experiments planned for local reproduction. Update Section 11 only after running the experiments.*
