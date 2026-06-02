# Explaining the Black Box: A Technical Investigation of LIME and Grad-CAM

> COM772 — Emerging and Advanced Topics in AI | Ulster University (2025–2026)  
> Samuel Emmanuel · B01006509

A hands-on investigation into Explainable AI (XAI) using two complementary interpretability methods — LIME and Grad-CAM — applied to a 120-class dog breed image classifier on the Stanford Dogs Dataset. Experiments probe not just *what* the model predicts, but *why*, validating model robustness through superpixel attribution, occlusion sensitivity, and gradient-weighted heatmaps.

---

## The Problem

Deep neural networks are notoriously opaque. The black-box nature of these systems — where inputs enter and outputs emerge without interpretable reasoning — creates serious challenges around trust, liability, regulatory compliance, and bias detection. This investigation treats that opacity as the primary problem and XAI methods as the experimental tool for addressing it.

---

## Technical Setup

| Component | Detail |
|-----------|--------|
| **Environment** | Google Colab (CPU) |
| **Dataset** | Stanford Dogs Dataset — 120 classes, 20,580 images |
| **Model** | `jhoppanne/Dogs-Breed-Image-Classification-V2` (Hugging Face) |
| **Architecture** | ResNet-based CNN (pre-trained, evaluation mode) |
| **Other Models Tried** | ResNet-50 (Transfer Learning, ImageNet weights) — abandoned due to data sparsity / overfitting across 120 classes |
| **XAI Libraries** | `lime`, `grad-cam`, `shap`, `pytorch-grad-cam` |

---

## Project Structure

```
Section 1 — Setup
    └── Dependency installation → HuggingFace login → Drive mount
        → Load pretrained model (eval mode, CPU/GPU)

Section 2 — Function Definitions & Basic Testing
    └── get_probs() → Prediction + confidence score + full 120-class distribution
    └── lime_predict_func() → LIME-compatible batch prediction wrapper
    └── Test images loaded → Top-3 predictions validated across 5 sample images

Section 3 — Experiments
    ├── 3.1–3.2  Grad-CAM Heatmap Generation (2 images)
    ├── 3.3–3.6  LIME Explanations (50 vs 500 perturbed samples)
    └── 3.7      Grad-CAM Occlusion Sensitivity Test
```

---

## Experiments

### Grad-CAM Experiments

Grad-CAM examines gradient information flowing through the final convolutional layer of the ResNet encoder, producing colour-coded heatmaps that spatially localise the features driving each prediction.

**Experiment 1 — Chihuahua / Papillon (my_image)**

The raw heatmap concentrates activation on the dog's head and facial region. The smoothed heatmap (Gaussian blur, kernel 11×11) confirms the face and ear structure as the primary discriminative region.

**Experiment 2 — Great Dane (my_image5)**

Activation centres on the dog's chest, neck, and head region — consistent with the model attending to body proportions and posture. Results are interpretable and breed-appropriate.

```
Target layer: wrapped_model.model.resnet.encoder.stages[-1]
Heatmap smoothing: cv2.GaussianBlur(heatmap_resized, (11, 11), 0)
Overlay opacity: alpha=0.5
```

---

### LIME Experiments

LIME perturbs the input image into a set of variants (superpixel masking), queries the model on each variant, weights results by proximity to the original, and fits a local surrogate linear model to identify which superpixels most positively contributed to the top prediction.

**Experiment 1 — 50 Perturbed Samples (Otterhound)**

```python
explainer.explain_instance(image=img_np, classifier_fn=lime_predict_func,
                            top_labels=5, hide_color=0, num_samples=50)
```

With 50 samples, the explanation is fast but coarser — superpixel boundaries around the dog's body are identified but with some noise.

**Experiment 2 — 500 Perturbed Samples (Otterhound)**

```python
num_samples=500
```

With 500 samples, the attribution map is substantially more stable and precise. The highlighted superpixels converge on the dog's upper body and head — the visually distinctive features of the otterhound. Both experiments identified Label Class 106 (otterhound) as the top predicted label.

**Key LIME finding:** Increasing perturbed samples from 50 → 500 meaningfully improved explanation stability, demonstrating LIME's known sensitivity to the `num_samples` hyperparameter.

---

### Grad-CAM Occlusion Sensitivity Test

A novel compound experiment combining Grad-CAM with occlusion to validate whether the model is genuinely attending to semantically meaningful regions.

**Methodology:**
1. Generate smoothed Grad-CAM heatmap for the image
2. Apply binary threshold at `heatmap_threshold=0.5` to produce a mask
3. Black out the masked region in the original image
4. Re-run prediction on the occluded image
5. Measure confidence drop on the original class

**Result — Great Dane:**

| Metric | Value |
|--------|-------|
| Original predicted breed | Great Dane |
| Original confidence | 28.35% |
| Occluded predicted breed | German Short |
| Occluded confidence | 11.53% |
| Confidence for Great Dane after occlusion | 6.35% |
| **Confidence drop on original class** | **77.61%** |

A 77.61% drop — and a complete change in predicted breed — confirms that the Grad-CAM heatmap was genuinely identifying the regions causally responsible for the classification, not arbitrary activations.

---

## Baseline Prediction Results

Five sample images tested across 3 breeds prior to XAI experiments:

| Image | True Breed | Predicted Breed | Top Confidence |
|-------|-----------|----------------|---------------|
| my_image | Chihuahua | Papillon | 28.10% |
| my_image1 | Chihuahua | Chihuahua ✓ | 25.13% |
| my_image2 | Redbone | Rhodesian ridgeback | 24.57% |
| my_image3 | Redbone | Rhodesian ridgeback | 25.11% |
| my_image4 | Otterhound | Otterhound ✓ | 48.73% |

The moderate confidence scores (25–49%) across 120 fine-grained classes are consistent with the difficulty of the task — many breeds are visually similar and the model was not fine-tuned on this specific subset.

---

## Key Findings

**LIME vs Grad-CAM — Complementary Methods:**

| Dimension | LIME | Grad-CAM |
|-----------|------|----------|
| Mechanism | Perturbation + surrogate linear model | Gradient flow through conv layers |
| Output | Superpixel attribution map | Spatial heatmap |
| Scope | Model-agnostic | CNN-specific |
| Speed | Slower (scales with `num_samples`) | Fast (single forward+backward pass) |
| Granularity | Coarser (superpixel-level) | Spatially smooth |
| Stability | Sensitive to `num_samples` | Consistent across runs |

**Occlusion validation is essential:** Grad-CAM heatmaps are visually compelling, but the occlusion sensitivity test provides empirical confirmation that activations correspond to causally meaningful features. The 77.61% confidence collapse on the Great Dane validates the heatmap.

**Sample count matters in LIME:** 50 samples gave directionally correct but noisy attributions. 500 samples produced substantially more stable and semantically coherent superpixel highlights — important for any production XAI use case.

---

## Social, Legal & Professional Implications

**Social:** XAI methods are fundamental to building trust in AI systems. Opacity breeds justified skepticism — explainability is the mechanism by which AI transitions from a black box to a trustworthy tool.

**Legal:** Under GDPR's right to explanation, models making automated decisions must provide "meaningful information about the logic involved." XAI methods like LIME operationalise this requirement — as demonstrated in the loan default context (COM774), where a rejected applicant could receive a debt-to-income ratio attribution rather than an opaque denial.

**Professional:** In high-stakes domains — clinical diagnosis, credit scoring, hiring — XAI bridges the adoption gap. Healthcare professionals cannot responsibly rely on predictions they cannot interrogate; financial institutions face regulatory liability without auditability.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3 |
| Framework | PyTorch |
| Model Hub | Hugging Face (`transformers`, `AutoModelForImageClassification`) |
| XAI | `lime`, `pytorch-grad-cam`, `shap` |
| Image Processing | Pillow, OpenCV, scikit-image |
| Visualisation | Matplotlib, Seaborn |
| Environment | Google Colab |
| Storage | Google Drive |

---

## Limitations

- **CPU inference only** — the Colab session ran on CPU, limiting experiment scale. GPU would enable larger `num_samples` in LIME without the compute penalty.
- **No quantitative XAI metrics** — explanation quality was assessed visually. Incorporating faithfulness scores (e.g. AOPC, insertion/deletion curves) would strengthen the evaluation.
- **Single model tested** — Grad-CAM is architecture-specific and results may not generalise across transformer-based vision models (e.g. ViT), where attention maps offer a parallel but distinct interpretability mechanism.
- **Moderate base accuracy** — with 25–49% top-1 confidence on a 120-class problem, the model's predictions themselves carry inherent uncertainty that propagates into the XAI explanations.

---

## Future Work

- **SHAP integration** — SHAP (SHapley Additive exPlanations) was installed but not fully deployed; it offers theoretically grounded, game-theoretic attribution that would complement both LIME and Grad-CAM.
- **Transformer attention maps** — comparing Grad-CAM heatmaps against ViT attention rollout would reveal whether gradient-based and attention-based explanations converge on the same regions.
- **Quantitative faithfulness evaluation** — implementing insertion/deletion curves or AOPC scores to move from qualitative visual validation to measurable explanation fidelity.
- **Adversarial robustness testing** — probing whether XAI explanations remain stable under adversarial perturbations, which has direct implications for AI security.

---

## Author

**Samuel Emmanuel** — MSc Artificial Intelligence, Ulster University  
Module: COM772 Emerging and Advanced Topics in AI  
Student ID: B01006509  
Contact: Emmanuel-s1@ulster.ac.uk

---

## License

This project is licensed under the MIT License.
