# License scope

The CELIA contributors license the following CELIA-original code files under the [MIT License](LICENSE-CELIA-MIT). This file list defines the scope of that grant in this release:

- `evaluation/multimodal/dataset_zero_shot.py`
- `evaluation/multimodal/infer_image.py`
- `evaluation/multimodal/infer_retrieval_pairs.py`
- `evaluation/multimodal/run_alignment_eval.py`
- `evaluation/multimodal/run_retrieval.py`
- `evaluation/multimodal/run_vqa_eval.py`
- `evaluation/multimodal/run_zero_shot.py`
- `evaluation/visual/classification_metrics.py`
- `evaluation/visual/counting.py`
- `evaluation/visual/cross_dataset_linear_probe.py`
- `evaluation/visual/detection.py`
- `evaluation/visual/detection_components.py`
- `evaluation/visual/extract_features.py`
- `evaluation/visual/few_shot.py`
- `evaluation/visual/infer_image.py`
- `evaluation/visual/knn.py`
- `evaluation/visual/limited_label.py`
- `evaluation/visual/linear.py`
- `evaluation/visual/linear_from_features.py`
- `evaluation/visual/segmentation.py`
- `runtime/cyto_runtime/__init__.py`
- `runtime/cyto_runtime/backbone.py`
- `runtime/cyto_runtime/loaders.py`
- `runtime/cyto_runtime/preprocessing.py`
- `runtime/multimodal/__init__.py`
- `runtime/multimodal/evaluation.py`
- `runtime/multimodal/model.py`
- `runtime/multimodal/vqa/__init__.py`
- `runtime/multimodal/vqa/model.py`

The MIT grant above does not change the terms applicable to third-party components, models or data. In particular, the bundled `runtime/dinov3/` code and applicable DINOv3 derivatives are governed by the [DINOv3 License](LICENSE.md); preserve its license text and copyright notices. CELIA visual weights derived from DINOv3 are subject to the applicable DINOv3 terms. Qwen2.5-3B-Instruct and any distributed materials or derivatives are subject to the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE). Other models and software retain their respective licenses.

The MIT grant does not cover model weights, datasets, example images, prompts, captions, questions or other example data. Their respective rights and access terms continue to apply. Documentation and other files not listed above are outside the scope of this MIT grant.
