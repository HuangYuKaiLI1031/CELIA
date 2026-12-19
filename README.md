# CELIA

**A cell-aware vision–language foundation model for cytopathology**

CELIA (Cell-aware Encoder with Language–Image Alignment) is a cell-aware vision–language foundation model for cytopathology. Its visual encoder was pretrained on 998,150 images from eight cytopathology settings, using cell-probability maps to guide image-view and masked-target selection.

The released checkpoints support [image embedding extraction](#extract-image-embeddings), [image–text matching](#match-an-image-to-text) and [structured visual question answering](#answer-a-question-about-an-image).

## Contents

- [Installation and model weights](#installation)
- [Image embeddings](#extract-image-embeddings)
- [Image–text matching](#match-an-image-to-text)
- [Structured visual question answering](#answer-a-question-about-an-image)
- [Benchmark evaluation](#benchmark-evaluation)
- [External visual-transfer datasets](#external-visual-transfer-datasets)
- [Acknowledgements](#acknowledgements) and [licenses](#licenses)

## Installation

Clone the repository and enter the CELIA directory.

```sh
git clone https://github.com/HuangYuKaiLI1031/CELIA.git
cd CELIA
```

Install the Python dependencies. Use Python 3.10 or later and a PyTorch build for your device. Ascend users also need a matching `torch_npu` installation.

```sh
python -m pip install -r requirements.txt
```

### Model weights

Download `CELIA-weights.zip` from [Zenodo](https://doi.org/10.5281/zenodo.24182807). Create a `weights/` directory in the repository root and extract the three `.pth` files into it. For multimodal inference, download the third-party base model for your task, including its configuration, tokenizer and weights, from the linked revision.

| Task | CELIA checkpoints | Base model to download |
| --- | --- | --- |
| Image embeddings | `CELIA_visual.pth` | None |
| Image–text matching | `CELIA_visual.pth` and `CELIA_alignment.pth` | [PubMedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext/tree/e1354b7a3a09615f6aba48dfad4b7a613eef7062) → `base_models/pubmedbert/` |
| Structured VQA | `CELIA_visual.pth` and `CELIA_vqa.pth` | [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) → `base_models/qwen2.5-3b/` |

### Shared setup

Run the following setup once in a Python session or notebook started from the CELIA directory. The Python examples below build on this setup.

```python
import sys
from pathlib import Path

import torch
from PIL import Image

root = Path.cwd()
sys.path.insert(0, str(root / "runtime"))
from cyto_runtime.loaders import resolve_device

device = resolve_device("auto")  # Or use "cpu", "cuda:0" or "npu:0".

def read_image(path, transform):
    with Image.open(path) as image:
        return transform(image.convert("RGB")).unsqueeze(0).to(device)
```

## Extract image embeddings

Pass the path to a PNG or JPEG. The encoder returns one 1,024-dimensional vector for the whole image and one vector for each patch in the 14 × 14 grid.

```python
from cyto_runtime import build_classification_preprocess, load_backbone

encoder = load_backbone(root / "weights/CELIA_visual.pth").to(device).eval()
image = read_image("examples/alignment/images/pair_004.jpg", build_classification_preprocess())

with torch.inference_mode():
    features = encoder.forward_features(image)
    image_embedding = features["x_norm_clstoken"]     # (1, 1024)
    patch_embeddings = features["x_norm_patchtokens"]  # (1, 196, 1024)
```

Use the command-line version to save both arrays directly to an `.npz` file.

```sh
python evaluation/visual/infer_image.py --image examples/alignment/images/pair_004.jpg --output results/embeddings.npz
```

## Match an image to text

Supply an image and a list of candidate texts in English. To compare class labels for a blood cell, use `["basophil", "eosinophil"]`. The example below adds morphological details to each label.

```python
from torch.nn.functional import normalize
from cyto_runtime import build_multimodal_preprocess, load_alignment_model

model, tokenizer = load_alignment_model(root, device=str(device))
image = read_image("examples/alignment/images/pair_004.jpg", build_multimodal_preprocess())
candidate_texts = [
    "A basophil with coarse purple granules.",
    "An eosinophil with a segmented nucleus and red granules.",
]

with torch.inference_mode():
    image_features, _, _ = model.visual_model(image)
    text_features = model.text_model.encode_texts(tokenizer, candidate_texts, device)
    image_embeddings = normalize(image_features.float(), dim=-1)
    text_embeddings = normalize(text_features.float(), dim=-1)
    scores = (image_embeddings @ text_embeddings.T)[0]

for text, score in zip(candidate_texts, scores.tolist()):
    print(f"{score:.3f}  {text}")
```

Each score is the cosine similarity between the image and each candidate text. Higher values indicate a closer match. For a set of images and captions in a CSV file, see the [batch example and input format](examples/README.md#match-images-and-captions-from-a-csv).

## Answer a question about an image

**Built with Qwen.**

Supply an image and an English yes/no or four-option question. The model scores the candidate answer tokens and returns the highest-scoring answer. This example takes a single cell image and a yes/no question.

```python
from cyto_runtime import build_multimodal_preprocess, load_vqa_model

model, tokenizer = load_vqa_model(root, device=str(device))
dtype = next(model.projector.parameters()).dtype
model.to(dtype=dtype)
image_path = "examples/vqa/images/789d1eec2437c5b4f163b49fea60aa5744610417.jpg"
image = read_image(image_path, build_multimodal_preprocess()).to(dtype=dtype)

def token_ids(text):
    return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

@torch.inference_mode()
def ask(image, question, choices):
    # Insert the image between the user role and the question.
    start = "<|im_start|>system\nYou are a cytopathology assistant.<|im_end|>\n<|im_start|>user\n"
    end = f"\n{question}<|im_end|>\n<|im_start|>assistant\n"
    embed = model.language_model.get_input_embeddings()
    visual_tokens = model.projector(model.vision(image))
    prompt = torch.cat([embed(token_ids(start)), visual_tokens, embed(token_ids(end))], dim=1)
    logits = model.language_model(inputs_embeds=prompt, use_cache=False).logits[0, -1]
    answer_ids = token_ids(choices)[:, 0]
    return choices[logits[answer_ids].argmax().item()]

print(ask(image, "Does this image show a blast cell? Answer yes or no.", ["Yes", "No"]))
```

For a four-option question, include the labelled options in the text and pass the four letters as the allowed answers.

```python
question = "Which label best fits the cell?\nA. Artefact\nB. Myeloblast\nC. Blast, no lineage specified\nD. Plasma cell"
print(ask(image, question, ["A", "B", "C", "D"]))
```

## Benchmark evaluation

The evaluation entry points below operate on user-supplied inputs. Model weights and
base models must be obtained as described above. Dataset access is subject to
the original providers' terms.

### Vision-only evaluation

To extract frozen features, prepare a CSV with columns `image_path`, `label`,
`split` and `dataset_name`. Paths may be relative to `--image-root`.

```sh
python evaluation/visual/extract_features.py \
  --manifest /path/to/visual_manifest.csv --image-root /path/to/images \
  --output results/visual_features.npz --device cpu
```

The feature archive can be used by the following classification entry points.
Linear probing writes both metrics and sample-level predictions.

```sh
python evaluation/visual/linear_from_features.py \
  --features results/visual_features.npz --model CELIA \
  --output-dir results/linear --predictions results/linear_predictions.csv

python evaluation/visual/knn.py \
  --features results/visual_features.npz --output results/knn.json

python evaluation/visual/few_shot.py \
  --features results/visual_features.npz --output results/few_shot.json

python evaluation/visual/limited_label.py \
  --features results/visual_features.npz --output results/limited_label.json \
  --fractions 0.01 0.05 0.10 0.25 1.0
```

The repository also provides `evaluation/visual/segmentation.py`,
`evaluation/visual/detection.py` and `evaluation/visual/counting.py`. These
evaluations require their corresponding source images and annotations.

### Zero-shot recognition

In the paper, zero-shot recognition covered 94,632 images from 13 datasets and
64 concepts (37 seen and 27 unseen in image–text alignment training). For each
image, its source-assigned concept (XXX) defines two prompts:

- `This is a cytology image classified as XXX.`
- `This is not a cytology image classified as XXX.`

Use the cosine-similarity calculation in the [image–text matching example](#match-an-image-to-text)
with `build_alignment_zero_shot_preprocess()`. The query is correctly accepted
if the affirmative prompt has strictly greater similarity than the negative
prompt. Equal scores are counted as incorrect. For each concept, F1 is calculated
as `2 TP / (2 TP + FN)`, where TP and FN are the accepted and rejected positive
queries, respectively. Macro-F1 gives equal weight to concepts overall and
within the seen and unseen groups.

#### Candidate-concept ranking

The repository also provides a utility for ranking text-derived concept
prototypes against images.

Supply an image manifest with `concept_id`, `dataset_name` and either
`image_path` or `resolved_image_path`. The independent concept table must
contain `concept_id` and a text column. For example, when that column is named
`text`, run:

```sh
python evaluation/multimodal/run_zero_shot.py \
  --manifest /path/to/zero_shot_images.csv \
  --concepts /path/to/concept_texts.csv --text-field text \
  --image-root /path/to/images --output-dir results/zero_shot --device auto
```

For dataset-restricted classification, the candidate set for a dataset contains
the concepts represented in that dataset's reference labels. Predictions are
pooled across datasets before concept-level F1 scores are averaged. Global
ranking uses the complete supplied concept bank.

### Cross-modal retrieval

The six-pair example can be run as described in the [batch example and input
format](examples/README.md#match-images-and-captions-from-a-csv). For the
source-annotated bidirectional benchmark, prepare the full retrieval dataset and
its scoring scripts in a separate directory:

```sh
python evaluation/multimodal/run_retrieval.py \
  --data-root /path/to/CELIA_retrieval_eval \
  --output-dir results/retrieval --device auto
```

The data directory must contain `images.jsonl`, the full-caption and
attribute-query text and relevance files under `experiments/`, and
`scripts/make_similarity.py` and `scripts/evaluate_retrieval.py`. Image records
must provide `roi_path`. Both image-to-text and text-to-image retrieval are
evaluated. `--reuse-features` can reuse compatible cached embeddings.

### Structured VQA evaluation

The paper's structured VQA benchmark contains 339,867 questions over 94,032
images from 12 datasets. Supply a compatible question JSONL with an `image`
path for each record and provide the corresponding image root.

```sh
python evaluation/multimodal/run_vqa_eval.py \
  --questions /path/to/questions.jsonl --image-root /path/to/images \
  --output results/vqa.json --device auto
```

The four question formats are random four-way, hard four-way, affirmative
yes/no and negative yes/no. The overall score is the equal-weight mean of the
four format-specific accuracies.

## External visual-transfer datasets

The table below reproduces Supplementary Table 2. The benchmark includes 25 datasets covering 14 classification, 8 segmentation, 6 detection and 3 counting dataset–task evaluations. Classification was evaluated with linear probing and k-nearest neighbours (KNN).

| Dataset | Abbreviation | Classification | Segmentation | Detection | Counting | Source |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| APCData | APC | Yes | — | — | — | [D1](https://doi.org/10.17632/ytd568rh3p.1) |
| Acute Promyelocytic Leukemia | APL | Yes | — | — | — | [D2](https://doi.org/10.6084/m9.figshare.14294675) |
| Brown Multicellular ThinPrep | BMT | Yes | — | — | — | [D3](https://doi.org/10.7303/syn55259257) |
| Images of Cervical Cells with AgNOR Stain Technique | CCAgT | Yes | Yes | — | — | [D4](https://doi.org/10.17632/wg4bpm33hj.2) |
| Cervical Cancer Cell Image Database | CCCID | Yes | — | — | — | [D5](https://doi.org/10.5281/zenodo.18904734) |
| CDetector | CDet | Yes | — | Yes | — | [D6](https://doi.org/10.1016/j.neucom.2021.01.006) |
| Cervix93 | C93 | Yes | — | — | — | [D7](https://arxiv.org/abs/1811.09651) |
| Peripheral Blood Cells | PBC | Yes | — | — | — | [D8](https://doi.org/10.17632/snkd93bnjr.1) |
| SiPaKMeD | SIP | Yes | — | — | — | [D9](https://ieeexplore.ieee.org/document/8451588/) |
| Thyroid Cytology 224px | T224 | Yes | — | — | — | [D10](https://www.kaggle.com/datasets/maximsolopov/thyroid-cytology-224px) |
| Ascites 2020 | Ascites | Yes | — | — | — | [D11](https://doi.org/10.1007/s10120-020-01093-1) |
| Breast cytology | BC | Yes | — | — | — | [D12](https://doi.org/10.5281/zenodo.7890874) |
| CRIC Cervix 2021 | CRIC | Yes | — | — | — | [D13](https://doi.org/10.1038/s41597-021-00933-8) |
| CytoAL | CytoAL | Yes | — | — | — | [D14](https://huggingface.co/datasets/cupofmocha/cytoal-thyroid-cytology-labeled) |
| Annotated PAp smear images for Cell Segmentation 2023 | APACS23 | — | Yes | — | — | [D15](https://doi.org/10.1038/s41597-024-03566-9) |
| Cervical Cell Edge Detection Dataset | CCEDD | — | Yes | — | Yes | [D16](https://doi.org/10.3389/fninf.2022.895290) |
| Cell Instance Segmentation Dataset | CISD | — | Yes | — | — | [D17](https://doi.org/10.5281/zenodo.5938893) |
| ClusterSeg | CSeg | — | Yes | — | — | [D18](https://doi.org/10.1016/j.media.2023.102758) |
| Mendeley-BTTFA | BTTFA | — | Yes | — | — | [D19](https://doi.org/10.17632/jks43dkjj7.1) |
| SegPC-2021: Segmentation of Multiple Myeloma Plasma Cells in Microscopic Images | SegPC | — | Yes | — | — | [D20](https://doi.org/10.1016/j.media.2022.102677) |
| Oral cytology | OC | — | Yes | Yes | — | [D21](https://doi.org/10.5281/zenodo.20686174) |
| HMCHH-TCT-CellDet | HMCHH | — | — | Yes | — | [D22](https://doi.org/10.1038/s41597-025-04374-5) |
| TXL-PBC peripheral blood cell dataset | TXL-PBC | — | — | Yes | Yes | [D23](https://doi.org/10.6084/m9.figshare.27073186) |
| Urine Microscopic Image Dataset | UMID | — | — | Yes | Yes | [D24](https://arxiv.org/abs/2111.10374) |
| Nasal Mucosa Cell Dataset | NMCD | — | — | Yes | — | [D25](https://doi.org/10.1016/j.bspc.2025.109263) |

Yes indicates an evaluated task. A dash indicates a task not evaluated. Oral cytology combines the source aliases used for segmentation and detection. SegPC refers to SegPC-2021, also called TCIA-SegPC. HMCHH refers to HMCHH-TCT-CellDet, called HMCHH-TCT in the detection results.

Dataset access and reuse are subject to provider terms. Obtain third-party images and annotations from the linked sources.

The vision–language evaluations also used [Singpath-CytoText](https://huggingface.co/datasets/zqiu96/Singpath_CytoText) and [WBCAtt](https://rose1.ntu.edu.sg/dataset/WBCAtt/). Pretraining data sources are listed in Supplementary Table 1 of the paper.

### Dataset sources

- **D1** APCData dataset. [doi:10.17632/ytd568rh3p.1](https://doi.org/10.17632/ytd568rh3p.1).
- **D2** Sidhom, J.-W. et al. Data record for the article: Deep learning for diagnosis of acute promyelocytic leukemia via recognition of genomically imprinted morphologic features. Figshare (2021). [doi:10.6084/m9.figshare.14294675](https://doi.org/10.6084/m9.figshare.14294675).
- **D3** Brown Multicellular ThinPrep (BMT) dataset. [doi:10.7303/syn55259257](https://doi.org/10.7303/syn55259257).
- **D4** Images of Cervical Cells with AgNOR Stain Technique (CCAgT) dataset. [doi:10.17632/wg4bpm33hj.2](https://doi.org/10.17632/wg4bpm33hj.2).
- **D5** Cervical Cancer Cell Image Database (CCCID). [doi:10.5281/zenodo.18904734](https://doi.org/10.5281/zenodo.18904734).
- **D6** Liang, Y. et al. Comparison detector for cervical cell/clumps detection in the limited data scenario. *Neurocomputing* **437**, 195–205 (2021). [doi:10.1016/j.neucom.2021.01.006](https://doi.org/10.1016/j.neucom.2021.01.006).
- **D7** Phoulady, H. A. & Mouton, P. R. A New Cervical Cytology Dataset for Nucleus Detection and Image Classification (Cervix93) and Methods for Cervical Nucleus Detection. *arXiv* arXiv:1811.09651 (2018). <https://arxiv.org/abs/1811.09651>.
- **D8** Peripheral Blood Cells (PBC) dataset. [doi:10.17632/snkd93bnjr.1](https://doi.org/10.17632/snkd93bnjr.1).
- **D9** Plissiti, M. E. et al. Sipakmed: A New Dataset for Feature and Image Based Classification of Normal and Pathological Cervical Cells in Pap Smear Images. In *2018 25th IEEE International Conference on Image Processing (ICIP)*, 3144–3148 (IEEE, 2018). [doi:10.1109/ICIP.2018.8451588](https://doi.org/10.1109/ICIP.2018.8451588).
- **D10** Thyroid Cytology 224px (Thyroid-224) dataset. <https://www.kaggle.com/datasets/maximsolopov/thyroid-cytology-224px>.
- **D11** Su, F. et al. Development and validation of a deep learning system for ascites cytopathology interpretation. *Gastric Cancer* **23**, 1041–1050 (2020). [doi:10.1007/s10120-020-01093-1](https://doi.org/10.1007/s10120-020-01093-1).
- **D12** Breast cytology (BC) dataset. [doi:10.5281/zenodo.7890874](https://doi.org/10.5281/zenodo.7890874).
- **D13** Rezende, M. T. et al. Cric searchable image database as a public platform for conventional pap smear cytology data. *Scientific Data* **8**, 151 (2021). [doi:10.1038/s41597-021-00933-8](https://doi.org/10.1038/s41597-021-00933-8).
- **D14** CytoAL thyroid cytology dataset. <https://huggingface.co/datasets/cupofmocha/cytoal-thyroid-cytology-labeled>.
- **D15** Harangi, B. et al. Pixel-wise segmentation of cells in digitized Pap smear images. *Scientific Data* **11**, 733 (2024). [doi:10.1038/s41597-024-03566-9](https://doi.org/10.1038/s41597-024-03566-9).
- **D16** Liu, J. et al. Local label point correction for edge detection of overlapping cervical cells. *Frontiers in Neuroinformatics* **16**, 895290 (2022). [doi:10.3389/fninf.2022.895290](https://doi.org/10.3389/fninf.2022.895290). [Dataset repository](https://github.com/nachifur/LLPC).
- **D17** Cell Instance Segmentation Dataset (CISD). [doi:10.5281/zenodo.5938893](https://doi.org/10.5281/zenodo.5938893).
- **D18** Ke, J. et al. ClusterSeg: A crowd cluster pinpointed nucleus segmentation framework with cross-modality datasets. *Medical Image Analysis* **85**, 102758 (2023). [doi:10.1016/j.media.2023.102758](https://doi.org/10.1016/j.media.2023.102758).
- **D19** Binary Tree-like Network with Two-path Fusion Attention Feature for Cervical Cell Nucleus Segmentation (Mendeley-BTTFA) dataset. [doi:10.17632/jks43dkjj7.1](https://doi.org/10.17632/jks43dkjj7.1).
- **D20** Gupta, A. et al. SegPC-2021: A challenge & dataset on segmentation of Multiple Myeloma plasma cells from microscopic images. *Medical Image Analysis* **83**, 102677 (2023). [doi:10.1016/j.media.2022.102677](https://doi.org/10.1016/j.media.2022.102677).
- **D21** Patil, A. & Jain, G. A multi-center annotated oral cytology dataset for AI-assisted early detection of oral squamous cell carcinoma. Zenodo (2026). [doi:10.5281/zenodo.20686174](https://doi.org/10.5281/zenodo.20686174). [Dataset repository](https://github.com/abhijeetptl5/oral_cyto_dataset).
- **D22** Zhang, X. et al. A large annotated cervical cytology images dataset for AI models to aid cervical cancer screening. *Scientific Data* **12**, 23 (2025). [doi:10.1038/s41597-025-04374-5](https://doi.org/10.1038/s41597-025-04374-5).
- **D23** Gan, L., Li, X. & Wang, X. TXL-PBC_Dataset. Figshare (2025). [doi:10.6084/m9.figshare.27073186](https://doi.org/10.6084/m9.figshare.27073186).
- **D24** Goswami, D. et al. Urine Microscopic Image Dataset. Preprint at [arXiv:2111.10374](https://arxiv.org/abs/2111.10374) (2021). [Dataset repository](https://github.com/dipamgoswami/UMID-Urine-Microscopic-Image-Dataset).
- **D25** Camporeale, M. G. et al. A nasal cytology dataset for object detection and deep learning. *Biomedical Signal Processing and Control* **114**, 109263 (2026). [doi:10.1016/j.bspc.2025.109263](https://doi.org/10.1016/j.bspc.2025.109263).

[Sample images, questions and data sources](examples/README.md)

## Acknowledgements

We thank the [DINOv3 team at Meta](https://github.com/facebookresearch/dinov3) for their code and pretrained models. CELIA's visual encoder was initialised from [DINOv3 ViT-L/16 weights](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m/tree/30c1109559f65dea34316b0d4842d35c5771fe11) distributed via [timm](https://github.com/huggingface/pytorch-image-models), and this repository includes DINOv3 inference components.

We thank the developers of [Cellpose-SAM](https://github.com/MouseLand/cellpose), used to generate cell-probability maps for visual pretraining; [PubMedBERT/BiomedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext), used for vision–language alignment; [Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct), used to generate category and visual descriptions; and [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), used for structured VQA.

We thank the teams behind the [CROWN](https://github.com/LexieK7/CROWN) ([weights](https://huggingface.co/LexieK/Crown)) and [UNI](https://github.com/MahmoodLab/UNI) comparison models, and the contributors of the datasets referenced above and in the paper.

This work also uses [PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision), [Transformers](https://github.com/huggingface/transformers), [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy), [pandas](https://github.com/pandas-dev/pandas), [scikit-learn](https://github.com/scikit-learn/scikit-learn), [openpyxl](https://foss.heptapod.net/openpyxl/openpyxl), [Pillow](https://github.com/python-pillow/Pillow), [PyYAML](https://github.com/yaml/pyyaml) and [filelock](https://github.com/tox-dev/filelock). We thank their contributors.

## Citing DINOv3

For DINOv3, please cite Siméoni et al., [DINOv3](https://arxiv.org/abs/2508.10104) (2025). The official repository provides the [BibTeX citation](https://github.com/facebookresearch/dinov3#citing-dinov3).

## Licenses

The CELIA-original code files listed in the [license scope](LICENSE-SCOPE.md) are released under the [MIT License](LICENSE-CELIA-MIT). The bundled DINOv3 components and CELIA visual weights derived from DINOv3 are subject to the [DINOv3 License](LICENSE.md). Distributions of DINOv3 materials or their derivatives must include a copy of that license. The root `LICENSE.md` contains the DINOv3 License.

The [Qwen2.5-3B-Instruct base model](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) is subject to the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE), which permits non-commercial research and evaluation. Redistribution of its materials or derivatives is subject to that license. Other third-party models, software and datasets are subject to their respective licenses and access terms.
