# CELIA

**A cell-aware vision–language foundation model for cytopathology**

CELIA (Cell-aware Encoder with Language–Image Alignment) was developed for cytology specimens ranging from peripheral blood smears to thyroid aspirates. We pretrained its visual encoder on 998,150 images spanning eight cytopathology settings, using cell-probability maps to guide the selection of image crops and patches to mask.

Use the pretrained checkpoints to [extract image embeddings](#extract-image-embeddings), [match images to class labels or morphological descriptions](#match-an-image-to-text), or [answer structured questions about an image](#answer-a-question-about-an-image).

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

Download `CELIA-weights.zip` using the Zenodo link in the paper's Code availability section. Create a `weights/` directory in the repository root and extract the three `.pth` files into it. For multimodal inference, download the third-party base model for your task, including its configuration, tokenizer and weights, from the linked revision.

| Task | CELIA checkpoints | Base model to download |
| --- | --- | --- |
| Image embeddings | `CELIA_visual.pth` | None |
| Image–text matching | `CELIA_visual.pth` and `CELIA_alignment.pth` | [PubMedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext/tree/e1354b7a3a09615f6aba48dfad4b7a613eef7062) → `base_models/pubmedbert/` |
| Structured VQA | `CELIA_visual.pth` and `CELIA_vqa.pth` | [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) → `base_models/qwen2.5-3b/` |

Run this setup once in a Python session or notebook started from the CELIA directory. Then run the example for your task.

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

Supply an image and an English yes/no or four-option question. The model scores the allowed answers and returns the highest-scoring one. This example takes a single cell image and a yes/no question.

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

[Sample images, questions and data sources](examples/README.md) · [DINOv3 License](LICENSE.md) · [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE). Built with Qwen.
