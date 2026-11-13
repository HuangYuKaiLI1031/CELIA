# Retrieval pairs and image sources

The [retrieval manifest](retrieval_pairs.csv) pairs each of six cytology images with a caption describing its category and morphology. The example scores each image against all six full captions.

| Pair IDs | Specimen | Source |
| --- | --- | --- |
| `pair_001`–`pair_003` | Cervical cytology | [Singpath-CytoText dataset](https://huggingface.co/datasets/zqiu96/Singpath_CytoText) |
| `pair_004`–`pair_006` | Peripheral blood, one basophil, one eosinophil and one lymphocyte | [PBC images, Acevedo et al.](https://doi.org/10.17632/snkd93bnjr.1) and [WBCAtt morphological annotations, Tsutsui et al.](https://rose1.ntu.edu.sg/dataset/WBCAtt/) |

## Reading the manifest

`image_path` is relative to this directory. The `dataset`, `image_id` and `text_id` fields identify each pair’s source dataset and benchmark records. The `concept_id` and `concept_name` fields give the canonical cytological label. The `full_caption` field combines this label with a morphological description and is the text input to the example. The `morphology_only` field records the description used for within-concept retrieval.

## Reading the scores

Follow the [example command](../README.md) from the CELIA directory. In the resulting CSV, `image_pair_id` identifies the image and columns such as `text_pair_001` identify the caption. For example, the value in row `pair_004`, column `text_pair_005`, is the cosine similarity between the basophil image and the eosinophil caption. A higher score indicates a closer match in CELIA’s alignment space.
