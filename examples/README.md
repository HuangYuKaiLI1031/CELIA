# CELIA inference examples

The [inference guide](../README.md) shows how to load CELIA and run each example on your own images. Run the commands below from the CELIA directory after [installing the dependencies and base models](../README.md#installation).

## Match images and captions from a CSV

Create a UTF-8 CSV with one row per image–caption pair. Give each pair a unique `pair_id`. The `image_path` is relative to the directory passed as `--image-root`. Quote captions that contain a comma.

```csv
pair_id,image_path,full_caption
pair_004,images/pair_004.jpg,A basophil with coarse purple granules.
pair_005,images/pair_005.jpg,An eosinophil with a segmented nucleus and red granules.
```

Run the example with the [six supplied pairs](alignment/retrieval_pairs.csv).

```sh
python evaluation/multimodal/infer_retrieval_pairs.py --pairs examples/alignment/retrieval_pairs.csv --image-root examples/alignment --output results/retrieval_pairs.csv
```

The output CSV has one row per image and one column per caption. Read across a row to find the best matching caption, or down a column to find the best matching image.

The three cervical images come from Singpath-CytoText. The three peripheral blood images come from PBC and use WBCAtt morphological annotations. The [source guide](alignment/README.md) identifies the images and links to the original providers.

## Try the VQA examples

The [example questions](vqa/questions.jsonl) contain four questions for each of ten cell images. To try one in the [VQA guide](../README.md#answer-a-question-about-an-image), open the file as JSON Lines and select one record. Use its `question` text as written. Resolve its `image` path relative to `examples/vqa/`. Choose `["A", "B", "C", "D"]` for a four-option question or `["Yes", "No"]` for a yes/no question.

The images are cell crops from the Acute Promyelocytic Leukemia dataset used in the DeepAPL study. The questions were prepared for CELIA. Each record’s `source_metadata.target_source_key` identifies the original crop. [DeepAPL repository](https://github.com/sidhomj/DeepAPL) · [APL dataset](https://springernature.figshare.com/articles/dataset/14294675) · [Sidhom et al., 2021](https://doi.org/10.1038/s41698-021-00179-y)

The complete semantic evaluation package will be released after manuscript acceptance.
