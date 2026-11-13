"""Score zero-shot classification using the concepts represented in each dataset."""
import numpy as np


def class_summary(truth, predictions, classes):
    def counts(values):
        return np.bincount(values, minlength=int(max(truth.max(), predictions.max(), classes.max())) + 1)[classes]

    support = counts(truth)
    predicted = counts(predictions)
    correct = counts(truth[truth == predictions])
    f1 = 2 * correct / np.maximum(support + predicted, 1)
    recall = correct / np.maximum(support, 1)
    return {"macro_f1": float(f1.mean()), "balanced_accuracy": float(recall.mean()),
            "n_concepts": len(classes), "n_images": int(support.sum())}


def dataset_candidate_metrics(scores, truth, datasets, concepts, concept_groups=None):
    truth = np.asarray(truth)
    datasets = np.asarray(datasets)
    predictions = np.empty_like(truth)
    by_dataset = {}
    for dataset in np.unique(datasets):
        rows = np.flatnonzero(datasets == dataset)
        candidates = np.unique(truth[rows])
        best = scores[np.ix_(rows, candidates)].argmax(axis=1)
        predictions[rows] = candidates[best]
        by_dataset[str(dataset)] = {
            **class_summary(truth[rows], predictions[rows], candidates),
            "candidate_concepts": [concepts[i] for i in candidates],
        }
    present = np.unique(truth)
    result = {"by_dataset": by_dataset, "overall": class_summary(truth, predictions, present)}
    if concept_groups:
        lookup = {concept: i for i, concept in enumerate(concepts)}
        grouped = {}
        for name, members in concept_groups.items():
            if not isinstance(members, list) or not members:
                raise ValueError(f"{name}: expected a nonempty list of concept IDs")
            indices = np.array(sorted({lookup[concept] for concept in members}))
            if not np.isin(indices, present).all():
                raise ValueError(f"{name}: group contains concepts without evaluation images")
            grouped[name] = class_summary(truth, predictions, indices)
        result["by_concept_group"] = grouped
    return result
