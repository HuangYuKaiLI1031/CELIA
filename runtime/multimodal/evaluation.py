from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F


@torch.no_grad()
def retrieval_metrics(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    concept_ids: torch.Tensor,
    ks=(1, 5, 10),
) -> dict[str, float]:
    """Instance-level multi-positive retrieval (legacy caption-level protocol)."""
    image_features = F.normalize(image_features.float(), dim=-1)
    text_features = F.normalize(text_features.float(), dim=-1)
    sim = image_features @ text_features.T
    positives = concept_ids[:, None].eq(concept_ids[None, :])
    result: dict[str, float] = {}
    for name, scores, pos in [("i2t", sim, positives), ("t2i", sim.T, positives.T)]:
        order = scores.argsort(dim=1, descending=True)
        ranks = []
        for i in range(scores.shape[0]):
            ranked_pos = pos[i].gather(0, order[i])
            hit_pos = ranked_pos.nonzero(as_tuple=False)
            ranks.append(float(hit_pos[0, 0].item() + 1) if hit_pos.numel() else float(scores.shape[1] + 1))
        ranks_t = torch.tensor(ranks)
        for k in ks:
            hit = pos.gather(1, order[:, : min(k, order.shape[1])]).any(dim=1).float().mean()
            result[f"{name}_r@{k}"] = float(hit)
        result[f"{name}_mrr"] = float((1.0 / ranks_t).mean())
        result[f"{name}_mean_rank"] = float(ranks_t.mean())
        result[f"{name}_median_rank"] = float(ranks_t.median())
        # Multi-positive mAP: average precision per query, then mean.
        aps = []
        for i in range(scores.shape[0]):
            ranked_pos = pos[i].gather(0, order[i]).float()
            n_pos = float(ranked_pos.sum().item())
            if n_pos <= 0:
                continue
            cum = ranked_pos.cumsum(0)
            precision_at = cum / torch.arange(1, ranked_pos.numel() + 1, dtype=torch.float32)
            aps.append(float((precision_at * ranked_pos).sum().item() / n_pos))
        result[f"{name}_map"] = float(sum(aps) / len(aps)) if aps else 0.0
    recall_keys = [k for k in result if "_r@" in k]
    result["mean_recall"] = float(sum(result[k] for k in recall_keys) / max(1, len(recall_keys)))
    return result


@torch.no_grad()
def classification_rank_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ks=(1, 5, 10),
    *,
    include_per_class: bool = False,
) -> dict:
    """Rich closed-set classification / image→class ranking metrics."""
    logits = logits.float()
    labels = labels.long()
    n, c = logits.shape
    order = logits.argsort(dim=1, descending=True)
    # Rank of true class (1-indexed), using the same deterministic ordering as
    # Top-k. Counting only strictly larger scores assigns every tie the same
    # optimistic rank and can disagree with argmax.
    rank_by_class = torch.empty_like(order)
    positions = torch.arange(c, device=order.device).expand(n, c)
    rank_by_class.scatter_(1, order, positions)
    ranks = rank_by_class[torch.arange(n, device=order.device), labels].float() + 1.0
    true_logit = logits[torch.arange(n, device=logits.device), labels]
    pred = order[:, 0]
    hit1 = pred.eq(labels)

    result: dict = {
        "n_images": int(n),
        "n_classes_present": int(labels.unique().numel()),
        "n_classes_total": int(c),
    }
    for k in ks:
        kk = min(k, c)
        hit_k = order[:, :kk].eq(labels[:, None]).any(dim=1).float()
        result[f"top{k}"] = float(hit_k.mean())
        # Macro top-k over classes present in labels.
        macros = []
        for lab in labels.unique():
            mask = labels.eq(lab)
            macros.append(float(hit_k[mask].mean()))
        result[f"macro_top{k}"] = float(sum(macros) / len(macros)) if macros else 0.0

    result["mrr"] = float((1.0 / ranks).mean())
    result["mean_rank"] = float(ranks.mean())
    result["median_rank"] = float(ranks.median())
    result["pct_rank_le_5"] = float((ranks <= 5).float().mean())
    result["pct_rank_le_10"] = float((ranks <= 10).float().mean())

    # Per-class recall / precision for top-1.
    present = labels.unique()
    recalls, precisions, f1s = [], [], []
    supports = []
    per_class = {}
    for lab in present:
        lab_i = int(lab.item())
        support = int(labels.eq(lab).sum().item())
        tp = int((hit1 & labels.eq(lab)).sum().item())
        pred_pos = int(pred.eq(lab).sum().item())
        recall = tp / support if support else 0.0
        precision = tp / pred_pos if pred_pos else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        recalls.append(recall)
        precisions.append(precision)
        f1s.append(f1)
        supports.append(support)
        if include_per_class:
            per_class[str(lab_i)] = {
                "support": support,
                "recall": recall,
                "precision": precision,
                "f1": f1,
                "top1": recall,
            }

    result["macro_recall"] = float(sum(recalls) / len(recalls)) if recalls else 0.0
    result["macro_precision"] = float(sum(precisions) / len(precisions)) if precisions else 0.0
    result["macro_f1"] = float(sum(f1s) / len(f1s)) if f1s else 0.0
    # macro_top1 == macro_recall for single-label classification
    result["balanced_accuracy"] = result["macro_recall"]
    total_support = sum(supports) or 1
    result["weighted_f1"] = float(sum(f * s for f, s in zip(f1s, supports)) / total_support)
    result["weighted_precision"] = float(sum(p * s for p, s in zip(precisions, supports)) / total_support)
    result["weighted_recall"] = float(sum(r * s for r, s in zip(recalls, supports)) / total_support)

    # Similarity margins (assumes cosine logits / similarities).
    pos_sim = true_logit
    masked = logits.clone()
    masked[torch.arange(n), labels] = -float("inf")
    hard_neg = masked.max(dim=1).values
    result["positive_similarity_mean"] = float(pos_sim.mean())
    result["hard_negative_similarity_mean"] = float(hard_neg.mean())
    result["mean_margin"] = float((pos_sim - hard_neg).mean())
    result["median_margin"] = float((pos_sim - hard_neg).median())

    if include_per_class:
        result["per_class"] = per_class
    return result


@torch.no_grad()
def class_level_retrieval_metrics(
    image_features: torch.Tensor,
    class_prototypes: torch.Tensor,
    labels: torch.Tensor,
    ks=(1, 5, 10),
    *,
    include_per_class: bool = False,
) -> dict:
    """Class-level retrieval: images ↔ mean class text prototypes.

    - i2t / image→class: standard closed-set ranking (one positive class per image)
    - t2i / class→image: multi-positive retrieval over images of that class
    """
    image_features = F.normalize(image_features.float(), dim=-1)
    class_prototypes = F.normalize(class_prototypes.float(), dim=-1)
    labels = labels.long()
    sim = image_features @ class_prototypes.T  # [N, C]
    n, c = sim.shape

    i2t = classification_rank_metrics(sim, labels, ks=ks, include_per_class=include_per_class)
    # Alias classification keys with i2t_ prefix for retrieval reports.
    out: dict = {
        "protocol": "class_mean_text_vs_image",
        "n_images": int(n),
        "n_classes": int(c),
    }
    for key, value in i2t.items():
        if key in {"n_images", "n_classes_present", "n_classes_total", "per_class"}:
            continue
        out[f"i2t_{key}"] = value
    # Convenience aliases matching common retrieval naming.
    for k in ks:
        out[f"i2t_r@{k}"] = out[f"i2t_top{k}"]

    # class → image multi-positive
    sim_t = sim.T  # [C, N]
    order = sim_t.argsort(dim=1, descending=True)
    aps, mrrs, mean_ranks = [], [], []
    t2i_hits = {k: [] for k in ks}
    present_classes = labels.unique().tolist()
    for class_idx in present_classes:
        pos = labels.eq(class_idx)
        n_pos = int(pos.sum().item())
        if n_pos == 0:
            continue
        ranked_pos = pos[order[class_idx]].float()
        hit_positions = ranked_pos.nonzero(as_tuple=False)
        first_rank = float(hit_positions[0, 0].item() + 1) if hit_positions.numel() else float(n + 1)
        mrrs.append(1.0 / first_rank)
        mean_ranks.append(first_rank)
        for k in ks:
            t2i_hits[k].append(float(ranked_pos[: min(k, n)].any().item()))
        cum = ranked_pos.cumsum(0)
        precision_at = cum / torch.arange(1, n + 1, dtype=torch.float32)
        aps.append(float((precision_at * ranked_pos).sum().item() / n_pos))

    for k in ks:
        out[f"t2i_r@{k}"] = float(sum(t2i_hits[k]) / len(t2i_hits[k])) if t2i_hits[k] else 0.0
    out["t2i_mrr"] = float(sum(mrrs) / len(mrrs)) if mrrs else 0.0
    out["t2i_mean_rank"] = float(sum(mean_ranks) / len(mean_ranks)) if mean_ranks else 0.0
    out["t2i_map"] = float(sum(aps) / len(aps)) if aps else 0.0
    # mean of i2t and t2i R@k
    r_vals = [out[k] for k in out if "_r@" in k]
    out["mean_recall"] = float(sum(r_vals) / len(r_vals)) if r_vals else 0.0
    out["mean_mrr"] = float((out["i2t_mrr"] + out["t2i_mrr"]) / 2.0)
    if include_per_class and "per_class" in i2t:
        out["i2t_per_class"] = i2t["per_class"]
    return out


@torch.no_grad()
def class_level_retrieval_metrics_by_concept_groups(
    image_features: torch.Tensor,
    class_prototypes: torch.Tensor,
    labels: torch.Tensor,
    concept_groups: dict[str, set[int]],
    ks=(1, 5, 10),
) -> dict[str, dict]:
    """Group full-candidate retrieval metrics by target concept.

    Image-to-text queries are selected by their target concept while retaining every
    class prototype as a candidate. Text-to-image queries are selected by concept
    while retaining the full image gallery. Thus this does not create easier subset
    closed sets.
    """
    image_features = F.normalize(image_features.float(), dim=-1)
    class_prototypes = F.normalize(class_prototypes.float(), dim=-1)
    labels = labels.long()
    logits = image_features @ class_prototypes.T
    n_images, n_classes = logits.shape
    report: dict[str, dict] = {}
    pooled = classification_rank_metrics(logits, labels, ks=ks, include_per_class=True)["per_class"]
    for group_name, group_indices in concept_groups.items():
        selected_classes = sorted(set(group_indices))
        if not selected_classes:
            raise ValueError(f"Concept group is empty: {group_name}")
        invalid = [index for index in selected_classes if index < 0 or index >= n_classes]
        if invalid:
            raise ValueError(f"Concept group {group_name} has invalid class indices: {invalid}")
        image_mask = torch.zeros(n_images, dtype=torch.bool, device=labels.device)
        for class_index in selected_classes:
            image_mask |= labels.eq(class_index)
        if not image_mask.any():
            raise ValueError(f"Concept group has no evaluation images: {group_name}")

        i2t = classification_rank_metrics(logits[image_mask], labels[image_mask], ks=ks)
        class_rows = [pooled[str(i)] for i in selected_classes if str(i) in pooled]
        group_support = sum(row["support"] for row in class_rows)
        for metric in ("precision", "recall", "f1"):
            i2t["macro_" + metric] = sum(row[metric] for row in class_rows) / len(class_rows)
            i2t["weighted_" + metric] = sum(row["support"] * row[metric] for row in class_rows) / group_support
        i2t["balanced_accuracy"] = i2t["macro_recall"]
        group_metrics: dict = {
            "n_images": int(image_mask.sum().item()),
            "n_concepts": len(selected_classes),
            "n_candidate_concepts": n_classes,
            "candidate_space": "all_concepts",
        }
        for key, value in i2t.items():
            if key not in {"n_images", "n_classes_present", "n_classes_total", "per_class"}:
                group_metrics[f"i2t_{key}"] = value
        for k in ks:
            group_metrics[f"i2t_r@{k}"] = group_metrics[f"i2t_top{k}"]

        class_tensor = torch.tensor([i for i in selected_classes if str(i) in pooled], device=logits.device)
        query_logits = logits.T[class_tensor]
        order = query_logits.argsort(dim=1, descending=True)
        hits = {k: [] for k in ks}
        aps, mrrs, mean_ranks = [], [], []
        for row_index, class_index in enumerate(class_tensor.tolist()):
            positives = labels.eq(class_index)
            ranked = positives[order[row_index]].float()
            positions = ranked.nonzero(as_tuple=False)
            first_rank = float(positions[0, 0].item() + 1)
            mrrs.append(1.0 / first_rank)
            mean_ranks.append(first_rank)
            for k in ks:
                hits[k].append(float(ranked[: min(k, n_images)].any().item()))
            precision_at = ranked.cumsum(0) / torch.arange(1, n_images + 1, dtype=torch.float32, device=ranked.device)
            aps.append(float((precision_at * ranked).sum().item() / positives.sum().item()))
        for k in ks:
            group_metrics[f"t2i_r@{k}"] = float(sum(hits[k]) / len(hits[k]))
        group_metrics["t2i_mrr"] = float(sum(mrrs) / len(mrrs))
        group_metrics["t2i_mean_rank"] = float(sum(mean_ranks) / len(mean_ranks))
        group_metrics["t2i_map"] = float(sum(aps) / len(aps))
        recalls = [group_metrics[key] for key in group_metrics if "_r@" in key]
        group_metrics["mean_recall"] = float(sum(recalls) / len(recalls))
        group_metrics["mean_mrr"] = float((group_metrics["i2t_mrr"] + group_metrics["t2i_mrr"]) / 2)
        report[group_name] = group_metrics
    return report


def group_by_dataset_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    dataset_names: list[str],
    ks=(1, 5, 10),
) -> dict[str, dict]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, name in enumerate(dataset_names):
        groups[name].append(index)
    by_dataset = {}
    for name, indices in sorted(groups.items()):
        idx = torch.tensor(indices, dtype=torch.long)
        by_dataset[name] = {
            "n": len(indices),
            **classification_rank_metrics(logits[idx], labels[idx], ks=ks, include_per_class=False),
        }
    return by_dataset
