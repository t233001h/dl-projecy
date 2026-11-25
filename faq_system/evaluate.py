import argparse
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .baselines import LexicalRetriever
from .data import load_faq, load_queries, read_json, validation_faqs, write_json
from .encoder import Encoder
from .metrics import calibrate, predict, ranking_metrics, rejection_metrics
from .retrieval import DenseRetriever


def save_plots(directory, rankings, curves, training_path=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for axis, metric, label in zip(axes, ("top1", "recall_at_3", "mrr"),
                                   ("Top-1 accuracy", "Recall@3", "MRR")):
        axis.bar(list(rankings), [result["all"][metric] for result in rankings.values()])
        axis.set(title=label, ylim=(0, 1))
    figure.savefig(directory / "ranking.png", dpi=150)
    plt.close(figure)
    if curves:
        figure, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 4),
                                    squeeze=False, layout="constrained")
        for axis, (method, curve) in zip(axes[0], curves.items()):
            x = [row["threshold"] for row in curve]
            axis.plot(x, [row["correct_coverage"] for row in curve], label="Correct coverage")
            axis.plot(x, [row["outside_false_acceptance"] for row in curve], label="OOD false accept")
            axis.set(title=method, xlabel="Threshold", ylim=(-0.02, 1.02))
            axis.legend()
        figure.savefig(directory / "thresholds.png", dpi=150)
        plt.close(figure)
    if training_path:
        rows = [json.loads(line) for line in Path(training_path).read_text(encoding="utf-8").splitlines()]
        epochs = [row["epoch"] for row in rows]
        figure, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
        axes[0].plot(epochs, [row["loss"] for row in rows], marker="o")
        axes[0].set(title="Training loss", xlabel="Epoch")
        for metric, label in (("top1", "Top-1"), ("mrr", "MRR")):
            axes[1].plot(epochs, [row["validation"][metric] for row in rows], marker="o", label=label)
        axes[1].set(title="Validation", xlabel="Epoch", ylim=(0, 1))
        axes[1].legend()
        figure.savefig(directory / "training.png", dpi=150)
        plt.close(figure)


def evaluate(args):
    import torch

    torch.set_num_threads(args.threads)
    faqs = load_faq(args.faq)
    queries = load_queries(args.queries, faqs)
    config = read_json(args.config)
    validation = [q for q in queries if q.split == "validation"]
    test = [q for q in queries if q.split == "test"]
    if not test or not validation:
        raise ValueError("评估需要验证集和测试集")
    seen_intents = {q.faq_id for q in queries if q.split == "train"}
    corpus_val = validation_faqs(faqs, queries)
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=False)
    models = {}
    if not args.lexical_only:
        models["BGE"] = args.base_model or config["model"]
        if args.fine_tuned:
            models["BGE-tuned"] = args.fine_tuned
    curves, results, predictions = {}, {}, {}

    for name in ["TF-IDF", "BM25", *models]:
        reject_at = None
        if name in models:
            encoder = Encoder(models[name], config["revision"], config["max_length"],
                              local_only=name == "BGE-tuned" or args.base_model is not None)
            val_retriever = DenseRetriever(corpus_val, encoder, "outputs/cache")
            retriever = DenseRetriever(faqs, encoder, "outputs/cache")
            val_rows = predict(val_retriever, validation)
            reject_at, curves[name] = calibrate(val_rows)
            write_json(directory / f"threshold-{name}.json",
                       {"retriever": retriever.identity, "threshold": reject_at})
        else:
            retriever = LexicalRetriever(faqs, name.lower().replace("-", ""))
        for query in test[:min(5, len(test))]:
            retriever.search(query.text, top_k=None)
        rows = predict(retriever, test)
        predictions[name] = rows
        for row in rows:
            row["accepted"] = None if reject_at is None else row["top_score"] >= reject_at
            row["slice"] = (row["domain"] if row["faq_id"] is None else
                            "seen" if row["faq_id"] in seen_intents else "unseen")
        latencies = [r["latency_ms"] for r in rows]
        measurement = {
            "all": ranking_metrics(rows),
            **{label: ranking_metrics([r for r in rows if r["slice"] == label])
               for label in ("seen", "unseen")},
            "mean_ms": float(np.mean(latencies)), "p95_ms": float(np.percentile(latencies, 95)),
        }
        if reject_at is not None:
            measurement["rejection"] = rejection_metrics(rows, reject_at)
        results[name] = measurement
        print(name, json.dumps(measurement, ensure_ascii=False), flush=True)

    meta = {"platform": platform.platform(), "cpu": platform.processor(), "torch_threads": args.threads,
            "python": platform.python_version(), "models": models, "encoding": config,
            "packages": {name: version(name) for name in ("torch", "numpy", "sentence-transformers",
                                                           "transformers", "scikit-learn", "rank-bm25")}}
    write_json(directory / "environment.json", meta)
    write_json(directory / "summary.json", results)
    write_json(directory / "predictions.json", predictions)
    if curves:
        write_json(directory / "validation_thresholds.json", curves)
    if "BGE" in predictions and "BGE-tuned" in predictions:
        examples = {}
        for original, tuned in zip(predictions["BGE"], predictions["BGE-tuned"]):
            if original["rank"] is None:
                issue = "out_of_scope" if original["accepted"] or tuned["accepted"] else None
            elif (original["rank"] == 1) != (tuned["rank"] == 1):
                issue = "improved" if tuned["rank"] == 1 else "regressed"
            else:
                issue = None
            if issue:
                examples.setdefault(issue, []).append({"base": original, "tuned": tuned})
        write_json(directory / "error_cases.json", examples)

    with (directory / "ranking.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "slice", "n", "top1", "recall_at_3", "mrr", "mean_ms", "p95_ms"])
        for method, result in results.items():
            for label in ("all", "seen", "unseen"):
                metrics = result[label]
                writer.writerow([method, label, metrics["n"], metrics["top1"], metrics["recall_at_3"],
                                 metrics["mrr"], result["mean_ms"] if label == "all" else "",
                                 result["p95_ms"] if label == "all" else ""])
    save_plots(directory, results, curves, args.training_log)


def main():
    parser = argparse.ArgumentParser(description="统一评估电商 FAQ 检索和知识库外拒答")
    parser.add_argument("--faq", default="data/faq.json")
    parser.add_argument("--queries", default="data/queries.jsonl")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--base-model", help="本地预训练模型目录")
    parser.add_argument("--fine-tuned", help="训练导出的最佳模型目录")
    parser.add_argument("--training-log", help="训练导出的 training.jsonl")
    parser.add_argument("--lexical-only", action="store_true", help="只运行两种词法基线")
    parser.add_argument("--output", required=True, help="新实验目录")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads 至少为 1")
    if args.lexical_only and (args.fine_tuned or args.base_model):
        parser.error("--lexical-only 不接受 BGE 模型参数")
    evaluate(args)


if __name__ == "__main__":
    main()
