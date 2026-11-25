import argparse
import json
import random
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import digest, load_faq, load_queries, read_json, validation_faqs, write_json
from .encoder import Encoder
from .metrics import predict, ranking_metrics
from .retrieval import DenseRetriever


def intent_batches(queries, batch_size, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for query in queries:
        groups[query.faq_id].append(query)
    if len(groups) < 2 or batch_size < 2:
        raise ValueError("对比学习至少需要两个训练意图，batch size 至少为 2")
    for rows in groups.values():
        rng.shuffle(rows)

    # Take at most one query from each intent in each round.
    # Hold singletons for the end so that a partial batch never loses a row.
    singletons = []
    batches = []
    while groups:
        ids = list(groups)
        rng.shuffle(ids)
        round_rows = [groups[key].pop() for key in ids]
        groups = {key: rows for key, rows in groups.items() if rows}
        for begin in range(0, len(round_rows), batch_size):
            batch = round_rows[begin:begin + batch_size]
            if len(batch) == 1:
                singletons.extend(batch)
            else:
                batches.append(batch)

    for query in singletons:
        target = next((batch for batch in batches if len(batch) < batch_size
                       and query.faq_id not in {row.faq_id for row in batch}), None)
        if target is not None:
            target.append(query)
            continue
        for batch in batches:
            if len(batch) >= 3:
                partner = next((row for row in batch if row.faq_id != query.faq_id), None)
                if partner is not None:
                    batch.remove(partner)
                    batches.append([query, partner])
                    break
        else:
            raise ValueError("训练意图分布无法形成满足约束的批次，请调整数据或批大小")
    return batches


def train(args):
    import torch
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    from sentence_transformers.util import batch_to_device
    from transformers import get_linear_schedule_with_warmup

    if not torch.cuda.is_available():
        raise RuntimeError("正式训练和训练冒烟均需在公共算力平台的 CUDA 计算节点执行")
    config = read_json(args.config)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    faqs = load_faq(args.faq)
    queries = load_queries(args.queries, faqs)
    training = [query for query in queries if query.split == "train"]
    validation = [q for q in queries if q.split == "validation" and q.faq_id]
    corpus = validation_faqs(faqs, queries)
    standards = {faq.faq_id: faq.question for faq in faqs}
    epochs = 1 if args.smoke_steps else config["epochs"]
    batch_size = args.batch_size or (4 if args.smoke_steps else config["batch_size"])
    schedule = [intent_batches(training, batch_size, seed + epoch) for epoch in range(epochs)]
    if args.smoke_steps:
        schedule = [schedule[0][:args.smoke_steps]]
    total_steps = sum(len(batches) for batches in schedule)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output.resolve()}，请使用新的 --output 目录")

    device = torch.device("cuda:0")
    encoder = Encoder(args.model or config["model"], config["revision"], config["max_length"],
                      device, local_only=args.model is not None)
    output.mkdir(parents=True, exist_ok=False)
    model = encoder.model
    loss_function = MultipleNegativesRankingLoss(model, scale=20)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    properties = torch.cuda.get_device_properties(device)
    write_json(output / "run.json", {
        **config, "batch_size": batch_size, "epochs": epochs, "total_steps": total_steps,
        "smoke_steps": args.smoke_steps, "python": sys.version.split()[0],
        "torch": torch.__version__, "cuda": torch.version.cuda, "device": properties.name,
        "device_memory_bytes": properties.total_memory, "initial_model": encoder.identity,
        "packages": {name: version(name) for name in ("sentence-transformers", "transformers", "numpy")},
        "faq_hash": digest(Path(args.faq).read_bytes().hex()),
        "query_hash": digest(Path(args.queries).read_bytes().hex()),
    })

    best = (-1, -1)
    stale = 0
    with (output / "training.jsonl").open("w", encoding="utf-8") as log:
        for epoch, batches in enumerate(schedule, 1):
            model.train()
            losses = []
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            for batch in batches:
                assert len({q.faq_id for q in batch}) == len(batch) >= 2
                features = [batch_to_device(model.tokenize(texts), device) for texts in
                            ([q.text for q in batch], [standards[q.faq_id] for q in batch])]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_function(features, labels=None)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("训练损失出现非有限值")
                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(loss.detach().item())

            step_ms = 1000 * (perf_counter() - started) / len(batches)
            peak = torch.cuda.max_memory_allocated()
            validation_metrics = ranking_metrics(predict(DenseRetriever(corpus, encoder), validation))
            selection = (validation_metrics["top1"], validation_metrics["mrr"])
            if selection > best:
                best = selection
                stale = 0
                model.save_pretrained(str(output / "best_model"), safe_serialization=True)
                write_json(output / "best_epoch.json", {"epoch": epoch, **validation_metrics})
            else:
                stale += 1
            report = {"epoch": epoch, "loss": float(np.mean(losses)), "steps": len(batches),
                      "step_ms": step_ms, "peak_memory_bytes": peak, "validation": validation_metrics}
            log.write(json.dumps(report, ensure_ascii=False) + "\n")
            log.flush()
            print(json.dumps(report, ensure_ascii=False), flush=True)
            if stale >= config["patience"]:
                break

    loaded = Encoder(str(output / "best_model"), None, config["max_length"], device="cpu")
    vectors = loaded.encode([validation[0].text])
    if vectors.shape != (1, 512) or not np.isfinite(vectors).all():
        raise RuntimeError("导出后的模型重载校验失败")


def main():
    parser = argparse.ArgumentParser(description="在远程 CUDA 节点全量微调 BGE")
    parser.add_argument("--faq", default="data/faq.json")
    parser.add_argument("--queries", default="data/queries.jsonl")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--model", help="本地预训练模型目录")
    parser.add_argument("--output", required=True, help="新运行目录")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--smoke-steps", type=int, default=0)
    args = parser.parse_args()
    if args.smoke_steps < 0 or (args.batch_size is not None and args.batch_size < 2):
        parser.error("冒烟步数需非负，batch size 至少为 2")
    train(args)


if __name__ == "__main__":
    main()
