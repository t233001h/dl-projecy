from math import nextafter, inf
from statistics import mean
from time import perf_counter


def predict(retriever, queries):
    results = []
    for query in queries:
        started = perf_counter()
        matches = retriever.search(query.text, top_k=None)
        latency = (perf_counter() - started) * 1000
        ids = [match.faq.faq_id for match in matches]
        results.append({
            "query_id": query.query_id, "text": query.text, "faq_id": query.faq_id,
            "domain": query.domain, "rank": ids.index(query.faq_id) + 1 if query.faq_id else None,
            "top_score": matches[0].score, "latency_ms": latency,
            "top_k": [{"faq_id": m.faq.faq_id, "score": m.score} for m in matches[:3]],
        })
    return results


def ranking_metrics(results):
    ranks = [r["rank"] for r in results if r["rank"] is not None]
    if not ranks:
        return {"n": 0, "top1": None, "recall_at_3": None, "mrr": None}
    return {"n": len(ranks), "top1": mean(r == 1 for r in ranks),
            "recall_at_3": mean(r <= 3 for r in ranks), "mrr": mean(1 / r for r in ranks)}


def fraction(values):
    return mean(values) if values else None


def rejection_metrics(results, threshold):
    known = [r for r in results if r["rank"] is not None]
    outside = [r for r in results if r["rank"] is None]
    accepted = lambda row: row["top_score"] >= threshold
    return {
        "known_n": len(known),
        "outside_n": len(outside),
        "correct_coverage": fraction([accepted(r) and r["rank"] == 1 for r in known]),
        "wrong_acceptance": fraction([accepted(r) and r["rank"] != 1 for r in known]),
        "outside_false_acceptance": fraction([accepted(r) for r in outside]),
        **{f"{domain}_false_acceptance": fraction(
            [accepted(r) for r in outside if r["domain"] == domain])
            for domain in ("near", "far")},
    }


def calibrate(results):
    scores = sorted({r["top_score"] for r in results})
    if not scores:
        raise ValueError("缺少验证预测")
    curve = []
    for threshold in [*scores, nextafter(scores[-1], inf)]:
        row = rejection_metrics(results, threshold)
        if row["correct_coverage"] is None or row["outside_false_acceptance"] is None:
            raise ValueError("定阈值需要同时具备有答案样本和知识库外样本")
        row["threshold"] = threshold
        row["objective"] = (row["correct_coverage"] + 1 - row["outside_false_acceptance"]) / 2
        curve.append(row)
    best = max(curve, key=lambda r: (round(r["objective"], 12), -r["outside_false_acceptance"], r["threshold"]))
    return best["threshold"], curve
