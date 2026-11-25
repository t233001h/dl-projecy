import argparse
import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FAQ:
    faq_id: str
    category: str
    question: str
    answer: str


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    faq_id: str | None
    split: str
    source: str
    group_id: str
    domain: str | None = None


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold()
                   if ch.isalnum())


def load_faq(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as file:
            records = list(csv.DictReader(file))
    else:
        records = read_json(path)
    if not isinstance(records, list) or not records:
        raise ValueError("FAQ 主库必须是非空记录列表")
    entries = []
    ids, questions = set(), set()
    for row in records:
        fields = {key: row.get(key) for key in FAQ.__dataclass_fields__}
        if any(not isinstance(value, str) or not value.strip() for value in fields.values()):
            raise ValueError(f"FAQ 缺少有效字段：{fields!r}")
        faq = FAQ(**{key: value.strip() for key, value in fields.items()})
        question = normalize(faq.question)
        if faq.faq_id in ids or question in questions or not question:
            raise ValueError(f"FAQ ID 或标准问重复或无效：{faq.faq_id}")
        ids.add(faq.faq_id)
        questions.add(question)
        entries.append(faq)
    return sorted(entries, key=lambda faq: faq.faq_id)


def load_queries(path, faqs):
    faq_ids = {faq.faq_id for faq in faqs}
    texts = {normalize(faq.question) for faq in faqs}
    query_ids, groups = set(), {}
    queries = []
    with Path(path).open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            query = Query(**json.loads(line))
            normalized = normalize(query.text)
            if not normalized or normalized in texts or query.query_id in query_ids:
                raise ValueError(f"问法重复或无效：第 {line_number} 行 {query.query_id}")
            if query.split not in {"train", "validation", "test"}:
                raise ValueError(f"不支持的切分：{query.query_id}")
            if not query.source.strip() or not query.group_id.strip():
                raise ValueError(f"问法缺少来源或分组：{query.query_id}")
            if groups.setdefault(query.group_id, query.split) != query.split:
                raise ValueError(f"改写组跨越切分：{query.group_id}")
            if query.faq_id is None:
                if query.split == "train" or query.domain not in {"near", "far"}:
                    raise ValueError(f"库外问法的切分或领域标签无效：{query.query_id}")
            elif query.faq_id not in faq_ids or query.domain is not None:
                raise ValueError(f"FAQ 引用或领域标签无效：{query.query_id}")
            texts.add(normalized)
            query_ids.add(query.query_id)
            queries.append(query)
    intent_splits = defaultdict(set)
    for query in queries:
        if query.faq_id:
            intent_splits[query.faq_id].add(query.split)
    for faq_id in faq_ids:
        if intent_splits[faq_id] not in ({"train", "validation", "test"}, {"validation"}, {"test"}):
            raise ValueError(f"意图切分不完整或跨越留出组：{faq_id}")
    return queries


def validation_faqs(faqs, queries):
    available = {q.faq_id for q in queries if q.split in {"train", "validation"}}
    return [faq for faq in faqs if faq.faq_id in available]


def main():
    parser = argparse.ArgumentParser(description="校验 FAQ 主库与独立问法切分")
    parser.add_argument("--faq", default="data/faq.json")
    parser.add_argument("--queries", default="data/queries.jsonl")
    args = parser.parse_args()
    faqs = load_faq(args.faq)
    queries = load_queries(args.queries, faqs)
    print(f"FAQ {len(faqs)} 条，验证候选 {len(validation_faqs(faqs, queries))} 条")
    for key, count in sorted(Counter((q.split, q.domain or "in") for q in queries).items()):
        print(*key, count)


if __name__ == "__main__":
    main()
