import argparse

from .data import load_faq, read_json
from .encoder import Encoder
from .retrieval import DenseRetriever


def load_retriever(faq_path, config_path, model=None):
    config = read_json(config_path)
    encoder = Encoder(model or config["model"], config["revision"], config["max_length"],
                      local_only=model is not None)
    return DenseRetriever(load_faq(faq_path), encoder, "outputs/cache")


def load_threshold(path, retriever):
    if path is None:
        return None
    record = read_json(path)
    if record["retriever"] != retriever.identity:
        raise ValueError("拒答阈值与当前模型或 FAQ 库不匹配，请重新运行评估。")
    return float(record["threshold"])


def main():
    parser = argparse.ArgumentParser(description="在本机用 BGE 检索电商 FAQ")
    parser.add_argument("--faq", default="data/sample_faq.json")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--model", help="本地预训练或微调模型目录")
    parser.add_argument("--threshold", help="evaluate 生成的阈值 JSON")
    parser.add_argument("--query", help="省略后进入交互模式")
    args = parser.parse_args()
    if args.query is not None and not args.query.strip():
        print("请输入问题。")
        return
    retriever = load_retriever(args.faq, args.config, args.model)
    threshold = load_threshold(args.threshold, retriever)

    def show(query):
        answer, matches, accepted = retriever.answer(query, threshold)
        if accepted:
            print(f"标准问题：{matches[0].faq.question}")
        print(f"回答：{answer}")
        for index, match in enumerate(matches, 1):
            print(f"{index}. {match.faq.question} [{match.faq.faq_id}] 相似度 {match.score:.4f}")

    if args.query is not None:
        show(args.query)
        return
    print("请输入电商问题，输入 /quit 退出。")
    while True:
        try:
            query = input("> ")
        except (EOFError, KeyboardInterrupt):
            return
        if query.strip() == "/quit":
            return
        show(query)


if __name__ == "__main__":
    main()
