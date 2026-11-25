import argparse

import streamlit as st

from faq_system.cli import load_retriever, load_threshold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--faq", default="data/sample_faq.json")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--model", help="本地模型目录")
    parser.add_argument("--threshold", help="评估输出的拒答阈值文件")
    args = parser.parse_args()

    st.set_page_config(page_title="电商 FAQ", page_icon="🛍️")
    st.title("电商 FAQ")
    st.caption("模拟商城 · 订单、物流、退款、支付、商品与售后")
    if not args.threshold:
        st.info("当前为检索演示，正式拒答需要加载评估生成的阈值。")

    @st.cache_resource
    def resources(faq, config, model, threshold_file):
        retriever = load_retriever(faq, config, model)
        return retriever, load_threshold(threshold_file, retriever)

    with st.form("faq"):
        query = st.text_input("你的购物问题", placeholder="退款审核通过了，钱什么时候到？")
        asked = st.form_submit_button("查询", type="primary")
    if not asked:
        return
    if not query.strip():
        st.warning("请输入问题。")
        return

    try:
        with st.spinner("正在查找 FAQ…"):
            retriever, threshold = resources(args.faq, args.config, args.model, args.threshold)
            answer, matches, accepted = retriever.answer(query, threshold)
    except (OSError, ValueError) as error:
        st.error(f"无法加载检索配置或模型：{error}")
        return

    if accepted:
        st.subheader("客服回答")
        st.write(answer)
        best = matches[0]
        st.caption(f"标准问题　{best.faq.question}　｜　相似度 {best.score:.4f}")
    else:
        st.warning(answer)

    with st.expander("查看前三个候选"):
        for match in matches:
            st.write(f"{match.faq.question}　｜　{match.faq.category}　｜　{match.score:.4f}")


if __name__ == "__main__":
    main()
