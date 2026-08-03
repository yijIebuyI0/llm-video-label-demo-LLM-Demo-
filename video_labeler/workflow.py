from __future__ import annotations

import os
from typing import Any, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import END, START, StateGraph
from dotenv import load_dotenv
from pydantic import SecretStr

from .schema import VideoLabel


SYSTEM_PROMPT = """你是一名严谨的短视频种草内容分析师。
只依据视频标题、视频内容摘要和评论摘要判断，不使用人工标签，不编造信息。

只输出一个 JSON 对象，必须完整包含以下 5 个字段，字段名不得缩写、替换或遗漏：
{{
  "视频类型": "时尚穿搭",
  "商品露出形式": "试穿/试用",
  "达人类型": "时尚",
  "是否高潜素材": "是",
  "判断理由": "试穿对比清晰，评论有明确购买意向"
}}

字段取值范围：
- 视频类型：颜值、时尚穿搭、生活方式、户外旅行、运动健身、日常分享、测评类、其他
- 商品露出形式：露出、展示、介绍、试穿/试用、对比测评、其他
- 达人类型：时尚、旅行、日常分享、颜值达人、测评、运动健身、母婴亲子、其他
- 是否高潜素材：是、否、不确定。必须输出字符串，不得输出 true 或 false
- 判断理由：不超过 50 个汉字

选择最主要的一项标签。判断高潜素材时重点考虑内容钩子、商品关联、评论购买意向和可传播性。
不要增加“标签”“是否高潜”等其他字段，不要输出 Markdown 代码块或解释文字。"""

USER_TEMPLATE = """请为下面的视频生成结构化标签。

【视频标题】{title}
【视频内容摘要】{content_summary}
【评论摘要】{comment_summary}"""


class LabelState(TypedDict, total=False):
    record: dict[str, Any]
    prepared: dict[str, str]
    label: VideoLabel
    result: dict[str, str]


def _prepare_input(state: LabelState) -> LabelState:
    record = state["record"]
    prepared = {
        "title": str(record.get("视频标题", "")).strip(),
        "content_summary": str(record.get("视频内容摘要", "")).strip(),
        "comment_summary": str(record.get("评论摘要", "")).strip(),
    }
    return {"prepared": prepared}


def get_deepseek_settings() -> tuple[str, str, str]:
    """只从本地 .env / 环境变量读取 DeepSeek 配置。"""

    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash").strip()
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
    if not api_key or api_key == "sk-your-deepseek-api-key":
        raise ValueError("请先在项目根目录 .env 中填写 DEEPSEEK_API_KEY。")
    return api_key, model, base_url


def build_labeling_workflow():
    """使用本地 .env 配置创建固定三节点 LangGraph 工作流。"""

    api_key, model, base_url = get_deepseek_settings()
    llm = ChatDeepSeek(
        model=model,
        api_key=SecretStr(api_key),
        base_url=base_url,
        temperature=0,
        max_retries=2,
    )
    structured_llm = llm.with_structured_output(VideoLabel, method="json_mode").with_retry(
        stop_after_attempt=2
    )
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", USER_TEMPLATE)]
    )
    chain = prompt | structured_llm

    def classify(state: LabelState) -> LabelState:
        label = chain.invoke(state["prepared"])
        return {"label": label}

    def finalize(state: LabelState) -> LabelState:
        return {"result": state["label"].model_dump()}

    graph = StateGraph(LabelState)
    graph.add_node("清洗输入", _prepare_input)
    graph.add_node("结构化打标", classify)
    graph.add_node("校验输出", finalize)
    graph.add_edge(START, "清洗输入")
    graph.add_edge("清洗输入", "结构化打标")
    graph.add_edge("结构化打标", "校验输出")
    graph.add_edge("校验输出", END)
    return graph.compile()
