from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from .schema import CONSISTENCY_COLUMNS, LLM_OUTPUT_COLUMNS


def compare_label(manual_value: Any, llm_value: Any) -> str:
    manual = str(manual_value).strip()
    llm = str(llm_value).strip()
    if not manual or manual.lower() == "nan":
        return "无人工标签"
    if manual == llm:
        return "一致"
    if manual in llm or llm in manual:
        return "部分一致"
    return "不一致"


def _failure_label(error: Exception) -> dict[str, str]:
    return {
        "视频类型": "其他",
        "商品露出形式": "其他",
        "达人类型": "其他",
        "是否高潜素材": "不确定",
        "判断理由": f"调用失败：{str(error)[:35]}",
    }


def label_dataframe(
    df: pd.DataFrame,
    workflow: Any,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> pd.DataFrame:
    """逐行运行工作流，保留原字段并追加固定输出字段。"""

    results: list[dict[str, str]] = []
    total = len(df)
    for position, (_, row) in enumerate(df.iterrows(), start=1):
        title = str(row.get("视频标题", "")).strip()
        try:
            state = workflow.invoke({"record": row.to_dict()})
            label = state["result"]
        except Exception as exc:  # 单条失败不影响整个批次
            label = _failure_label(exc)
        results.append(label)
        if progress_callback:
            progress_callback(position, total, title)

    label_df = pd.DataFrame(results).add_prefix("LLM_")
    label_df = label_df.reindex(columns=LLM_OUTPUT_COLUMNS)
    output = pd.concat([df.reset_index(drop=True), label_df], axis=1)

    mappings = [
        ("人工_视频类型", "LLM_视频类型", CONSISTENCY_COLUMNS[0]),
        ("人工_商品露出形式", "LLM_商品露出形式", CONSISTENCY_COLUMNS[1]),
        ("人工_达人类型", "LLM_达人类型", CONSISTENCY_COLUMNS[2]),
    ]
    for manual_column, llm_column, result_column in mappings:
        if manual_column in output.columns:
            output[result_column] = [
                compare_label(manual, llm)
                for manual, llm in zip(output[manual_column], output[llm_column], strict=True)
            ]
    return output
