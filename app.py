from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from video_labeler.io import dataframe_to_bytes, read_uploaded_file
from video_labeler.service import label_dataframe
from video_labeler.workflow import build_labeling_workflow


load_dotenv()
st.set_page_config(page_title="短视频智能打标台", page_icon="🏷️", layout="wide")

st.markdown(
    """
<style>
:root {
  --mist: #edf3f5;
  --paper: #f9fbfb;
  --ink: #18343f;
  --slate: #54717b;
  --signal: #f06b3c;
  --line: #c9dadd;
}
.stApp { background: var(--mist); color: var(--ink); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #e3edef; border-right: 1px solid var(--line); }
.block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem; }
.hero { padding: 1.4rem 0 1rem; border-bottom: 1px solid var(--line); }
.hero-kicker, .utility {
  font-family: Consolas, "IBM Plex Mono", monospace; letter-spacing: .12em;
  color: var(--signal); font-size: .76rem; font-weight: 700; text-transform: uppercase;
}
.hero h1 {
  margin: .35rem 0 .45rem; color: var(--ink); font-family: "STZhongsong", "Noto Serif SC", serif;
  font-size: clamp(2.2rem, 5vw, 4.2rem); font-weight: 700; letter-spacing: -.055em;
}
.hero p { color: var(--slate); max-width: 720px; font-size: 1.02rem; line-height: 1.75; }
.workflow-ribbon {
  display: grid; grid-template-columns: repeat(4, 1fr); margin: 1.3rem 0 1.8rem;
  background: var(--paper); border: 1px solid var(--line); border-radius: 12px; overflow: hidden;
  box-shadow: 0 8px 28px rgba(24, 52, 63, .06);
}
.flow-step { position: relative; padding: 1rem 1.2rem 1.05rem; min-height: 76px; border-right: 1px solid var(--line); }
.flow-step:last-child { border-right: 0; }
.flow-step::after { content: ""; position: absolute; bottom: 0; left: 0; right: 0; height: 4px; background: var(--line); }
.flow-step.ready::after { background: var(--signal); }
.flow-step b { display: block; margin-top: .2rem; color: var(--ink); font-size: .95rem; }
.flow-step span { font: .7rem Consolas, monospace; color: var(--slate); }
.panel-title { font-family: "STZhongsong", "Noto Serif SC", serif; color: var(--ink); font-size: 1.45rem; margin: .25rem 0 .1rem; }
.hint { color: var(--slate); font-size: .88rem; margin-bottom: .8rem; }
.model-chip {
  background: var(--paper); border: 1px solid var(--line); border-left: 4px solid var(--signal);
  border-radius: 8px; padding: .75rem .85rem; margin: .5rem 0 1.1rem;
}
.model-chip b { color: var(--ink); display: block; font-size: .92rem; }
.model-chip span { color: var(--slate); font: .72rem Consolas, monospace; }
[data-testid="stFileUploader"] { background: var(--paper); border: 1px dashed #9ab3ba; border-radius: 12px; padding: .35rem; }
.stButton > button, .stDownloadButton > button { border-radius: 8px; font-weight: 650; }
.stButton > button[kind="primary"] { background: var(--signal); border-color: var(--signal); color: white; }
.stButton > button[kind="primary"]:hover { background: #d9562b; border-color: #d9562b; }
div[data-testid="stMetric"] { background: var(--paper); border: 1px solid var(--line); border-radius: 10px; padding: .75rem 1rem; }
:focus-visible { outline: 3px solid rgba(240, 107, 60, .4) !important; outline-offset: 2px; }
@media (max-width: 700px) {
  .workflow-ribbon { grid-template-columns: 1fr 1fr; }
  .flow-step:nth-child(2) { border-right: 0; }
  .hero h1 { letter-spacing: -.035em; }
}
@media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto !important; transition: none !important; } }
</style>
""",
    unsafe_allow_html=True,
)


def render_workflow(active: bool) -> None:
    ready = "ready" if active else ""
    st.markdown(
        f"""
<div class="workflow-ribbon" aria-label="打标工作流">
  <div class="flow-step {ready}"><span>INPUT</span><b>读取文件</b></div>
  <div class="flow-step {ready}"><span>NODE 01</span><b>清洗输入</b></div>
  <div class="flow-step {ready}"><span>NODE 02</span><b>结构化打标</b></div>
  <div class="flow-step {ready}"><span>NODE 03</span><b>校验输出</b></div>
</div>
""",
        unsafe_allow_html=True,
    )


def sample_workbook_path() -> Path | None:
    candidates = sorted(Path("outputs").glob("*/video_samples_100.xlsx"))
    return candidates[-1] if candidates else None


with st.sidebar:
    st.markdown("### 运行设置")
    deepseek_model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
    key_configured = bool(os.getenv("DEEPSEEK_API_KEY", "").strip())
    status_text = "环境已就绪" if key_configured else "等待配置 .env"
    st.markdown(
        f'<div class="model-chip"><b>DeepSeek API</b><span>{deepseek_model} · {status_text}</span></div>',
        unsafe_allow_html=True,
    )
    batch_limit = st.slider("本次最多处理", min_value=1, max_value=100, value=20)
    st.caption("建议先用 5–20 条验证标签效果，再批量运行。")

    sample_path = sample_workbook_path()
    if sample_path:
        st.download_button(
            "下载 100 条样例数据",
            data=sample_path.read_bytes(),
            file_name="video_samples_100.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )


st.markdown(
    """
<section class="hero">
  <div class="hero-kicker">LangChain workflow · Streamlit</div>
  <h1>短视频智能打标台</h1>
  <p>上传标题、内容概览与评论摘要，工作流会输出统一标签，并在存在人工标签时自动计算一致性。</p>
</section>
""",
    unsafe_allow_html=True,
)
render_workflow("result_df" in st.session_state)

left, right = st.columns([1.45, 1], gap="large")
with left:
    st.markdown('<div class="panel-title">上传待打标数据</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hint">支持 JSON、CSV、TXT、XLSX；至少包含“视频标题”或“视频内容摘要”。</div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "选择文件",
        type=["json", "csv", "txt", "xlsx"],
        label_visibility="collapsed",
    )

with right:
    st.markdown('<div class="panel-title">输入约定</div>', unsafe_allow_html=True)
    st.markdown(
        """
- 核心字段：`视频标题`、`视频内容摘要`、`评论摘要`
- 英文字段 `title`、`content_summary`、`comment_summary` 会自动映射
- TXT 可用制表符分隔，也可以每行仅放一个标题
- 其他公开字段会原样保留到输出
"""
    )

input_df: pd.DataFrame | None = None
if uploaded_file is not None:
    try:
        input_df = read_uploaded_file(uploaded_file.name, uploaded_file.getvalue())
        shown_df = input_df.head(batch_limit)
        st.markdown(f"#### 数据预览 · {len(input_df)} 条")
        st.dataframe(shown_df, use_container_width=True, hide_index=True, height=300)
        if len(input_df) > batch_limit:
            st.info(f"本次将处理前 {batch_limit} 条；可在左侧调整上限。")
    except ValueError as exc:
        st.error(str(exc))

if input_df is not None:
    if st.button("开始智能打标", type="primary", use_container_width=True):
        target_df = input_df.head(batch_limit).copy()
        progress = st.progress(0, text="正在准备工作流…")

        def update_progress(current: int, total: int, title: str) -> None:
            short_title = title[:28] + ("…" if len(title) > 28 else "")
            progress.progress(current / total, text=f"{current}/{total} · {short_title}")

        try:
            workflow = build_labeling_workflow()
            result_df = label_dataframe(target_df, workflow, update_progress)
            st.session_state["result_df"] = result_df
            progress.progress(1.0, text="打标完成")
            st.success(f"已完成 {len(result_df)} 条视频打标。")
        except Exception as exc:
            st.error(f"工作流初始化失败：{exc}")

if "result_df" in st.session_state:
    result_df = st.session_state["result_df"]
    st.divider()
    st.markdown('<div class="panel-title">打标结果</div>', unsafe_allow_html=True)
    metrics = st.columns(3)
    metrics[0].metric("已处理", f"{len(result_df)} 条")
    high_potential = int((result_df["LLM_是否高潜素材"] == "是").sum())
    metrics[1].metric("高潜素材", f"{high_potential} 条")
    failed = int(result_df["LLM_判断理由"].str.startswith("调用失败：").sum())
    metrics[2].metric("成功率", f"{(len(result_df) - failed) / len(result_df):.0%}")

    st.dataframe(result_df, use_container_width=True, hide_index=True, height=420)
    downloads = st.columns(4)
    for column, file_type, mime in zip(
        downloads,
        ["xlsx", "csv", "json", "txt"],
        [
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "text/csv",
            "application/json",
            "text/plain",
        ],
        strict=True,
    ):
        with column:
            st.download_button(
                f"下载 {file_type.upper()}",
                data=dataframe_to_bytes(result_df, file_type),
                file_name=f"video_labels.{file_type}",
                mime=mime,
                use_container_width=True,
            )
