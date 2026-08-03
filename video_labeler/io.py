from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pandas as pd


FIELD_ALIASES = {
    "视频ID": "video_id",
    "videoId": "video_id",
    "title": "视频标题",
    "video_title": "视频标题",
    "标题": "视频标题",
    "content": "视频内容摘要",
    "content_summary": "视频内容摘要",
    "summary": "视频内容摘要",
    "内容摘要": "视频内容摘要",
    "comment": "评论摘要",
    "comments": "评论摘要",
    "comment_summary": "评论摘要",
    "video_url": "视频链接",
    "url": "视频链接",
}

CORE_INPUT_COLUMNS = ["视频标题", "视频内容摘要", "评论摘要"]


def _read_txt(raw: bytes) -> pd.DataFrame:
    text = raw.decode("utf-8-sig").strip()
    if not text:
        return pd.DataFrame(columns=CORE_INPUT_COLUMNS)

    # 兼容 JSON 数组、单个 JSON 对象和 JSON Lines。
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            payload = [payload]
        if isinstance(payload, list):
            return pd.DataFrame(payload)
    except json.JSONDecodeError:
        pass

    lines = [line for line in text.splitlines() if line.strip()]
    try:
        dialect = csv.Sniffer().sniff("\n".join(lines[:5]), delimiters=",\t|;")
        parsed = list(csv.reader(lines, dialect))
        header = [cell.strip() for cell in parsed[0]]
        known_header = any(cell in CORE_INPUT_COLUMNS or cell in FIELD_ALIASES for cell in header)
        if known_header:
            return pd.DataFrame(parsed[1:], columns=header)
        if len(parsed[0]) >= 2:
            columns = CORE_INPUT_COLUMNS[: len(parsed[0])]
            return pd.DataFrame([row[: len(columns)] for row in parsed], columns=columns)
    except csv.Error:
        pass

    # 最简单的 TXT：每行一个视频标题。
    return pd.DataFrame({"视频标题": lines, "视频内容摘要": "", "评论摘要": ""})


def read_uploaded_file(filename: str, raw: bytes) -> pd.DataFrame:
    """读取 JSON / CSV / TXT / XLSX，并规范核心字段名。"""

    suffix = Path(filename).suffix.lower()
    if suffix == ".json":
        try:
            payload = json.loads(raw.decode("utf-8-sig"))
            if isinstance(payload, dict):
                payload = payload.get("data", [payload])
            df = pd.DataFrame(payload)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError("JSON 应为对象数组，或包含 data 数组的对象。") from exc
    elif suffix == ".csv":
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(raw), encoding="gb18030")
    elif suffix == ".txt":
        df = _read_txt(raw)
    elif suffix == ".xlsx":
        df = pd.read_excel(io.BytesIO(raw), engine="openpyxl")
    else:
        raise ValueError("仅支持 .json、.csv、.txt、.xlsx 文件。")

    df = df.rename(columns={key: value for key, value in FIELD_ALIASES.items() if key in df.columns})
    for column in CORE_INPUT_COLUMNS:
        if column not in df.columns:
            df[column] = ""

    df = df.dropna(how="all").reset_index(drop=True)
    for column in CORE_INPUT_COLUMNS:
        df[column] = df[column].fillna("").astype(str).str.strip()

    usable = (df["视频标题"] != "") | (df["视频内容摘要"] != "")
    df = df.loc[usable].reset_index(drop=True)
    if df.empty:
        raise ValueError("没有找到可打标内容；至少填写“视频标题”或“视频内容摘要”。")
    return df


def dataframe_to_bytes(df: pd.DataFrame, file_type: str) -> bytes:
    """把结果表导出为界面可下载的字节流。"""

    normalized = file_type.lower()
    if normalized == "xlsx":
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="打标结果")
            sheet = writer.book["打标结果"]
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = cell.font.copy(bold=True, color="FFFFFF")
                cell.fill = cell.fill.copy(fill_type="solid", fgColor="315A6B")
            for column_cells in sheet.columns:
                max_length = max(len(str(cell.value or "")) for cell in column_cells)
                sheet.column_dimensions[column_cells[0].column_letter].width = min(max(max_length + 2, 12), 42)
        return buffer.getvalue()
    if normalized == "csv":
        return df.to_csv(index=False).encode("utf-8-sig")
    if normalized == "json":
        return df.to_json(orient="records", force_ascii=False, indent=2).encode("utf-8")
    if normalized == "txt":
        return df.to_csv(index=False, sep="\t").encode("utf-8-sig")
    raise ValueError(f"不支持的导出格式：{file_type}")
