import io
import json

import pandas as pd

from video_labeler.io import dataframe_to_bytes, read_uploaded_file


def test_read_json_and_map_aliases():
    payload = [{"title": "通勤穿搭", "content_summary": "展示三套外套", "comment_summary": "求链接"}]
    df = read_uploaded_file("sample.json", json.dumps(payload, ensure_ascii=False).encode())
    assert df.loc[0, "视频标题"] == "通勤穿搭"
    assert df.loc[0, "视频内容摘要"] == "展示三套外套"


def test_read_plain_txt_as_titles():
    df = read_uploaded_file("sample.txt", "第一条标题\n第二条标题".encode("utf-8"))
    assert df["视频标题"].tolist() == ["第一条标题", "第二条标题"]


def test_xlsx_export_can_be_read_back():
    source = pd.DataFrame([{"视频标题": "露营测试", "LLM_视频类型": "户外旅行"}])
    raw = dataframe_to_bytes(source, "xlsx")
    restored = pd.read_excel(io.BytesIO(raw))
    assert restored.to_dict("records") == source.to_dict("records")
