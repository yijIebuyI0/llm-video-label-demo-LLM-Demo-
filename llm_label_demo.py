"""命令行入口：保留原脚本名称，内部改用 LangChain workflow。"""

from __future__ import annotations

import argparse
from pathlib import Path

from video_labeler.io import dataframe_to_bytes, read_uploaded_file
from video_labeler.service import label_dataframe
from video_labeler.workflow import build_labeling_workflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="短视频智能打标")
    parser.add_argument("input", help="JSON / CSV / TXT / XLSX 输入文件")
    parser.add_argument("-o", "--output", default="video_demo_labeled.xlsx", help="输出路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    df = read_uploaded_file(input_path.name, input_path.read_bytes())
    workflow = build_labeling_workflow()
    result = label_dataframe(
        df,
        workflow,
        lambda current, total, title: print(f"[{current}/{total}] {title}"),
    )
    output_path = Path(args.output)
    output_path.write_bytes(dataframe_to_bytes(result, output_path.suffix.lstrip(".")))
    print(f"处理完成：{output_path.resolve()}")


if __name__ == "__main__":
    main()
