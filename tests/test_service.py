import pandas as pd

from video_labeler.service import label_dataframe


class FakeWorkflow:
    def invoke(self, state):
        assert "人工_视频类型" not in state["record"] or state["record"]["人工_视频类型"] == "户外旅行"
        return {
            "result": {
                "视频类型": "户外旅行",
                "商品露出形式": "试穿/试用",
                "达人类型": "旅行",
                "是否高潜素材": "是",
                "判断理由": "场景真实，评论有明确购买意向",
            }
        }


def test_label_dataframe_keeps_contract_and_compares_manual_labels():
    source = pd.DataFrame(
        [
            {
                "video_id": "VID001",
                "视频标题": "雨天徒步鞋实测",
                "视频内容摘要": "山路试穿并展示防滑效果",
                "评论摘要": "多人询问尺码",
                "人工_视频类型": "户外旅行",
                "人工_商品露出形式": "试穿/试用",
                "人工_达人类型": "旅行",
            }
        ]
    )
    result = label_dataframe(source, FakeWorkflow())
    assert result.loc[0, "LLM_视频类型"] == "户外旅行"
    assert result.loc[0, "视频类型_一致性"] == "一致"
    assert result.loc[0, "商品露出形式_一致性"] == "一致"
    assert result.loc[0, "达人类型_一致性"] == "一致"
