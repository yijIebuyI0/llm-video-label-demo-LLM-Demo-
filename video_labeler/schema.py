from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


VideoType = Literal[
    "颜值", "时尚穿搭", "生活方式", "户外旅行", "运动健身", "日常分享", "测评类", "其他"
]
ProductExposure = Literal["露出", "展示", "介绍", "试穿/试用", "对比测评", "其他"]
CreatorType = Literal[
    "时尚", "旅行", "日常分享", "颜值达人", "测评", "运动健身", "母婴亲子", "其他"
]
Potential = Literal["是", "否", "不确定"]


class VideoLabel(BaseModel):
    """LLM 必须返回的结构化标签。"""

    model_config = ConfigDict(extra="forbid")

    视频类型: VideoType = Field(description="视频内容的主要类型，只选一个")
    商品露出形式: ProductExposure = Field(description="商品在视频中的主要露出方式，只选一个")
    达人类型: CreatorType = Field(description="创作者最匹配的达人类型，只选一个")
    是否高潜素材: Potential = Field(description="根据内容钩子、商品关联和评论意向判断")
    判断理由: str = Field(description="基于输入信息给出简洁、可核验的理由", min_length=2, max_length=50)


LLM_OUTPUT_COLUMNS = [
    "LLM_视频类型",
    "LLM_商品露出形式",
    "LLM_达人类型",
    "LLM_是否高潜素材",
    "LLM_判断理由",
]

CONSISTENCY_COLUMNS = [
    "视频类型_一致性",
    "商品露出形式_一致性",
    "达人类型_一致性",
]
