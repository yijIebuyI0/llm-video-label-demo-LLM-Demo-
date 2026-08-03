# 短视频智能打标台

一个适合实习简历展示的轻量项目：上传视频标题、内容概览和评论摘要，通过 **LangChain + LangGraph** 固定工作流生成结构化标签，并在 **Streamlit** 中预览、统计和下载结果。

## 项目亮点

- 三节点 workflow：清洗输入 → 结构化打标 → 校验输出
- 使用 Pydantic + DeepSeek JSON Output，避免手工截取 JSON
- 支持 `.json`、`.csv`、`.txt`、`.xlsx`
- 保留上传文件中的播放量、点赞量等公开字段
- 若存在人工标签，自动输出一致性对比
- 结果可下载为 Excel、CSV、JSON 或 TXT

## 输出格式

模型输出固定为以下 5 个字段：

| 字段 | 允许值/约束 |
| --- | --- |
| `LLM_视频类型` | 颜值、时尚穿搭、生活方式、户外旅行、运动健身、日常分享、测评类、其他 |
| `LLM_商品露出形式` | 露出、展示、介绍、试穿/试用、对比测评、其他 |
| `LLM_达人类型` | 时尚、旅行、日常分享、颜值达人、测评、运动健身、母婴亲子、其他 |
| `LLM_是否高潜素材` | 是、否、不确定 |
| `LLM_判断理由` | 不超过 50 个汉字 |

上传表若包含 `人工_视频类型`、`人工_商品露出形式`、`人工_达人类型`，结果中还会追加三个一致性字段。

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

编辑项目根目录的 `.env`：

```dotenv
DEEPSEEK_API_KEY=sk-your-deepseek-api-key
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

启动界面：

```powershell
streamlit run app.py
```

也可以继续使用原脚本名运行命令行版本：

```powershell
python llm_label_demo.py outputs/<任务目录>/video_samples_100.xlsx -o video_demo_labeled.xlsx
```

## 输入文件约定

推荐字段：`video_id`、`视频标题`、`视频链接`、`视频内容摘要`、`评论摘要`。至少需要“视频标题”或“视频内容摘要”之一。

英文字段 `title`、`content_summary`、`comment_summary`、`video_url` 会自动映射。TXT 可以使用制表符分隔，也可以每行只放一个标题。

100 条合成样例 Excel 位于 `outputs/` 下最新任务目录。数据仅用于功能演示，不代表真实账号或真实平台表现。

## 项目结构

```text
app.py                    # Streamlit 页面
llm_label_demo.py         # 命令行入口
video_labeler/
  io.py                   # 多格式读写与字段映射
  schema.py               # Pydantic 输出契约
  workflow.py             # LangGraph 工作流
  service.py              # 批处理与一致性比较
tests/                    # 不调用真实 API 的单元测试
```

## 工作流说明

1. 清洗输入：统一中英文字段名，只把标题、内容摘要和评论摘要送入模型。
2. 结构化打标：LangChain 调用模型，并按 Pydantic schema 返回结果。
3. 校验输出：校验枚举和理由长度，合并原字段，计算人工标签一致性。

模型配置完全由本地 `.env` 管理，Streamlit 页面不接收或展示 API Key。默认使用 `deepseek-v4-flash`，适合批量、结构化、成本敏感的标签任务；如需更高质量，可在 `.env` 中把 `DEEPSEEK_MODEL` 改为 `deepseek-v4-pro`。
