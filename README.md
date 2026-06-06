<!-- dx-start: novel-to-screenplay-readme -->
# 🎬 Novel-to-Screenplay

将中文网络小说自动转换为影视剧本场景的 AI 工具链。

> **核心理念：结构化，而非重新创作。**
>
> 本工具忠于原文 — 不添加新剧情、新人物动机、新冲突或非原文对白。
> 它所做的，是将叙事文本拆解为可被剧本格式承载的**戏剧事件（Events）**与**场景节奏（Beats）**。

---

## 🧠 流水线概览

```
TXT 小说
  │
  ▼
① 章节拆分          ← 正则匹配 "第X章"
  │
  ▼
② 事件提取          ← DeepSeek LLM  →  List[Event]
  │  (event_extractor)
  ▼
③ 场景生成          ← DeepSeek LLM  →  List[Scene]
  │  (scene_generator)
  ▼
④ YAML 导出         →  screenplay.yaml
```

每个 **Event** 是原文中的一个戏剧单元（冲突、揭露、情绪转折等）。  
每个 **Scene** 是一个 Event 的剧本化展开，由 **Beats**（节奏单元）构成。

---

## 📁 项目结构

```
new-novel/
├── app/
│   ├── schemas/                  # Pydantic 数据模型
│   │   ├── event.py              #   Event, EventType (7种)
│   │   └── scene.py              #   Scene, Beat (4种)
│   ├── pipelines/                # LLM 管道
│   │   ├── event_extractor.py    #   章节 → 事件提取
│   │   └── scene_generator.py   #   事件 → 场景生成
│   ├── services/                 # 编排服务
│   │   └── novel_to_yaml_service.py  # 完整流水线
│   └── web/                      # Web UI
│       └── streamlit_app.py      #   Streamlit 前端
├── .streamlit/
│   └── config.toml               # Streamlit 配置
├── .env.example                  # 环境变量模板
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆仓库
git clone <your-repo-url>
cd new-novel

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env，填入你的 DeepSeek API Key
# DEEPSEEK_API_KEY=sk-your-api-key-here
```

获取 API Key：[platform.deepseek.com/api_keys](https://platform.deepseek.com/api_keys)

加载环境变量：

```bash
# Linux / macOS
export DEEPSEEK_API_KEY="sk-your-key"

# Windows (PowerShell)
$env:DEEPSEEK_API_KEY="sk-your-key"

# Windows (CMD)
set DEEPSEEK_API_KEY=sk-your-key
```

### 3. 启动 Web UI

```bash
streamlit run app/web/streamlit_app.py
```

浏览器自动打开 → 上传 `.txt` 小说 → 点击"生成剧本" → 预览 + 下载 YAML。

> **注意：** 页面右上角的 `⋮` 调试工具栏已通过 `.streamlit/config.toml` 设为最小模式，避免误触 `C`（清除缓存）、`R`（重跑）等快捷键。

---

## 🔧 Python API 使用

```python
import asyncio
from app.services import NovelToYAMLService

async def main():
    service = NovelToYAMLService(
        api_key="sk-...",          # 或省略，走 DEEPSEEK_API_KEY 环境变量
        max_concurrent_chapters=3, # 并发章节数
    )

    with open("my_novel.txt", "r", encoding="utf-8") as f:
        novel_text = f.read()

    yaml_output = await service.convert(novel_text)

    with open("screenplay.yaml", "w", encoding="utf-8") as f:
        f.write(yaml_output)

asyncio.run(main())
```

---

## 📊 数据模型

### Event（戏剧事件）

| 字段 | 类型 | 说明 |
|---|---|---|
| `event_id` | `str` | 唯一标识，如 `ch0_evt_01` |
| `chapter_index` | `int` | 来源章节（0-based） |
| `event_type` | `EventType` | `conflict` \| `reveal` \| `action` \| `emotional_turn` \| `mystery` \| `climax` \| `transition` |
| `description` | `str` | 事件摘要 |
| `involved_characters` | `List[str]` | 参与角色 |
| `location` | `Optional[str]` | 发生地点 |
| `dramatic_importance` | `int` | 1–10 戏剧重要性 |
| `dialogue` | `List[str]` | 原文对白（原句） |
| `emotional_change` | `Dict[str, str]` | 角色情绪变化 |
| `consequence` | `str` | 事件后续影响 |

### Scene（剧本场景）

| 字段 | 类型 | 说明 |
|---|---|---|
| `scene_id` | `str` | 唯一标识，如 `sc_ch0_01` |
| `chapter_index` | `int` | 来源章节 |
| `title` | `str` | 场景标题 |
| `summary` | `str` | 场景摘要 |
| `location` | `str` | INT./EXT. 地点 |
| `time` | `str` | 时间设定 |
| `characters` | `List[str]` | 出场角色 |
| `source_event_id` | `str` | 回溯源 Event |
| `beats` | `List[Beat]` | 节奏单元列表 |

### Beat（节奏单元）

| 字段 | 类型 | 说明 |
|---|---|---|
| `type` | `str` | `description` \| `action` \| `dialogue` \| `transition` |
| `character` | `str` | 执行角色 |
| `content` | `str` | 内容（对白须用原文） |

---

## ⚙️ 配置

| 环境变量 | 说明 | 必需 |
|---|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek API 密钥 | ✅ |

Streamlit 配置文件：`.streamlit/config.toml`

---

## 📝 输出示例

```yaml
# Novel-to-Screenplay Conversion
# Title: 斗破苍穹
# Source: doupo.txt
# Generated: 2026-06-06T11:33:00+00:00
# Total chapters: 5
# Total scenes: 18

metadata:
  title: 斗破苍穹
  source: doupo.txt
  generated_at: '2026-06-06T11:33:00+00:00'
  total_chapters: 5

total_scenes: 18

characters:
  - name: 纳兰嫣然
    description: 纳兰家大小姐，冷傲高贵，与萧炎有三年之约。
  - name: 萧炎
    description: 主角，曾经的修炼天才，陨落后隐忍反击。

scenes:
  - scene_id: sc_ch0_01
    chapter_index: 0
    title: 殿中对峙
    summary: 主角在宫殿中与反派正面交锋，双方言语激烈。
    location: 皇宫大殿
    time: 午后
    characters:
      - 萧炎
      - 纳兰嫣然
    source_event_id: ch0_evt_01
    beats:
      - type: description
        character: ""
        content: 大殿空旷，阳光透过雕花窗棂洒在青石地板上。
      - type: action
        character: 萧炎
        content: 萧炎缓步走入大殿，目光冷峻。
      - type: dialogue
        character: 纳兰嫣然
        content: "你终于来了。"
      - type: dialogue
        character: 萧炎
        content: "三年之约，今日该做个了断。"
```

---

## 🛡️ 安全

- **API Key 绝不硬编码** — 所有组件统一从 `DEEPSEEK_API_KEY` 环境变量读取
- `.env` 已加入 `.gitignore`，不会意外提交
- `.env.example` 作为模板提供，不含真实密钥
- 定期轮换 API Key

---

## 📄 许可

MIT License

---

## 🙋 FAQ

**Q: 支持哪些小说格式？**  
A: 目前仅支持 UTF-8 编码的 `.txt` 文件。章节标记需匹配 `第X章` 或 `Chapter X`。

**Q: 为什么生成结果不允许 AI 自行加戏？**  
A: 这是项目核心理念。目标是**结构化**而非重新创作。剧本改编者需要的是忠实于原文的结构化素材，而非 AI 发挥的二次创作。

**Q: 处理速度？**  
A: 取决于章节数量和长度。默认并发 3 章，可在 Web UI 侧边栏调整（1–5）。

**Q: API 费用？**  
A: 使用 DeepSeek API（`deepseek-chat` 模型），按 token 计费，成本极低。
<!-- dx-end: novel-to-screenplay-readme -->