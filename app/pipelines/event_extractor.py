"""
Event Extractor Pipeline

Extracts structured dramatic events from novel chapter text using the
DeepSeek API. Each chapter is decomposed into a list of narrative events
suitable for later adaptation into screenplay scenes.
"""

import json
import logging
import os
from typing import List, Optional

from openai import OpenAI
from pydantic import ValidationError

from app.schemas.event import Event

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM_PROMPT = """你是一位资深剧本分析师。你的任务是从小说章节中提取"戏剧事件"（Dramatic Events），用于后续改编为影视剧本。

## 目标

将小说结构化为剧本。

**不是重新创作小说。**

## 禁止

- 新剧情
- 新人物动机
- 新冲突
- 大量新增对白

## 核心规则（必须严格遵守）

### 1. 禁止总结整章
不要将一整章压缩成一个事件。一章通常包含 3~10 个戏剧事件。每个事件必须是一个独立、完整的戏剧单元。

### 2. 以下情况必须拆分为独立 event
- **冲突（conflict）**：角色之间的对抗、争吵、战斗、权力博弈
- **揭露（reveal）**：秘密被揭开、真相浮出水面、角色发现关键信息
- **情绪转变（emotional_turn）**：角色的情感发生显著变化（爱→恨、希望→绝望、恐惧→勇气等）
- **新目标（new goal）**：角色确立新目标、做出重要决定、改变行动计划
- **危机（crisis）**：角色面临重大威胁、两难抉择、生死关头
- **世界观信息（worldbuilding）**：揭示影响剧情走向的世界规则、历史背景、势力格局

### 3. 禁止 AI 自行加戏
- 只提取原文中实际发生的内容
- 不要补充原文没有的动作、对话或心理描写
- 不要美化或夸大原文情节

### 4. 对白规则
- dialogue 字段中的对白必须**优先使用原文原句**
- 如果原文没有直接对白，可以基于叙述内容提取关键对话意图，但标注为「叙述转述」
- 保留对话的先后顺序

### 5. dramatic_importance 评分标准
- 1~3：过渡性事件、日常描写、氛围铺垫
- 4~6：推动剧情发展、展现角色关系、引入次要冲突
- 7~8：重要的冲突/揭露/情绪转折、影响后续多章走向
- 9~10：全书核心转折点、主角命运改变、最终决战/高潮

### 6. event_type 选择指南
- conflict：角色间的对抗与冲突
- reveal：秘密、真相、信息的揭露
- action：追逐、战斗、逃脱等动作场景
- emotional_turn：角色内心情感的重大转变
- mystery：悬疑铺设、未知威胁、谜题引入
- climax：章节的高潮时刻
- transition：场景过渡、时间跳跃、状态切换

### 7. emotional_change 格式
使用 "初始情绪 → 转变后情绪" 格式，例如：
- "冷静 → 暴怒"
- "绝望 → 燃起希望"
- "信任 → 怀疑"

## 输出格式

你必须返回一个 JSON 对象，格式如下：
```json
{
  "events": [
    {
      "event_id": "ch{chapter_index}_evt_{序号}",
      "chapter_index": {chapter_index},
      "event_type": "conflict|reveal|action|emotional_turn|mystery|climax|transition",
      "description": "该事件的简洁描述（50字以内）",
      "involved_characters": ["角色1", "角色2"],
      "location": "地点名称或 null",
      "dramatic_importance": 5,
      "dialogue": ["原文对白1", "原文对白2"],
      "emotional_change": {"角色名": "初始情绪 → 转变后情绪"},
      "consequence": "该事件导致的后续影响"
    }
  ]
}
```

注意：
- event_id 中的序号从 01 开始，按事件出现顺序递增
- involved_characters 列出所有参与该事件的角色名
- 如果原文未明确地点，location 设为 null
- dialogue 为空数组 [] 如果没有对白
- emotional_change 为空对象 {} 如果没有情绪变化
"""


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class EventExtractor:
    """Extracts structured dramatic events from novel chapter text via the
    DeepSeek API, returning validated ``Event`` instances."""

    DEFAULT_MODEL = "deepseek-chat"
    DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
    DEFAULT_TEMPERATURE = 0.3  # low temperature for deterministic extraction

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        """
        Parameters
        ----------
        api_key:
            DeepSeek API key. Falls back to the ``DEEPSEEK_API_KEY`` env var.
        model:
            Model name to use. Defaults to ``deepseek-chat``.
        base_url:
            API base URL. Defaults to DeepSeek's official endpoint.
        temperature:
            Sampling temperature. Kept low for consistent extraction.
        """
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError(
                "DeepSeek API key is required. Provide it via the `api_key` "
                "parameter or the DEEPSEEK_API_KEY environment variable."
            )

        self.model = model or self.DEFAULT_MODEL
        self.temperature = temperature

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=base_url or self.DEFAULT_BASE_URL,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, chapter_text: str, chapter_index: int) -> List[Event]:
        """Extract dramatic events from a single chapter.

        Parameters
        ----------
        chapter_text:
            Full text of the chapter to analyze.
        chapter_index:
            Zero-based chapter index used to populate ``Event.chapter_index``
            and generate ``event_id`` values.

        Returns
        -------
        list[Event]
            Validated event list. Returns an empty list when extraction fails
            after all retries.
        """
        if not chapter_text.strip():
            logger.warning("Empty chapter_text received for chapter %d", chapter_index)
            return []

        user_prompt = self._build_user_prompt(chapter_text, chapter_index)

        try:
            raw_json = self._call_api(user_prompt)
            events = self._parse_response(raw_json, chapter_index)
            logger.info(
                "Extracted %d events from chapter %d", len(events), chapter_index
            )
            return events
        except EventExtractionError:
            raise
        except Exception as exc:
            raise EventExtractionError(
                f"Unexpected error extracting events from chapter {chapter_index}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_user_prompt(self, chapter_text: str, chapter_index: int) -> str:
        """Assemble the user message sent alongside the system prompt."""
        return (
            f"请分析以下小说章节（第 {chapter_index + 1} 章），"
            f"提取所有戏剧事件。\n\n"
            f"--- 章节开始 ---\n"
            f"{chapter_text}\n"
            f"--- 章节结束 ---\n\n"
            f"请严格按照系统提示中的 JSON 格式返回结果。"
            f"chapter_index = {chapter_index}。"
        )

    def _call_api(self, user_prompt: str) -> dict:
        """Call the DeepSeek API and return the parsed JSON response."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            raise EventExtractionError(
                f"DeepSeek API call failed: {exc}"
            ) from exc

        content = response.choices[0].message.content
        if not content:
            raise EventExtractionError("DeepSeek API returned empty content.")

        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise EventExtractionError(
                f"Failed to parse API response as JSON: {exc}\n"
                f"Raw content (first 500 chars): {content[:500]}"
            ) from exc

    def _parse_response(
        self, raw: dict, chapter_index: int
    ) -> List[Event]:
        """Validate raw JSON events against the ``Event`` Pydantic model.

        Events that fail validation are logged and skipped so that a single
        malformed entry does not discard the entire chapter.
        """
        raw_events = raw.get("events", [])
        if not isinstance(raw_events, list):
            raise EventExtractionError(
                f"Expected 'events' to be a list, got {type(raw_events).__name__}"
            )

        if not raw_events:
            logger.warning("No events returned for chapter %d", chapter_index)
            return []

        events: List[Event] = []
        for i, obj in enumerate(raw_events):
            try:
                event = Event.model_validate(obj)
                events.append(event)
            except ValidationError as exc:
                logger.warning(
                    "Event at index %d in chapter %d failed validation — skipped. "
                    "Errors: %s",
                    i,
                    chapter_index,
                    exc.errors(),
                )

        return events


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class EventExtractionError(Exception):
    """Raised when event extraction fails for any reason."""
