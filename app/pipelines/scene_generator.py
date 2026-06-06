"""
Scene Generator Pipeline

Converts extracted narrative Events into screenplay Scene objects with
rhythmic Beats. Each Event maps 1:1 to a Scene — no merging, no splitting.
Beats are generated via LLM but strictly constrained to the source material.
"""

import json
import logging
import os
from typing import List, Optional

from openai import OpenAI
from pydantic import ValidationError

from app.schemas.event import Event
from app.schemas.scene import Beat, Scene

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

SCENE_GENERATION_SYSTEM_PROMPT = """你是一位专业的影视编剧，擅长将小说中的戏剧事件改编为剧本场景。你的工作是**将每一个 Event 转化为一个 Scene**，写出场景中的节奏单元（Beats）。

## 目标

将小说结构化为剧本。

**不是重新创作小说。**

## 禁止

- 新剧情
- 新人物动机
- 新冲突
- 大量新增对白

## 核心规则（必须严格遵守）

### 1. 严格 1:1 映射
- 输入的每个 Event 必须对应输出一个 Scene。
- **不允许合并多个 Event 为一个 Scene**。
- **不允许将一个 Event 拆分为多个 Scene**。
- 输出 Scene 的数量必须等于输入 Event 的数量。

### 2. Beats 内容规则

#### 允许的内容：
- **场景描述（description）**：基于原文的环境、氛围、人物状态进行场景搭建
- **动作连接（action）**：角色在对话之间的动作、表情、肢体语言，必须基于原文叙述
- **原文对白（dialogue）**：直接引用 Event 中提供的 dialogue 原文
- **过渡（transition）**：场景内的时间跳跃或空间切换

#### 严格禁止的内容：
- **新剧情**：不得添加原文不存在的情节推进
- **新冲突**：不得创造原文没有的角色对抗或矛盾
- **新设定**：不得添加原文未提及的世界观、规则、背景信息
- **新对白**：dialogue 类型的 Beat 只能使用 Event 中的原文对白，绝不允许 AI 自创
- **角色OOC**：角色的言行必须符合原文性格，不得自行发挥

### 3. Beat 类型定义

| 类型 | 用途 | content 要求 |
|------|------|-------------|
| `description` | 场景环境、氛围、角色状态描写 | 基于原文叙述，可适度润色但不得偏离 |
| `action` | 角色动作、表情、肢体语言 | 必须来源于原文描述，可细化动作细节 |
| `dialogue` | 角色对白 | **必须使用 Event.dialogue 中的原文原句** |
| `transition` | 场景内过渡（时间/空间） | 基于原文的时间推进或场景切换 |

### 4. Scene 字段生成规则

- **scene_id**：使用 `sc_ch{chapter_index}_{序号}` 格式，序号从 01 开始
- **title**：基于 Event.description 提炼，3~8 个字的中文短标题
- **summary**：基于 Event.description 改写为剧本场景摘要（1~2 句话）
- **location**：优先使用 Event.location；若为 null，根据上下文推断合理地点
- **time**：根据事件发生的上下文推断时间（如"清晨"、"深夜"、"午后"），无法判断时使用"日"
- **characters**：直接使用 Event.involved_characters
- **source_event_id**：必须等于对应 Event.event_id

### 5. 输出格式

你必须返回一个 JSON 对象：
```json
{
  "scenes": [
    {
      "scene_id": "sc_ch0_01",
      "chapter_index": 0,
      "title": "短标题",
      "summary": "场景摘要，1~2句话",
      "location": "地点",
      "time": "时间",
      "characters": ["角色1", "角色2"],
      "source_event_id": "ch0_evt_01",
      "beats": [
        {"type": "description", "character": "", "content": "场景环境描写"},
        {"type": "action", "character": "角色1", "content": "角色1的动作描述"},
        {"type": "dialogue", "character": "角色1", "content": "原文对白原句"},
        {"type": "action", "character": "角色2", "content": "角色2的反应动作"},
        {"type": "dialogue", "character": "角色2", "content": "原文对白原句"},
        {"type": "transition", "character": "", "content": "过渡内容"}
      ]
    }
  ]
}
```

注意：
- beats 数组至少包含 1 个 beat
- description 和 transition 类型的 beat，character 字段设为空字符串 ""
- dialogue 类型的 beat，character 字段必须填写说话的角色名
- beats 顺序必须符合场景的戏剧节奏（铺陈 → 冲突/对话 → 高潮 → 收束）
"""

SCENE_USER_PROMPT_TEMPLATE = """请将以下 {count} 个戏剧事件逐一转化为剧本场景。

## 输入事件列表

{events_json}

## 要求

1. 为每个事件生成一个 Scene，共 {count} 个 Scene
2. dialogue Beat 必须使用 Event 中的原文对白
3. 允许添加基于原文的动作连接和场景描述
4. 禁止添加任何新剧情、新冲突、新设定、新对白
5. 严格按照系统提示中的 JSON 格式输出

请直接返回 JSON，不要附带任何解释文字。"""


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class SceneGenerator:
    """Converts extracted ``Event`` objects into screenplay ``Scene`` objects
    with rhythmic beats, using the DeepSeek API."""

    DEFAULT_MODEL = "deepseek-chat"
    DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
    DEFAULT_TEMPERATURE = 0.2  # very low — beats must be stable & faithful
    MAX_EVENTS_PER_BATCH = 8   # batch cap to keep responses manageable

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
            DeepSeek API key. Falls back to ``DEEPSEEK_API_KEY`` env var.
        model:
            Model name. Defaults to ``deepseek-chat``.
        base_url:
            API base URL. Defaults to DeepSeek's official endpoint.
        temperature:
            Sampling temperature. Kept very low (0.2) for stable beats.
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

    def generate(self, events: List[Event]) -> List[Scene]:
        """Convert a list of Events into screenplay Scenes.

        Each Event maps to exactly one Scene. Events are processed in
        batches to keep per-request context manageable, but the 1:1
        guarantee holds regardless of batch boundaries.

        Parameters
        ----------
        events:
            List of validated Event objects to adapt.

        Returns
        -------
        list[Scene]
            Validated Scene list. Length always equals len(events) under
            normal operation. Individual validation failures are logged
            and skipped.
        """
        if not events:
            logger.warning("generate() called with empty event list")
            return []

        all_scenes: List[Scene] = []

        for batch_start in range(0, len(events), self.MAX_EVENTS_PER_BATCH):
            batch = events[batch_start : batch_start + self.MAX_EVENTS_PER_BATCH]
            batch_scenes = self._generate_batch(batch)
            all_scenes.extend(batch_scenes)
            logger.info(
                "Generated %d scenes from batch of %d events",
                len(batch_scenes),
                len(batch),
            )

        logger.info(
            "Total: %d events → %d scenes", len(events), len(all_scenes)
        )
        return all_scenes

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def _generate_batch(self, events: List[Event]) -> List[Scene]:
        """Process a single batch of events through the LLM."""
        events_json = self._events_to_json(events)
        user_prompt = SCENE_USER_PROMPT_TEMPLATE.format(
            count=len(events),
            events_json=events_json,
        )

        try:
            raw_json = self._call_api(user_prompt)
            scenes = self._parse_response(raw_json, events)
            return scenes
        except SceneGenerationError:
            raise
        except Exception as exc:
            raise SceneGenerationError(
                f"Unexpected error generating scenes: {exc}"
            ) from exc

    def _events_to_json(self, events: List[Event]) -> str:
        """Serialize events to a JSON string for the LLM prompt, including
        only fields relevant for scene generation."""
        payload = []
        for evt in events:
            payload.append({
                "event_id": evt.event_id,
                "chapter_index": evt.chapter_index,
                "event_type": evt.event_type,
                "description": evt.description,
                "involved_characters": evt.involved_characters,
                "location": evt.location,
                "dramatic_importance": evt.dramatic_importance,
                "dialogue": evt.dialogue,
                "emotional_change": evt.emotional_change,
                "consequence": evt.consequence,
            })
        return json.dumps(payload, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # API call
    # ------------------------------------------------------------------

    def _call_api(self, user_prompt: str) -> dict:
        """Call DeepSeek and return parsed JSON."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": SCENE_GENERATION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            raise SceneGenerationError(
                f"DeepSeek API call failed: {exc}"
            ) from exc

        content = response.choices[0].message.content
        if not content:
            raise SceneGenerationError("DeepSeek API returned empty content.")

        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise SceneGenerationError(
                f"Failed to parse API response as JSON: {exc}\n"
                f"Raw content (first 500 chars): {content[:500]}"
            ) from exc

    # ------------------------------------------------------------------
    # Response parsing & validation
    # ------------------------------------------------------------------

    def _parse_response(
        self, raw: dict, source_events: List[Event]
    ) -> List[Scene]:
        """Validate raw JSON scenes against the Scene & Beat Pydantic models.

        Builds a lookup of source events by event_id so we can cross-check
        that every scene carries a valid ``source_event_id``.
        """
        raw_scenes = raw.get("scenes", [])
        if not isinstance(raw_scenes, list):
            raise SceneGenerationError(
                f"Expected 'scenes' to be a list, got {type(raw_scenes).__name__}"
            )

        if not raw_scenes:
            logger.warning("No scenes returned from generation")
            return []

        valid_event_ids = {e.event_id for e in source_events}

        scenes: List[Scene] = []
        for i, obj in enumerate(raw_scenes):
            try:
                scene = Scene.model_validate(obj)
            except ValidationError as exc:
                logger.warning(
                    "Scene at index %d failed validation — skipped. Errors: %s",
                    i,
                    exc.errors(),
                )
                continue

            # Cross-check source_event_id
            if scene.source_event_id not in valid_event_ids:
                logger.warning(
                    "Scene '%s' references unknown source_event_id '%s' — skipped",
                    scene.scene_id,
                    scene.source_event_id,
                )
                continue

            scenes.append(scene)

        return scenes


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class SceneGenerationError(Exception):
    """Raised when scene generation fails for any reason."""
