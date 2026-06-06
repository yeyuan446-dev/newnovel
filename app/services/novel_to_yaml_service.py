"""
Novel-to-YAML Orchestration Service

End-to-end pipeline that converts a raw novel text file into a structured
YAML screenplay breakdown:

    1. Split novel into chapters
    2. Extract dramatic events from each chapter (via EventExtractor + LLM)
    3. Generate screenplay scenes from events (via SceneGenerator + LLM)
    4. Export all scenes as a YAML document

Supports concurrent per-chapter processing with full error isolation so
that one failing chapter does not block the rest.
"""

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import yaml

from app.pipelines.event_extractor import EventExtractionError, EventExtractor
from app.pipelines.scene_generator import SceneGenerationError, SceneGenerator
from app.schemas.scene import Scene

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Chapter-split patterns
# ---------------------------------------------------------------------------

# Matches lines like "第X章", "第XX章", "第X卷", optionally followed by a title.
# Also handles "Chapter X" for bilingual inputs.
_CHAPTER_PATTERN = re.compile(
    r"(?:^|\n)\s*"
    r"(?:第\s*[零一二三四五六七八九十百千\d]+\s*[章节卷]"
    r"|Chapter\s+\d+"
    r"|CHAPTER\s+\d+)"
    r"[^\n]*\n",
    re.MULTILINE,
)

# Minimum chapter count to consider a split successful.
_MIN_CHAPTERS_FOR_SPLIT = 3


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class NovelToYAMLService:
    """Orchestrates the full novel → YAML screenplay pipeline.

    Usage::

        service = NovelToYAMLService(api_key="sk-...")
        yaml_output = await service.convert(novel_text)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        max_concurrent_chapters: int = 3,
    ) -> None:
        """
        Parameters
        ----------
        api_key:
            DeepSeek API key. Falls back to ``DEEPSEEK_API_KEY`` env var.
        model:
            Model name for both extractor and generator.
        base_url:
            API base URL override.
        max_concurrent_chapters:
            Maximum number of chapters to process in parallel.
            Higher values speed up conversion but increase API rate-limit
            pressure. Default is 3.
        """
        self.max_concurrent = max_concurrent_chapters

        # Both stages share the same API client config.
        self.event_extractor = EventExtractor(
            api_key=api_key,
            model=model,
            base_url=base_url,
        )
        self.scene_generator = SceneGenerator(
            api_key=api_key,
            model=model,
            base_url=base_url,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def convert(
        self,
        novel_text: str,
        title: str = "",
        source_filename: str = "",
    ) -> str:
        """Run the full pipeline and return a YAML string.

        Parameters
        ----------
        novel_text:
            The complete novel text to convert.
        title:
            Novel title, included in the YAML metadata header.
        source_filename:
            Source filename, included in the YAML metadata header.

        Returns
        -------
        str
            YAML document containing metadata, characters, and all
            generated scenes.  Returns an error summary when no scenes
            were produced.
        """
        if not novel_text.strip():
            raise ValueError("novel_text must not be empty")

        # ---- Step 1: Split chapters ----
        chapters = self._split_chapters(novel_text)
        logger.info(
            "📖 Split novel into %d chapter(s)",
            len(chapters),
        )
        for idx, text in chapters:
            logger.info("   Chapter %d: %d chars", idx, len(text))

        if not chapters:
            raise ValueError("Failed to split novel into chapters")

        # ---- Step 2 & 3: Extract events & generate scenes (concurrent) ----
        semaphore = asyncio.Semaphore(self.max_concurrent)
        tasks = [
            self._process_chapter(idx, text, semaphore)
            for idx, text in chapters
        ]
        results: List[List[Scene]] = await asyncio.gather(*tasks)

        # Flatten per-chapter scene lists into a single sorted list.
        all_scenes: List[Scene] = []
        for chapter_scenes in results:
            all_scenes.extend(chapter_scenes)

        # Sort by (chapter_index, scene_id) for a stable, readable output.
        all_scenes.sort(key=lambda s: (s.chapter_index, s.scene_id))
        logger.info("🎬 Total scenes generated: %d", len(all_scenes))

        # ---- Step 4: Extract unique characters & generate descriptions ----
        char_descriptions: Dict[str, str] = {}
        if all_scenes:
            char_names = self._collect_characters(all_scenes)
            logger.info("👤 Unique characters found: %d", len(char_names))
            if char_names:
                char_descriptions = await self._generate_character_descriptions(
                    char_names, all_scenes
                )

        # ---- Step 5: Export YAML ----
        yaml_output = self._export_yaml(
            scenes=all_scenes,
            title=title,
            source=source_filename,
            total_chapters=len(chapters),
            character_descriptions=char_descriptions,
        )
        logger.info("📄 YAML exported (%d chars)", len(yaml_output))
        return yaml_output

    # ------------------------------------------------------------------
    # Chapter splitting
    # ------------------------------------------------------------------

    def _split_chapters(self, text: str) -> List[Tuple[int, str]]:
        """Split raw novel text into (chapter_index, chapter_text) pairs.

        Uses regex to detect chapter boundaries. When fewer than
        ``_MIN_CHAPTERS_FOR_SPLIT`` boundaries are found the entire text is
        treated as a single chapter.
        """
        matches = list(_CHAPTER_PATTERN.finditer(text))

        if len(matches) < _MIN_CHAPTERS_FOR_SPLIT:
            logger.warning(
                "Only %d chapter marker(s) found (< %d) — treating entire text "
                "as a single chapter",
                len(matches),
                _MIN_CHAPTERS_FOR_SPLIT,
            )
            return [(0, text.strip())]

        chapters: List[Tuple[int, str]] = []
        for i, match in enumerate(matches):
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            chapter_text = text[start:end].strip()
            if chapter_text:
                chapters.append((i, chapter_text))

        logger.info(
            "Detected %d chapter marker(s), extracted %d non-empty chapter(s)",
            len(matches),
            len(chapters),
        )
        return chapters

    # ------------------------------------------------------------------
    # Per-chapter pipeline (event extraction → scene generation)
    # ------------------------------------------------------------------

    async def _process_chapter(
        self,
        chapter_index: int,
        chapter_text: str,
        semaphore: asyncio.Semaphore,
    ) -> List[Scene]:
        """Extract events from one chapter, then generate scenes.

        Wrapped in a semaphore to bound concurrent API calls.  Errors at
        either stage are caught and logged; an empty list is returned for
        the chapter so the rest of the pipeline can continue.
        """
        async with semaphore:
            logger.info("🔄 Chapter %d: starting...", chapter_index)

            # -- Extract events --
            try:
                events = await asyncio.to_thread(
                    self.event_extractor.extract,
                    chapter_text,
                    chapter_index,
                )
            except (EventExtractionError, Exception) as exc:
                logger.error(
                    "❌ Chapter %d: event extraction failed — %s",
                    chapter_index,
                    exc,
                )
                return []

            if not events:
                logger.warning("⚠️ Chapter %d: zero events extracted", chapter_index)
                return []

            logger.info(
                "📝 Chapter %d: extracted %d event(s): %s",
                chapter_index,
                len(events),
                [e.event_id for e in events],
            )
            for evt in events:
                logger.info(
                    "   [%s] type=%-14s importance=%d  %s",
                    evt.event_id,
                    evt.event_type,
                    evt.dramatic_importance,
                    evt.description[:60],
                )

            # -- Generate scenes --
            try:
                scenes = await asyncio.to_thread(
                    self.scene_generator.generate,
                    events,
                )
            except (SceneGenerationError, Exception) as exc:
                logger.error(
                    "❌ Chapter %d: scene generation failed — %s",
                    chapter_index,
                    exc,
                )
                return []

            logger.info(
                "🎞️  Chapter %d: generated %d scene(s): %s",
                chapter_index,
                len(scenes),
                [s.scene_id for s in scenes],
            )
            for sc in scenes:
                logger.info(
                    "   [%s] %-20s  location=%-15s  beats=%-2d  ← %s",
                    sc.scene_id,
                    sc.title,
                    sc.location,
                    len(sc.beats),
                    sc.source_event_id,
                )

            return scenes

    # ------------------------------------------------------------------
    # Character extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_characters(scenes: List[Scene]) -> List[str]:
        """Extract a sorted, deduplicated list of character names from all scenes."""
        names: set[str] = set()
        for sc in scenes:
            for name in sc.characters:
                if name.strip():
                    names.add(name.strip())
        return sorted(names)

    async def _generate_character_descriptions(
        self,
        names: List[str],
        scenes: List[Scene],
    ) -> Dict[str, str]:
        """Generate one-line character descriptions via LLM based on scene context.

        Returns a mapping of ``{name: description}``.  Names that the LLM
        fails to describe are given an empty string.
        """
        # Build a light context summary: titles + character appearances.
        context_parts: List[str] = []
        for sc in scenes[:20]:  # cap at 20 scenes to keep prompt lean
            context_parts.append(
                f"[{sc.title}] chars={sc.characters} | {sc.summary[:80]}"
            )
        context = "\n".join(context_parts)

        prompt = (
            f"以下是一部中文小说的场景摘要，请为下列角色各写一句简短的中文描述"
            f"（10~20字），描述其身份或性格特征。\n\n"
            f"场景信息：\n{context}\n\n"
            f"角色列表：{names}\n\n"
            f'请返回一个JSON对象，格式：{{"角色名": "描述", ...}}\n'
            f"只返回JSON，不要附带解释。"
        )

        try:
            raw_json = await asyncio.to_thread(self._call_character_api, prompt)
            if isinstance(raw_json, dict):
                return {name: raw_json.get(name, "") for name in names}
        except Exception as exc:
            logger.warning("Character description generation failed: %s", exc)

        return {name: "" for name in names}

    def _call_character_api(self, prompt: str) -> dict:
        """Thin wrapper for the character-description LLM call."""
        import json as _json

        response = self.event_extractor.client.chat.completions.create(
            model=self.event_extractor.model,
            temperature=0.2,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        if not content:
            return {}
        return _json.loads(content)

    # ------------------------------------------------------------------
    # YAML export
    # ------------------------------------------------------------------

    def _export_yaml(
        self,
        scenes: List[Scene],
        title: str = "",
        source: str = "",
        total_chapters: int = 0,
        character_descriptions: Optional[Dict[str, str]] = None,
    ) -> str:
        """Serialize scenes + metadata + characters to a YAML document.

        Output structure::

            # Header comment
            metadata:
              title: ...
              source: ...
              generated_at: ...
              total_chapters: ...
            total_scenes: N
            characters:
              - name: ...
                description: ...
            scenes:
              - ...
        """
        if not scenes:
            logger.warning("No scenes to export — returning empty YAML summary")
            return (
                "# Novel-to-Screenplay Conversion\n"
                "# Status: No scenes generated\n"
                f"total_scenes: 0\n"
                f"scenes: []\n"
            )

        # -- Metadata --
        metadata = {
            "title": title or "Untitled",
            "source": source or "unknown",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_chapters": total_chapters,
        }

        # -- Characters --
        char_descs = character_descriptions or {}
        characters_list: List[Dict[str, str]] = []
        all_names = self._collect_characters(scenes)
        for name in all_names:
            characters_list.append({
                "name": name,
                "description": char_descs.get(name, ""),
            })

        # -- Scenes --
        scenes_data = [sc.model_dump() for sc in scenes]

        # -- Assemble & serialize --
        payload: Dict = {
            "metadata": metadata,
            "total_scenes": len(scenes),
            "characters": characters_list,
            "scenes": scenes_data,
        }

        yaml_str = yaml.dump(
            payload,
            allow_unicode=True,
            default_flow_style=False,
            sort_keys=False,
            indent=2,
        )

        header = (
            f"# Novel-to-Screenplay Conversion\n"
            f"# Title: {metadata['title']}\n"
            f"# Source: {metadata['source']}\n"
            f"# Generated: {metadata['generated_at']}\n"
            f"# Total chapters: {total_chapters}\n"
            f"# Total scenes: {len(scenes)}\n\n"
        )
        return header + yaml_str

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _chapter_range(scenes: List[Scene]) -> str:
        """Return a human-readable chapter range string, e.g. '0–4'."""
        if not scenes:
            return "none"
        indices = sorted({s.chapter_index for s in scenes})
        if len(indices) == 1:
            return str(indices[0])
        return f"{indices[0]}–{indices[-1]}"
