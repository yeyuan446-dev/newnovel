"""
Minimal Streamlit web UI for novel-to-screenplay conversion.

Run:
    streamlit run app/web/streamlit_app.py
"""

import asyncio
import os
import sys
from pathlib import Path

# Ensure the project root is on sys.path so that `app.*` imports work
# regardless of the directory from which streamlit is launched.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
import yaml

from app.services.novel_to_yaml_service import NovelToYAMLService


# ---------------------------------------------------------------------------
# Helpers (must be defined before use — Streamlit re-executes top-to-bottom)
# ---------------------------------------------------------------------------

def _build_download_name(title: str, filename: str) -> str:
    """Build a clean download filename for the YAML output."""
    base = title.strip() if title.strip() else Path(filename).stem
    safe = base.replace(" ", "_").replace("/", "_").replace("\\", "_")
    return f"{safe}_screenplay.yaml" if safe else "screenplay.yaml"


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI 小说转剧本工具",
    page_icon="🎬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar — API key
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ 设置")

    default_key = os.getenv("DEEPSEEK_API_KEY", "")
    api_key = st.text_input(
        "DeepSeek API Key",
        value=default_key,
        type="password",
        placeholder="sk-...",
        help="优先使用 DEEPSEEK_API_KEY 环境变量。也可在此手动输入。",
    )

    max_concurrent = st.slider(
        "并发章节数",
        min_value=1,
        max_value=5,
        value=2,
        help="同时处理几个章节。越大越快，但可能触发 API 限流。",
    )

    st.divider()
    st.caption("小说 → 事件 → 场景 → YAML")

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

st.title("🎬 AI 小说转剧本工具")
st.caption("上传小说 TXT 文件，自动提取戏剧事件并生成剧本场景 YAML。")

# -- File upload --
uploaded_file = st.file_uploader(
    "📂 上传小说 TXT 文件",
    type=["txt"],
    accept_multiple_files=False,
    help="文件编码必须为 UTF-8。",
)

# -- Title input --
novel_title = st.text_input(
    "📝 作品标题（可选）",
    value="",
    placeholder="例如：斗破苍穹",
    help="用于 YAML 文件命名。留空则使用上传文件名。",
)

# -- Generate button --
generate_clicked = st.button(
    "🚀 生成剧本",
    type="primary",
    use_container_width=True,
    disabled=(uploaded_file is None),
)

# ---------------------------------------------------------------------------
# Placeholders for results (populated after generation)
# ---------------------------------------------------------------------------

stats_container = st.container()
yaml_container = st.container()
download_container = st.container()

# ---------------------------------------------------------------------------
# Generation logic
# ---------------------------------------------------------------------------

if generate_clicked and uploaded_file is not None:

    # -- Validate API key --
    if not api_key:
        st.error("❌ 请先在侧边栏输入 DeepSeek API Key。")
        st.stop()

    # -- Read uploaded file --
    try:
        raw_bytes = uploaded_file.read()
        novel_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        st.error(
            "❌ 文件编码不是 UTF-8。请将小说文件另存为 UTF-8 编码后重试。"
        )
        st.stop()
    except Exception as exc:
        st.error(f"❌ 读取文件失败：{exc}")
        st.stop()

    if not novel_text.strip():
        st.error("❌ 文件内容为空。")
        st.stop()

    # -- Status display --
    st.divider()
    status_area = st.empty()

    try:
        # ---- Run pipeline ----
        with st.spinner("⏳ 正在处理中，请耐心等待…"):
            service = NovelToYAMLService(
                api_key=api_key,
                max_concurrent_chapters=max_concurrent,
            )
            yaml_output = asyncio.run(
                service.convert(
                    novel_text,
                    title=novel_title.strip(),
                    source_filename=uploaded_file.name,
                )
            )

        # ---- Parse stats from YAML ----
        data = yaml.safe_load(yaml_output)
        scenes = data.get("scenes", []) if isinstance(data, dict) else []
        characters_list = data.get("characters", []) if isinstance(data, dict) else []

        total_scenes = len(scenes)
        total_chapters = (
            data.get("metadata", {}).get("total_chapters", 0)
            if isinstance(data, dict) else 0
        )
        # Fallback: count unique chapter_index from scenes
        if not total_chapters:
            chapters_set = {s.get("chapter_index") for s in scenes if isinstance(s, dict)}
            total_chapters = len(chapters_set)
        event_ids = {
            s.get("source_event_id")
            for s in scenes
            if isinstance(s, dict) and s.get("source_event_id")
        }
        total_events = len(event_ids)
        total_characters = len(characters_list)

        status_area.success("✅ 剧本生成完成！")

        # ---- Stats ----
        with stats_container:
            st.subheader("📊 生成统计")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("📖 章节数", total_chapters)
            col2.metric("🎭 事件数", total_events)
            col3.metric("🎬 场景数", total_scenes)
            col4.metric("👤 角色数", total_characters)

        # ---- YAML display ----
        with yaml_container:
            st.subheader("📄 剧本 YAML")
            st.code(yaml_output, language="yaml", line_numbers=True)

        # ---- Download ----
        with download_container:
            download_name = _build_download_name(novel_title, uploaded_file.name)
            st.download_button(
                label="⬇️ 下载 screenplay.yaml",
                data=yaml_output,
                file_name=download_name,
                mime="application/x-yaml",
                use_container_width=True,
            )

    except ValueError as exc:
        st.error(f"❌ 参数错误：{exc}")
    except Exception as exc:
        st.error(f"❌ 生成失败：{exc}")

elif generate_clicked and uploaded_file is None:
    st.warning("⚠️ 请先上传小说 TXT 文件。")
