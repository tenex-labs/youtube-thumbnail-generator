from __future__ import annotations

from pathlib import Path
import tempfile
import time

import streamlit as st
from openai import OpenAI

from src.thumbnail_gen.config import get_settings
from src.thumbnail_gen.generator import generate_variants_gemini, generate_variants_openai, save_generated_images
from src.thumbnail_gen.storage import list_profiles, save_style_profile
from src.thumbnail_gen.style_analyzer import build_style_markdown
from src.thumbnail_gen.youtube import download_thumbnails, fetch_channel_videos, select_top_performers


st.set_page_config(page_title="YouTube Thumbnail Generator", layout="wide")
st.title("YouTube Thumbnail Generator")
st.caption("Study winning channels, build reusable style guides, and generate iterative thumbnail variants.")


try:
    from google.genai.errors import ClientError as GeminiClientError
except Exception:  # pragma: no cover - optional runtime dependency
    GeminiClientError = None


def _is_transient_generation_error(message: str) -> bool:
    msg = message.lower()
    markers = (
        "resource_exhausted",
        "quota",
        "rate limit",
        "429",
        "503",
        "unavailable",
        "deadline expired",
        "timeout",
        "temporarily",
    )
    return any(marker in msg for marker in markers)


def _is_no_quota_error(message: str) -> bool:
    msg = message.lower()
    return "limit: 0" in msg or "quota exceeded" in msg


def _run_with_retries(callable_fn, attempts: int = 2):
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return callable_fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            msg = str(exc)
            if _is_no_quota_error(msg):
                raise
            if not _is_transient_generation_error(msg) or attempt == attempts:
                raise
            time.sleep(min(2**attempt, 4))
    raise last_exc


@st.cache_resource
def _get_openai_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key)


def _build_generation_context(
    mode: str,
    direction: str,
    manual_prompt: str,
    style_md: str,
) -> tuple[str, str]:
    if mode == "Manual prompt":
        prompt = manual_prompt.strip()
        return prompt, ""
    return direction.strip(), style_md


def _generate_images(
    image_provider: str,
    settings,
    openai_client,
    style_for_model: str,
    user_instruction: str,
    reference_images: list[Path],
    feedback: str | None,
    n: int = 3,
) -> list[bytes]:
    if image_provider == "Gemini":
        return _run_with_retries(
            lambda: generate_variants_gemini(
                api_key=settings.gemini_api_key,
                model=settings.image_model_gemini,
                style_markdown=style_for_model,
                user_direction=user_instruction,
                reference_images=reference_images,
                feedback=feedback,
                n=n,
            )
        )
    return _run_with_retries(
        lambda: generate_variants_openai(
            client=openai_client,
            model=settings.image_model_openai,
            style_markdown=style_for_model,
            user_direction=user_instruction,
            reference_images=reference_images,
            feedback=feedback,
            n=n,
        )
    )


def _generate_with_fallback(
    image_provider: str,
    settings,
    openai_client,
    style_for_model: str,
    user_instruction: str,
    reference_images: list[Path],
    feedback: str | None,
    n: int = 3,
) -> tuple[list[bytes], str | None]:
    try:
        return (
            _generate_images(
                image_provider=image_provider,
                settings=settings,
                openai_client=openai_client,
                style_for_model=style_for_model,
                user_instruction=user_instruction,
                reference_images=reference_images,
                feedback=feedback,
                n=n,
            ),
            None,
        )
    except Exception as exc:
        msg = str(exc)
        is_gemini_transient_or_quota = image_provider == "Gemini" and _is_transient_generation_error(msg)
        if (
            is_gemini_transient_or_quota
            and settings.openai_api_key
            and openai_client is not None
        ):
            images = _generate_images(
                image_provider="OpenAI",
                settings=settings,
                openai_client=openai_client,
                style_for_model=style_for_model,
                user_instruction=user_instruction,
                reference_images=reference_images,
                feedback=feedback,
                n=n,
            )
            return images, "Gemini is currently unavailable or quota-limited. Falling back to OpenAI for this run."
        raise


settings = get_settings()
openai_client = _get_openai_client(settings.openai_api_key) if settings.openai_api_key else None

if "last_generation" not in st.session_state:
    st.session_state.last_generation = None

st.header("1) Study a channel")
with st.form("study_form"):
    channel_url = st.text_input("YouTube channel/videos URL")
    max_videos = st.slider("Videos to inspect", min_value=20, max_value=200, value=80, step=10)
    top_n = st.slider("Top-performing videos to analyze", min_value=6, max_value=24, value=12, step=2)
    run_study = st.form_submit_button("Study Channel")

if run_study:
    if not settings.openai_api_key:
        st.error(
            "Studying channels currently requires OPENAI_API_KEY because style analysis uses OpenAI vision."
        )
        st.stop()
    if not channel_url.strip():
        st.warning("Enter a channel URL.")
    else:
        with st.spinner("Extracting channel videos and ranking top performers..."):
            channel_name, slug, videos = fetch_channel_videos(channel_url.strip(), max_videos=max_videos)
            top = select_top_performers(videos, top_n=top_n)
            top = download_thumbnails(top, settings.cache_dir, slug)

        with st.spinner("Analyzing style from highest-performing thumbnails..."):
            style_md = build_style_markdown(
                client=openai_client,
                channel_name=channel_name,
                channel_url=channel_url.strip(),
                top_videos=top,
                model=settings.vision_model,
            )

        profile = save_style_profile(
            style_dir=settings.style_dir,
            channel_url=channel_url.strip(),
            channel_name=channel_name,
            slug=slug,
            markdown=style_md,
            top_videos=top,
        )

        st.success(f"Saved style profile for {profile.channel_name} at {profile.style_markdown_path}")
        st.markdown(style_md)

st.divider()
st.header("2) Generate thumbnails")
profiles = list_profiles(settings.style_dir)

st.subheader("Prompt mode")
prompt_mode = st.radio(
    "How do you want to instruct generation?",
    ["Guided brief", "Manual prompt"],
    horizontal=True,
)

style_md = ""
selected_profile = None
if profiles:
    profile_options = {f"{p.channel_name} ({p.slug})": p for p in profiles}
    selected_key = st.selectbox("Style to use", list(profile_options.keys()))
    selected_profile = profile_options[selected_key]
    style_md = selected_profile.style_markdown_path.read_text(encoding="utf-8")
    with st.expander("Preview style guide"):
        st.markdown(style_md)
elif prompt_mode == "Guided brief":
    st.info("No style profiles yet. Study at least one channel to use Guided brief mode.")
    st.stop()
else:
    st.info("No saved style profiles found. Manual prompt mode will run without a style guide.")

st.subheader("Creative controls")
image_provider = st.selectbox(
    "Image generation provider",
    ["Gemini", "OpenAI"],
    index=0,
    help="Gemini uses gemini-3-pro-image-preview by default.",
)
image_model = (
    settings.image_model_gemini if image_provider == "Gemini" else settings.image_model_openai
)
st.caption(f"Model: `{image_model}`")

if prompt_mode == "Guided brief":
    direction = st.text_area("What should this thumbnail communicate?", height=120)
    manual_prompt = ""
else:
    manual_prompt = st.text_area(
        "Manual prompt (used directly)",
        height=180,
        placeholder="Write the exact image-generation prompt you want to use...",
    )
    direction = ""

uploaded = st.file_uploader(
    "Reference images to include (optional)",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
)
feedback = st.text_area("Iteration feedback (optional)", height=100)

if st.button("Generate 3 variants", type="primary"):
    user_instruction, style_for_model = _build_generation_context(
        mode=prompt_mode,
        direction=direction,
        manual_prompt=manual_prompt,
        style_md=style_md,
    )

    if not user_instruction:
        st.warning("Add generation instructions before generating.")
        st.stop()

    if image_provider == "Gemini" and not settings.gemini_api_key:
        st.error("Set GEMINI_API_KEY in `.env` to use Gemini image generation.")
        st.stop()
    if image_provider == "OpenAI" and not settings.openai_api_key:
        st.error("Set OPENAI_API_KEY in `.env` to use OpenAI image generation.")
        st.stop()

    image_paths: list[Path] = []
    for file in uploaded or []:
        suffix = Path(file.name).suffix or ".png"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file.getvalue())
            image_paths.append(Path(tmp.name))

    with st.spinner("Generating thumbnail variants..."):
        try:
            images, fallback_warning = _generate_with_fallback(
                image_provider=image_provider,
                settings=settings,
                openai_client=openai_client,
                style_for_model=style_for_model,
                user_instruction=user_instruction,
                reference_images=image_paths,
                feedback=feedback.strip() or None,
                n=3,
            )
        except Exception as exc:
            st.error(f"Generation failed: {exc}")
            st.stop()

        saved = save_generated_images(
            images,
            settings.generated_dir,
            selected_profile.slug if selected_profile else "manual",
        )

    if fallback_warning:
        st.warning(fallback_warning)

    if not saved:
        st.error("The model returned no images. Try again with a tighter prompt.")
    else:
        st.session_state.last_generation = {
            "saved": [str(p) for p in saved],
            "provider": image_provider,
            "style_for_model": style_for_model,
            "base_instruction": user_instruction,
        }
        cols = st.columns(3)
        for idx, path in enumerate(saved):
            cols[idx % 3].image(str(path), caption=path.name, use_container_width=True)
        st.success("Generated 3 variants.")

last_generation = st.session_state.get("last_generation")
if last_generation:
    st.divider()
    st.subheader("3) Pick favorite + request tweaks")
    saved_paths = [Path(p) for p in last_generation["saved"]]
    options = {p.name: p for p in saved_paths}
    favorite_name = st.radio("Choose your favorite variant", list(options.keys()), horizontal=True)
    tweak_request = st.text_area(
        "Specific tweaks for the next 3 variants",
        height=100,
        placeholder="Examples: make text bigger, brighten face, stronger contrast, move subject left...",
    )

    if st.button("Generate 3 tweaked variants"):
        if not tweak_request.strip():
            st.warning("Add at least one specific tweak.")
            st.stop()

        favorite_path = options[favorite_name]
        with st.spinner("Generating tweaked variants..."):
            try:
                images, fallback_warning = _generate_with_fallback(
                    image_provider=last_generation["provider"],
                    settings=settings,
                    openai_client=openai_client,
                    style_for_model=last_generation["style_for_model"],
                    user_instruction=last_generation["base_instruction"],
                    reference_images=[favorite_path],
                    feedback=tweak_request.strip(),
                    n=3,
                )
            except Exception as exc:
                st.error(f"Tweak generation failed: {exc}")
                st.stop()

            tweaked_saved = save_generated_images(
                images,
                settings.generated_dir,
                f"tweak_{favorite_path.stem}",
            )

        if fallback_warning:
            st.warning(fallback_warning)

        if not tweaked_saved:
            st.error("No tweaked images were returned.")
        else:
            st.session_state.last_generation = {
                "saved": [str(p) for p in tweaked_saved],
                "provider": last_generation["provider"],
                "style_for_model": last_generation["style_for_model"],
                "base_instruction": last_generation["base_instruction"],
            }
            cols = st.columns(3)
            for idx, path in enumerate(tweaked_saved):
                cols[idx % 3].image(str(path), caption=path.name, use_container_width=True)
            st.success("Generated 3 tweaked variants.")
