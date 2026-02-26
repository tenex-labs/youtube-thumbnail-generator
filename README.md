# YouTube Thumbnail Generator (MVP)

This app lets you:

1. Input a YouTube channel URL.
2. Pull that channel's videos and identify top performers by view count.
3. Analyze top thumbnail images and write a reusable style guide `.md` file.
4. Pick any studied channel style and generate 3 new thumbnail variants from your brief + optional reference images.
5. Optionally skip the guided brief and use a fully manual image prompt.
6. Pick your favorite variant and request specific tweaks to generate 3 new iterations.

## Stack

- Streamlit UI
- `yt-dlp` for channel/video metadata extraction
- OpenAI (vision/text) for thumbnail style analysis
- Gemini (`gemini-3-pro-image-preview`) or OpenAI (`gpt-image-1`) for image generation

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add API keys in `.env`:

```env
OPENAI_API_KEY=sk-...      # required for "Study Channel"
GEMINI_API_KEY=AIza...     # required for Gemini image generation
```

## Run

```bash
streamlit run app.py
```

## Data outputs

- Style guides: `data/styles/<channel-slug>.md`
- Style metadata: `data/styles/<channel-slug>.json`
- Cached source thumbnails: `data/cache/<channel-slug>/...jpg`
- Generated variants: `data/generated/...png`

## Notes

- Use channel URLs like `https://www.youtube.com/@channel/videos` for the best extraction quality.
- The generated style guide is intended to replicate design language, not copy exact artwork.
- If a channel has missing view counts in extraction results, top-performer ranking quality can drop.
- In the UI, choose provider in "Image generation provider" before generating variants.
- You can switch between "Guided brief" and "Manual prompt" in the generation section.
