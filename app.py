import asyncio
import base64
import copy
import gc
import json
import math
import os
import textwrap
import time
import urllib.parse
from io import BytesIO

import edge_tts
import numpy as np
import requests
import streamlit as st
from google import genai
from google.genai import types
from huggingface_hub import InferenceClient
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from moviepy.editor import (
    AudioFileClip,
    CompositeAudioClip,
    VideoFileClip,
    concatenate_audioclips,
    concatenate_videoclips,
)
from moviepy.video.VideoClip import VideoClip as DynamicVideoClip

st.set_page_config(
    page_title="Faceless Reels & Shorts Empire Studio (Free)",
    page_icon="🚀",
    layout="wide",
)

st.markdown(
    """
    <style>
      html, body, [class*="css"] { font-size: 15px; }
      .stApp { background-color: #090d16; color: #f1f5f9; }
      .hero-box {
        background: linear-gradient(120deg, #111827 0%, #1e1b4b 55%, #31102f 100%);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 16px 20px;
        margin-bottom: 14px;
      }
      .hero-badge {
        background: linear-gradient(90deg, #f43f5e, #f97316);
        color: #ffffff;
        font-weight: 800;
        font-size: 11px;
        padding: 4px 12px;
        border-radius: 999px;
        letter-spacing: 0.6px;
      }
      .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 40px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

ANIMATION_STYLES_10 = {
    "1. 3D Pixar / Disney Feature Animation": (
        "3D Pixar and Disney feature film animation style, expressive stylized character, "
        "warm volumetric rim lighting, rich subsurface textures, cinematic depth of field, 8k render, no text"
    ),
    "2. High-Budget Japanese Anime (Makoto Shinkai / Ufotable)": (
        "High-budget theatrical Japanese anime art style, vibrant glowing atmosphere, crisp cel shading, "
        "detailed painted background, dramatic lighting rays, expressive eyes, 8k anime key visual, no text"
    ),
    "3. Studio Ghibli Hand-Painted Watercolor": (
        "Studio Ghibli hand-painted watercolor anime aesthetic, lush painterly clouds and scenery, "
        "soft nostalgic daylight, warm organic brushwork, charming storybook atmosphere, no text"
    ),
    "4. Spider-Verse Halftone Comic Pop-Art": (
        "Into the Spider-Verse stylized 3D comic animation, bold ink outlines, Ben-Day halftone dots, "
        "chromatic aberration accents, high-contrast neon street lighting, dynamic camera angle, no text"
    ),
    "5. Dark Noir Graphic Novel / Sin City": (
        "High-contrast dark noir graphic novel illustration, dramatic chiaroscuro shadows, moody rain-slicked "
        "atmosphere, selective crimson and gold highlights, gritty ink linework, no text"
    ),
    "6. Claymation / Stop-Motion Studio (Aardman Style)": (
        "Handcrafted stop-motion claymation studio miniature look, tactile fingerprint clay textures, "
        "soft miniature set lighting, tilt-shift shallow focus, charming handmade aesthetic, no text"
    ),
    "7. Cyberpunk Neon 3D Sci-Fi": (
        "Futuristic cyberpunk 3D CGI animation, glowing cyan and magenta neon reflections, wet dark asphalt, "
        "holographic atmosphere, sleek sci-fi environment, Unreal Engine 5 raytracing, no text"
    ),
    "8. Epic 3D Unreal Engine 5 Mythological & Historical": (
        "Epic Unreal Engine 5 hyper-detailed 3D cinematic render, golden divine rim light, atmospheric dust "
        "particles, dramatic heroic framing, museum-grade textures, 8k cinema still, no text"
    ),
    "9. Clean 2D Vector Motion Graphics (Kurzgesagt / Explainer)": (
        "Modern flat 2D vector motion graphics illustration like Kurzgesagt, bold geometric shapes, "
        "vibrant gradient palettes, clean visual metaphors, crisp high-retention social media explainer art, no text"
    ),
    "10. Photorealistic 35mm Viral Documentary Cinema": (
        "Photorealistic 35mm cinema film frame, dramatic moody studio lighting, anamorphic bokeh, "
        "ultra-detailed realism, viral documentary storytelling aesthetic, 8k raw film, no text"
    ),
}

FORMAT_PRESETS = {
    "9:16 Vertical Reel / YouTube Short (720x1280)": (720, 1280),
    "16:9 YouTube Long-Form Video (1280x720)": (1280, 720),
    "4:5 Instagram Portrait Feed (1080x1350)": (1080, 1350),
}

TTS_VOICES = {
    "English India (Male - Prabhat - Natural & Clear)": "en-IN-PrabhatNeural",
    "English India (Female - Neerja - Engaging)": "en-IN-NeerjaNeural",
    "English US (Male - Christopher - Deep Authority)": "en-US-ChristopherNeural",
    "English US (Male - Guy - Energetic Creator)": "en-US-GuyNeural",
    "English US (Female - Aria - Crisp Storyteller)": "en-US-AriaNeural",
    "Kannada (Male - Gagan - Deep & Clear)": "kn-IN-GaganNeural",
    "Kannada (Female - Sapna - Warm & Expressive)": "kn-IN-SapnaNeural",
}

MOTION_MODES = ["Auto Alternate", "Zoom In", "Zoom Out", "Pan Right", "Pan Left"]
SUBTITLE_MODES = ["English Only", "Kannada Only", "Dual (English + Kannada)", "No Subtitles"]
SUBTITLE_POSITIONS = ["Bottom (Reels Safe Zone)", "Center (Viral Hook Style)", "Top"]
FPS = 24

GROWTH_PROMPTS = {
    "Prompt 1: Niche Score (RPM, Competition & 50-Pt Verdict)": """I want to start a faceless YouTube & Reels channel in the niche: [NICHE]. Before I invest any time or money, score how worth pursuing it really is.

Rate it on 5 factors, 1 to 10, with a short reason for each:
1. Monetization ceiling: CPM/RPM range, sponsor categories, affiliate potential.
2. Audience size & search demand: is there enough steady volume for 2 to 3 videos a week?
3. Competition: are the top channels beatable or locked in?
4. Longevity: evergreen or trend dependent?
5. Production difficulty for a solo faceless creator.

Then give me a total out of 50, a one-line verdict on whether to enter, the single biggest risk of building here, and one underserved angle a new channel could realistically own within 6 months of consistent posting.""",

    "Prompt 2: Competitor DNA Reverse-Engineer": """Analyze this YouTube / Instagram competitor channel or niche leader: [COMPETITOR] in the [NICHE] space.
Reference links & inspiration:
[REF_LINKS]

Reverse engineer exactly why it works so I can build a sharper competitor. Be specific, not surface level:
- Content format: average video length, structure from open to close, pacing, and visual consistency.
- Title & Hook formula: study their top performing videos and find the exact repeating pattern, emotional trigger, and words that keep showing up.
- Thumbnail / Cover strategy: color palette, faces vs objects, text overlay style, dominant emotion, and visual brand consistency.
- Finish by naming one clear content gap: a topic, angle, or format this audience wants but is not getting. That gap is my entry point. Deliver it all as a structured channel DNA report.""",

    "Prompt 3: 10 High-CTR Viral Titles & Cover Brief": """Write 10 high-performing YouTube / Reels titles for this video concept: [TOPIC] in niche [NICHE].
Reference links & style notes:
[REF_LINKS]

Engineer every title purely for click-through rate and scroll-stop power, using this exact mix:
- 2+ curiosity gap titles that withhold one critical detail
- 3+ number-based list titles
- 2+ high-stakes titles where something big is lost or at risk
- 1+ story title built around a specific person or event
- 1+ contrast title that sets up an outcome the viewer would not expect

Rules: every title must be fully deliverable, 6 to 12 words, and at least 3 must open with a number.
Then pick the single strongest title, explain in one sentence why it wins on CTR, and describe the thumbnail/cover image that pairs with it in 2 to 3 sentences.""",

    "Prompt 4: First 60-Second Retention Hook Builder": """Write the first 60 seconds of a voiceover script for a video titled: "[TOPIC]" in niche [NICHE].
Reference links & notes:
[REF_LINKS]

Engineer the hook to hold viewers through the first minute, where most drop-off happens. Follow this structure strictly:
- 0 to 5s: open with the single most extreme or counterintuitive fact in the video. Zero greeting, no intro, no "hey guys".
- 5 to 20s: escalate with a specific detail, number, or story beat that deepens investment and makes leaving feel like a loss.
- 20 to 40s: tease the full payoff. Tell them exactly what they will discover by staying.
- 40 to 60s: plant a second hook. Drop a contradiction or open question that resets curiosity and makes stopping feel uncomfortable.

Write clean, direct voiceover narration where every sentence pulls into the next.""",

    "Prompt 5: Complete 4-Phase Retention Script Ghostwriter": """Write a complete retention-engineered voiceover script for a video titled: "[TOPIC]" in niche [NICHE].
Reference links & notes:
[REF_LINKS]

Build it across 4 phases. Do not deviate, and do not pad any phase:
- Phase 1, Hook (first 15-60 seconds): open with the most surprising fact, match the hook immediately, and make leaving feel costly.
- Phase 2, Setup: establish the context, stakes, and why it matters to someone who knew nothing before watching.
- Phase 3, Core: escalate in stages. Include at least one reframe or twist at the midpoint that changes how they understand everything so far. End each segment on a mini-hook into the next.
- Phase 4, Payoff: resolve the central tension, then close on one unexpected fact or perspective shift that makes the video feel complete. No generic summary, no "like and subscribe" filler.""",

    "Prompt 6: High-CTR Thumbnail & Reel Cover Design Brief": """Create a complete thumbnail & vertical Reel cover design brief for a video titled: "[TOPIC]" in niche [NICHE].
Reference links & notes:
[REF_LINKS]

Cover every element needed:
- Background: recommended environment (solid color, blurred scene, graphic treatment, or image type) and why it earns the click.
- Foreground: primary subject, placement, scale, and how it creates visual tension against the background.
- Text overlay: exact words (4 words max), font weight, placement, and why that phrasing earns the click.
- Emotion: single dominant emotion triggered at a glance (curiosity, shock, nostalgia, desire, fear, or disbelief) and how the visual achieves it.
- Color palette: 2 to 3 colors with hex codes, labeled dominant or accent, with high feed contrast.
- CTR risk: one common mistake that quietly kills click-through rate on this type of cover.
- A/B variants: 2 alternative versions testing different click hypotheses.""",

    "Prompt 7: 30-Day Strategic Upload Calendar": """Create a full 30-day upload calendar for a brand-new faceless channel in the niche: [NICHE]. Frequency: 3 to 5 videos per week (Reels/Shorts + weekly deep dive).
Reference links & notes:
[REF_LINKS]

For every video include:
1. Upload day and week number
2. Working title tuned for CTR or search
3. Format (list, story, explainer, comparison, or case study)
4. Main keyword/hashtag targeted
5. Strategic purpose in Month 1

Structure with intention: the first 4 videos establish channel authority and trust. From Week 2, alternate search-anchored evergreen videos with high-upside viral entertainment swings. Close by naming the single video with the highest breakout ceiling and why.""",

    "Prompt 8: Complete Faceless Channel Brand Identity": """Define the complete brand identity for a new faceless channel in the niche: [NICHE].
Reference links & notes:
[REF_LINKS]

- Positioning: one sharp sentence on who the channel is for, what it reliably delivers, and what makes it meaningfully different from existing channels.
- Tone of voice: 3 precise adjectives, plus 1 tone the channel must strictly avoid and why it would repel this audience.
- Target viewer: age range, how they discover Shorts/Reels/YouTube, what else they watch, what gap they feel, and what makes them follow after one video.
- Recurring series: propose one signature series that can run 50+ episodes without wearing thin. Give the 2-sentence premise, episode title formula, and why it compounds subscriber loyalty.""",

    "Prompt 9: SEO Keyword & Viral Topic Miner": """Generate a full keyword and topic research report for a faceless channel in the niche: [NICHE] to shape the first 3 months of content. Keep every output concrete and ready to use:
Reference links & notes:
[REF_LINKS]

- Primary keywords: 5 high-volume keywords/topics with estimated search intent (informational, entertainment, comparison) and competition level.
- Long-tail keywords: 10 lower-competition, high-intent phrases a brand-new channel can realistically rank for within 60-90 days.
- Question hooks: 5 keywords phrased as full questions that work directly as Reel hooks or video titles with zero edits.
- Trending subtopics: 3 rising subtopics in this niche that are growing fast and not yet saturated, with one line on why timing is ideal right now.""",

    "Prompt 10: YouTube Partner Map (0 to 100K Roadmap)": """Build a detailed growth roadmap for a faceless channel in the niche: [NICHE]. Be specific about realistic milestones at each stage:
Reference links & notes:
[REF_LINKS]

- Phase 1 (0 to 1,000 subscribers & 4,000 watch hours / 10M Shorts views): realistic timeline for this niche, which formats build watch hours and followers fastest, and foundational habits that prepare for Phase 2.
- Phase 2 (1,000 to 10,000 subscribers): optimal upload cadence and Shorts-to-long-form mix, how to study top competitors for ownable gaps, and exact analytics signals (retention %, swipe rate, CTR) showing readiness to scale.
- Phase 3 (10,000 to 100,000 subscribers): full monetization & growth stack (AdSense, affiliate, digital products, sponsors), highest-ceiling formats, repeatable production system, and how to turn casual Reel viewers into loyal returning subscribers.""",
}

DEFAULT_SCENES = [
    {
        "narration_en": "Why did young Hanuman leap toward the glowing sun thinking it was a sweet golden fruit? Watch what happened next.",
        "narration_kn": "ಹೊಳೆಯುವ ಸೂರ್ಯನನ್ನು ಸಿಹಿಯಾದ ಬಂಗಾರದ ಹಣ್ಣು ಎಂದು ಭಾವಿಸಿ ಬಾಲ ಹನುಮಂತ ಏಕೆ ಹಾರಿದನು? ಮುಂದೇನಾಯಿತು ನೋಡಿ.",
        "visual": "Expressive young mythological monkey hero leaping joyfully toward a glowing golden sun above fluffy clouds, warm cinematic light",
        "motion": "Zoom In",
    },
    {
        "narration_en": "Even the sky gods were stunned by his fearless courage and playful energy in this timeless family legend.",
        "narration_kn": "ಈ ಕಾಲಾತೀತ ಕೌಟುಂಬಿಕ ಕಥೆಯಲ್ಲಿ ಬಾಲಕನ ನಿರ್ಭಯ ಧೈರ್ಯ ಮತ್ತು ತುಂಟತನವನ್ನು ಕಂಡು ದೇವತೆಗಳೇ ಬೆರಗಾದರು.",
        "visual": "Cheerful young hero surrounded by warm glowing celestial sparkles and friendly mythical creatures in a vibrant sky",
        "motion": "Pan Right",
    },
    {
        "narration_en": "True strength isn't just power—it's joy, devotion, and courage that brings the whole family together.",
        "narration_kn": "ನಿಜವಾದ ಶಕ್ತಿ ಕೇವಲ ಬಲವಲ್ಲ—ಅದು ಕುಟುಂಬವನ್ನು ಒಗ್ಗೂಡಿಸುವ ಆನಂದ, ಭಕ್ತಿ ಮತ್ತು ಧೈರ್ಯ.",
        "visual": "Warm golden sunset over a peaceful temple valley with joyful glowing light rays, uplifting family story ending",
        "motion": "Zoom Out",
    },
]


def _get_secret(name: str) -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name] or "")
    except Exception:
        pass
    return os.environ.get(name, "")


def _build_filled_prompt(
    prompt_choice: str,
    niche: str,
    topic: str,
    competitor: str,
    ref_links: str,
    custom_brief: str,
) -> str:
    template = GROWTH_PROMPTS.get(prompt_choice, list(GROWTH_PROMPTS.values())[0])
    filled = (
        template.replace("[NICHE]", niche.strip() or "Family, Kids, Entertainment & Mythology")
        .replace("[TOPIC]", topic.strip() or "Fun & inspiring mythology story for family and kids")
        .replace("[COMPETITOR]", competitor.strip() or "Top family & kids mythology Reels/Shorts creators")
        .replace("[REF_LINKS]", ref_links.strip() or "None provided")
    )
    if custom_brief and custom_brief.strip():
        filled += f"\n\nAdditional Modifications & Custom Brief from Creator:\n{custom_brief.strip()}"
    return filled


# --- SESSION STATE ---
for k, v in [
    ("niche_input", "Family, Kids, Entertainment & Mythology"),
    ("topic_input", "Fun & inspiring mythology stories for kids and families"),
    ("competitor_input", "Top Family, Kids & Mythology Reels/Shorts Creators"),
    ("ref_links_input", ""),
    ("custom_brief_input", ""),
    ("chosen_prompt_name", list(GROWTH_PROMPTS.keys())[0]),
    ("active_prompt_text", ""),
    ("last_prompt_signature", ""),
    ("strategy_output", ""),
    ("selected_style", list(ANIMATION_STYLES_10.keys())[0]),
    ("format_preset", list(FORMAT_PRESETS.keys())[0]),
    ("scenes", copy.deepcopy(DEFAULT_SCENES)),
    ("scene_images", []),
    ("scene_videos", []),
    ("scene_durations", []),
    ("scene_audios", []),
    ("bgm_path", ""),
    ("bgm_volume", 0.16),
    ("voice_volume", 1.0),
    ("sub_mode", "Dual (English + Kannada)"),
    ("sub_pos", "Bottom (Reels Safe Zone)"),
    ("sub_scale", 0.92),
    ("hook_banner_enabled", True),
    ("hook_banner_text", "FAMILY MYTHOLOGY REEL"),
    ("hook_highlight_words", "MYTHOLOGY, FAMILY"),
    ("widget_rev", 0),
]:
    if k not in st.session_state:
        st.session_state[k] = v


def _sync_media_lists(target_len: int, default_dur: float = 4.5):
    while len(st.session_state.scene_images) < target_len:
        st.session_state.scene_images.append("")
    while len(st.session_state.scene_videos) < target_len:
        st.session_state.scene_videos.append("")
    while len(st.session_state.scene_durations) < target_len:
        st.session_state.scene_durations.append(float(default_dur))
    while len(st.session_state.scene_audios) < target_len:
        st.session_state.scene_audios.append("")

    st.session_state.scene_images = st.session_state.scene_images[:target_len]
    st.session_state.scene_videos = st.session_state.scene_videos[:target_len]
    st.session_state.scene_durations = st.session_state.scene_durations[:target_len]
    st.session_state.scene_audios = st.session_state.scene_audios[:target_len]


def run_async(coro):
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            nl = asyncio.new_event_loop()
            try:
                return nl.run_until_complete(coro)
            finally:
                nl.close()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


def call_gemini_text(api_key: str, prompt_text: str) -> str:
    if not api_key or not api_key.strip():
        raise ValueError("Please enter your free Gemini API Key in the left sidebar or Streamlit Secrets.")
    client = genai.Client(api_key=api_key.strip())
    last_err = None
    for model_name in ["gemini-3.8-flash", "gemini-3.5-flash-lite"]:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt_text)
                if resp and resp.text:
                    return resp.text.strip()
            except Exception as e:
                last_err = e
                time.sleep(1.2)
    raise RuntimeError(f"Gemini request failed: {last_err}")


def ensure_exact_size(pil_img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    rgb = pil_img.convert("RGB")
    if rgb.size == (target_w, target_h):
        return rgb
    scale = max(target_w / max(1, rgb.width), target_h / max(1, rgb.height))
    nw = max(target_w, int(round(rgb.width * scale)))
    nh = max(target_h, int(round(rgb.height * scale)))
    resized = rgb.resize((nw, nh), resampling)
    left = max(0, (nw - target_w) // 2)
    top = max(0, (nh - target_h) // 2)
    return resized.crop((left, top, left + target_w, top + target_h)).resize((target_w, target_h), resampling)


def generate_styled_image(
    prompt_text: str,
    target_w: int,
    target_h: int,
    gemini_key: str = "",
    hf_token: str = "",
    cf_acc: str = "",
    cf_tok: str = "",
    fal_key: str = "",
    poll_key: str = "",
    seed: int = 101,
):
    clean_p = " ".join(prompt_text.split())[:1200]
    errors = []

    if gemini_key and gemini_key.strip():
        try:
            client = genai.Client(api_key=gemini_key.strip())
            resp = client.models.generate_content(
                model="gemini-2.5-flash-image",
                contents=[clean_p],
                config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
            )
            for cand in getattr(resp, "candidates", None) or []:
                for part in getattr(getattr(cand, "content", None), "parts", None) or []:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        return ensure_exact_size(Image.open(BytesIO(inline.data)), target_w, target_h), "Gemini Image"
        except Exception as e:
            errors.append(f"Gemini: {e}")

    if fal_key and fal_key.strip():
        try:
            r = requests.post(
                "https://fal.run/fal-ai/flux/schnell",
                headers={"Authorization": f"Key {fal_key.strip()}", "Content-Type": "application/json"},
                json={
                    "prompt": clean_p,
                    "image_size": {
                        "width": max(512, min(1024, (target_w // 8) * 8)),
                        "height": max(512, min(1024, (target_h // 8) * 8)),
                    },
                    "num_inference_steps": 4,
                },
                timeout=70,
            )
            if r.ok:
                img_url = r.json().get("images", [{}])[0].get("url")
                if img_url:
                    img_bytes = requests.get(img_url, timeout=40).content
                    return ensure_exact_size(Image.open(BytesIO(img_bytes)), target_w, target_h), "fal.ai FLUX Schnell"
        except Exception as e:
            errors.append(f"fal.ai: {e}")

    if hf_token and hf_token.strip():
        try:
            client = InferenceClient(token=hf_token.strip())
            w_hf = max(512, min(1024, (target_w // 8) * 8))
            h_hf = max(512, min(1024, (target_h // 8) * 8))
            im = client.text_to_image(prompt=clean_p, model="black-forest-labs/FLUX.1-schnell", width=w_hf, height=h_hf)
            return ensure_exact_size(im, target_w, target_h), "Hugging Face FLUX.1"
        except Exception as e:
            errors.append(f"HF: {e}")

    if cf_acc and cf_acc.strip() and cf_tok and cf_tok.strip():
        try:
            url = f"https://api.cloudflare.com/client/v4/accounts/{cf_acc.strip()}/ai/run/@cf/black-forest-labs/flux-1-schnell"
            r = requests.post(
                url,
                headers={"Authorization": f"Bearer {cf_tok.strip()}", "Content-Type": "application/json"},
                json={"prompt": clean_p},
                timeout=70,
            )
            if r.ok and "image/" in r.headers.get("Content-Type", ""):
                return ensure_exact_size(Image.open(BytesIO(r.content)), target_w, target_h), "Cloudflare FLUX.1"
            b64 = r.json().get("result", {}).get("image")
            if b64:
                return ensure_exact_size(Image.open(BytesIO(base64.b64decode(b64))), target_w, target_h), "Cloudflare FLUX.1"
        except Exception as e:
            errors.append(f"Cloudflare: {e}")

    w_p = max(512, min(1024, (target_w // 8) * 8))
    h_p = max(512, min(1024, (target_h // 8) * 8))
    enc = urllib.parse.quote(clean_p[:360], safe="")
    headers = {"User-Agent": "Mozilla/5.0"}
    if poll_key and poll_key.strip():
        headers["Authorization"] = f"Bearer {poll_key.strip()}"
    for attempt in range(2):
        try:
            url = f"https://image.pollinations.ai/prompt/{enc}?width={w_p}&height={h_p}&seed={seed + attempt}&model=flux&nologo=true"
            r = requests.get(url, headers=headers, timeout=50)
            if r.ok and "image/" in r.headers.get("Content-Type", ""):
                return ensure_exact_size(Image.open(BytesIO(r.content)), target_w, target_h), "Pollinations FLUX (Free)"
        except Exception as e:
            errors.append(f"Pollinations: {e}")
            time.sleep(1.2)

    raise RuntimeError("All image generators failed: " + " | ".join(errors))


def build_animated_scene_clip(
    img_path: str,
    out_mp4: str,
    target_w: int,
    target_h: int,
    duration: float,
    motion: str,
    idx: int,
):
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    safe_dur = max(1.8, float(duration))
    modes = ["Zoom In", "Pan Right", "Zoom Out", "Pan Left"]
    active = modes[idx % len(modes)] if motion == "Auto Alternate" else motion

    with Image.open(img_path) as im:
        base_rgb = ensure_exact_size(im.convert("RGB"), target_w, target_h)
        base_rgb = ImageEnhance.Contrast(base_rgb).enhance(1.07)
        base_rgb = ImageEnhance.Color(base_rgb).enhance(1.10)

    aura_rgb = base_rgb.filter(ImageFilter.GaussianBlur(radius=14))
    aura_arr = np.asarray(aura_rgb, dtype=np.float32)

    overscan = 1.32
    cw, ch = int(round(target_w * overscan)), int(round(target_h * overscan))
    canvas = base_rgb.resize((cw, ch), resampling)

    yy, xx = np.mgrid[0:target_h, 0:target_w].astype(np.float32)
    nx = (xx / max(1.0, target_w - 1)) * 2.0 - 1.0
    ny = (yy / max(1.0, target_h - 1)) * 2.0 - 1.0
    radial_weight = np.clip((nx * nx + ny * ny) * 0.45, 0.0, 1.0)[..., None]

    def make_frame(t):
        u = max(0.0, min(1.0, float(t) / safe_dur))
        ease_u = 0.5 - 0.5 * math.cos(math.pi * u)

        breath = 0.018 * math.sin(2.0 * math.pi * u + idx * 0.8)
        if active == "Zoom In":
            scale = 1.04 + 0.16 * ease_u + breath
        elif active == "Zoom Out":
            scale = 1.20 - 0.16 * ease_u + breath
        else:
            scale = 1.12 + breath

        scale = max(1.02, min(1.28, scale))
        win_w = max(2, int(round(target_w / scale)))
        win_h = max(2, int(round(target_h / scale)))

        pan_x_amp = 42.0
        pan_y_amp = 24.0
        if active == "Pan Right":
            dx = (ease_u - 0.5) * 2.0 * pan_x_amp + 8.0 * math.sin(2.0 * math.pi * u)
            dy = 10.0 * math.sin(math.pi * u)
        elif active == "Pan Left":
            dx = (0.5 - ease_u) * 2.0 * pan_x_amp - 8.0 * math.sin(2.0 * math.pi * u)
            dy = -10.0 * math.sin(math.pi * u)
        else:
            dx = 14.0 * math.sin(2.0 * math.pi * u + idx)
            dy = (ease_u - 0.5) * pan_y_amp + 6.0 * math.cos(2.0 * math.pi * u)

        x0 = max(0, min(cw - win_w, int(round((cw - win_w) * 0.5 + dx))))
        y0 = max(0, min(ch - win_h, int(round((ch - win_h) * 0.5 + dy))))

        cropped = canvas.crop((x0, y0, x0 + win_w, y0 + win_h)).resize((target_w, target_h), resampling)
        frame_f = np.asarray(cropped, dtype=np.float32)

        glow_strength = 0.08 + 0.05 * math.sin(2.0 * math.pi * u)
        frame_f = np.clip(frame_f + aura_arr * glow_strength * (0.35 + 0.65 * radial_weight), 0, 255)
        return frame_f.astype(np.uint8)

    clip = DynamicVideoClip(make_frame, duration=safe_dur).set_duration(safe_dur)
    try:
        clip.write_videofile(
            out_mp4,
            fps=FPS,
            codec="libx264",
            audio=False,
            ffmpeg_params=["-crf", "19", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
            logger=None,
        )
    finally:
        clip.close()


def _render_single_scene(
    idx: int,
    sc: dict,
    duration: float,
    target_w: int,
    target_h: int,
    style_suffix: str,
    gemini_key: str,
    hf_token: str,
    cf_acc: str,
    cf_tok: str,
    fal_key: str,
    poll_key: str,
    regen_image: bool = True,
    seed_offset: int = 0,
):
    os.makedirs("reels_keyframes", exist_ok=True)
    os.makedirs("reels_clips", exist_ok=True)
    _sync_media_lists(len(st.session_state.scenes), default_dur=duration)

    img_file = st.session_state.scene_images[idx]
    src_name = "Existing Image"
    if regen_image or not img_file or not os.path.exists(img_file):
        full_prompt = f"{style_suffix}. Scene subject: {sc.get('visual', '')}"
        img_file = os.path.join("reels_keyframes", f"kf_{idx}_{int(time.time() * 1000)}.png")
        pil_im, src_name = generate_styled_image(
            prompt_text=full_prompt,
            target_w=target_w,
            target_h=target_h,
            gemini_key=gemini_key,
            hf_token=hf_token,
            cf_acc=cf_acc,
            cf_tok=cf_tok,
            fal_key=fal_key,
            poll_key=poll_key,
            seed=500 + idx * 17 + seed_offset,
        )
        pil_im.save(img_file)
        st.session_state.scene_images[idx] = img_file

    vid_file = os.path.join("reels_clips", f"clip_{idx}_{int(time.time() * 1000)}.mp4")
    build_animated_scene_clip(
        img_path=img_file,
        out_mp4=vid_file,
        target_w=target_w,
        target_h=target_h,
        duration=duration,
        motion=sc.get("motion", "Zoom In"),
        idx=idx,
    )
    st.session_state.scene_videos[idx] = vid_file
    st.session_state.scene_durations[idx] = float(duration)
    return src_name


@st.cache_resource(show_spinner=False)
def load_font(size: int, is_kannada: bool = False):
    font_size = max(16, int(size))
    if is_kannada:
        kn_path = "/tmp/NotoSansKannada-Bold.ttf"
        kn_urls = [
            "https://github.com/google/fonts/raw/main/ofl/notosanskannada/NotoSansKannada%5Bwght%5D.ttf",
            "https://github.com/openmaptiles/fonts/raw/master/noto-sans/NotoSansKannada-Bold.ttf",
            "https://github.com/jenskutilek/free-fonts/raw/master/Noto/Noto%20Sans%20Kannada/TTF/NotoSansKannada-Bold.ttf",
        ]
        if not os.path.exists(kn_path) or os.path.getsize(kn_path) < 20000:
            for url in kn_urls:
                try:
                    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
                    if r.ok and len(r.content) > 20000 and not r.content.lstrip().startswith(b"<!DOCTYPE html"):
                        with open(kn_path, "wb") as f:
                            f.write(r.content)
                        break
                except Exception:
                    continue

        for cand in (
            kn_path,
            "/usr/share/fonts/truetype/noto/NotoSansKannada-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansKannada-Regular.ttf",
        ):
            if os.path.exists(cand) and os.path.getsize(cand) > 20000:
                try:
                    test_font = ImageFont.truetype(cand, font_size)
                    bbox = test_font.getbbox("ಕ")
                    if bbox and (bbox[2] - bbox[0]) > 2:
                        return test_font
                except Exception:
                    continue

    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "arialbd.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, font_size)
            except Exception:
                continue
    return ImageFont.load_default()


def burn_hook_and_subtitles(
    frame_pil: Image.Image,
    en_text: str,
    kn_text: str,
    sub_mode: str,
    sub_pos: str,
    sub_scale: float,
    hook_enabled: bool,
    hook_text: str,
    hook_highlights: str,
) -> Image.Image:
    w, h = frame_pil.size
    rgba = frame_pil.convert("RGBA")
    draw = ImageDraw.Draw(rgba)

    if hook_enabled and hook_text.strip():
        hi_words = {x.strip().lower() for x in hook_highlights.split(",") if x.strip()}
        h_font = load_font(max(24, int(w * 0.044)), is_kannada=False)
        y_top = max(32, int(h * 0.055))
        for raw_ln in textwrap.wrap(hook_text.strip(), width=26)[:2]:
            words = raw_ln.split()
            sp_w = draw.textbbox((0, 0), " ", font=h_font)[2]
            widths = [draw.textbbox((0, 0), wd, font=h_font)[2] for wd in words]
            total_w = sum(widths) + max(0, len(words) - 1) * sp_w
            x_cur = max(16, (w - total_w) // 2)
            for wd, ww in zip(words, widths):
                clean = wd.strip(".,!?:;\"'()").lower()
                color = (255, 214, 10, 255) if clean in hi_words else (255, 255, 255, 255)
                for ox, oy in [(-2, 2), (2, 2), (0, 3)]:
                    draw.text((x_cur + ox, y_top + oy), wd, font=h_font, fill=(0, 0, 0, 240))
                draw.text((x_cur, y_top), wd, font=h_font, fill=color)
                x_cur += ww + sp_w
            y_top += int(w * 0.056)

    if sub_mode == "No Subtitles":
        return rgba.convert("RGB")

    blocks = []
    base_fs = max(20, int(min(w, h) * 0.034 * sub_scale))
    if sub_mode in ("English Only", "Dual (English + Kannada)") and en_text.strip():
        f_en = load_font(base_fs, is_kannada=False)
        chars_en = max(22, int((w * 0.84) / max(9, base_fs * 0.54)))
        for ln in textwrap.wrap(en_text.strip(), width=chars_en)[:2]:
            blocks.append((ln, f_en, (255, 255, 255, 255)))

    if sub_mode in ("Kannada Only", "Dual (English + Kannada)") and kn_text.strip():
        kn_fs = int(base_fs * 0.96)
        f_kn = load_font(kn_fs, is_kannada=True)
        chars_kn = max(18, int((w * 0.84) / max(9, kn_fs * 0.62)))
        for ln in textwrap.wrap(kn_text.strip(), width=chars_kn)[:2]:
            blocks.append((ln, f_kn, (255, 230, 102, 255)))

    if not blocks:
        return rgba.convert("RGB")

    line_step = base_fs + 10
    total_box_h = len(blocks) * line_step + 16
    if "Top" in sub_pos:
        cur_y = max(36, int(h * 0.14))
    elif "Center" in sub_pos:
        cur_y = (h - total_box_h) // 2
    else:
        cur_y = h - total_box_h - max(135, int(h * 0.15))

    pad_x = int(w * 0.06)
    draw.rounded_rectangle(
        [pad_x, cur_y - 8, w - pad_x, cur_y + total_box_h - 6],
        radius=14,
        fill=(10, 14, 24, 165),
    )

    for text_line, fnt, fill_rgba in blocks:
        bbox = draw.textbbox((0, 0), text_line, font=fnt)
        tx = max(20, (w - (bbox[2] - bbox[0])) // 2)
        for ox, oy in [(-2, -2), (2, -2), (-2, 2), (2, 2)]:
            draw.text((tx + ox, cur_y + oy), text_line, font=fnt, fill=(0, 0, 0, 240))
        draw.text((tx, cur_y), text_line, font=fnt, fill=fill_rgba)
        cur_y += line_step

    return rgba.convert("RGB")


# --- HEADER ---
st.markdown(
    """
    <div class="hero-box">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <span class="hero-badge">FACELESS REELS & SHORTS EMPIRE STUDIO</span>
        <span style="font-size:18px;font-weight:800;">10 Viral Growth Prompts • 10 Animation Styles • Mic Dubbing • English & Kannada</span>
      </div>
      <div style="color:#cbd5e1;font-size:13px;margin-top:6px;">
        Family, Kids, Entertainment & Mythology — Reference Links, Custom Briefs, In-Between Image Insertion, Single-Scene Edits & Bilingual Subtitles
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- SIDEBAR ---
with st.sidebar:
    st.header("🔑 API Keys (Loaded from Secrets)")
    gemini_key = st.text_input("Gemini API Key", value=_get_secret("GEMINI_API_KEY"), type="password")
    hf_token = st.text_input("Hugging Face Token", value=_get_secret("HF_TOKEN"), type="password")
    cf_acc = st.text_input("Cloudflare Account ID", value=_get_secret("CF_ACCOUNT_ID"), type="password")
    cf_tok = st.text_input("Cloudflare API Token", value=_get_secret("CF_API_TOKEN"), type="password")
    fal_key = st.text_input("fal.ai API Key", value=_get_secret("FAL_KEY"), type="password")
    poll_key = st.text_input("Pollinations API Key", value=_get_secret("POLLINATIONS_API_KEY"), type="password")

    st.divider()
    st.header("🎨 Style & Video Format")
    st.session_state.selected_style = st.selectbox(
        "Animation / Visual Style (10 Styles)",
        list(ANIMATION_STYLES_10.keys()),
        index=list(ANIMATION_STYLES_10.keys()).index(st.session_state.selected_style),
    )
    st.session_state.format_preset = st.selectbox(
        "Social Media Aspect Ratio",
        list(FORMAT_PRESETS.keys()),
        index=list(FORMAT_PRESETS.keys()).index(st.session_state.format_preset),
    )
    target_w, target_h = FORMAT_PRESETS[st.session_state.format_preset]
    st.caption(f"Output Resolution: **{target_w} × {target_h}**")

_sync_media_lists(len(st.session_state.scenes))

# --- 5 MAIN TABS ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1️⃣ Prompts, Links & Brief",
    "2️⃣ Bilingual Script & Scenes",
    "3️⃣ 10-Style Visuals & Video",
    "4️⃣ Mic Dubbing, Upload & AI Voice",
    "5️⃣ Subtitles & Download MP4",
])

# ==============================================================================
# TAB 1: LIVE NICHE/TOPIC SYNC + REFERENCE LINKS + CUSTOM BRIEF + 10 PROMPTS
# ==============================================================================
with tab1:
    st.subheader("1. Niche, Reference Links, Custom Brief & 10 Growth Prompts")
    c1, c2 = st.columns(2)
    with c1:
        st.session_state.niche_input = st.text_input("Your Channel Niche", value=st.session_state.niche_input)
        st.session_state.topic_input = st.text_input("Target Reel / Video Concept", value=st.session_state.topic_input)
    with c2:
        st.session_state.competitor_input = st.text_input("Competitor / Creator Reference", value=st.session_state.competitor_input)
        st.session_state.chosen_prompt_name = st.selectbox(
            "Select Growth Prompt (1 to 10)",
            list(GROWTH_PROMPTS.keys()),
            index=list(GROWTH_PROMPTS.keys()).index(st.session_state.chosen_prompt_name),
        )

    st.session_state.ref_links_input = st.text_area(
        "Reference Reel / Shorts Links (Paste one link per line):",
        value=st.session_state.ref_links_input,
        placeholder="https://www.instagram.com/reel/...\nhttps://www.instagram.com/reels/...",
        height=85,
    )

    st.session_state.custom_brief_input = st.text_area(
        "Your Words / Changes / Brief (Describe what to focus on, change, or modify):",
        value=st.session_state.custom_brief_input,
        placeholder="e.g., Make it kid-friendly and fun for parents to watch together, highlight moral lessons, and use vibrant animation...",
        height=85,
    )

    current_sig = (
        f"{st.session_state.chosen_prompt_name}||"
        f"{st.session_state.niche_input}||"
        f"{st.session_state.topic_input}||"
        f"{st.session_state.competitor_input}||"
        f"{st.session_state.ref_links_input}||"
        f"{st.session_state.custom_brief_input}"
    )

    if not st.session_state.active_prompt_text or current_sig != st.session_state.last_prompt_signature:
        st.session_state.active_prompt_text = _build_filled_prompt(
            st.session_state.chosen_prompt_name,
            st.session_state.niche_input,
            st.session_state.topic_input,
            st.session_state.competitor_input,
            st.session_state.ref_links_input,
            st.session_state.custom_brief_input,
        )
        st.session_state.last_prompt_signature = current_sig

    b_col1, b_col2 = st.columns(2)
    with b_col1:
        if st.button("🔄 Sync Prompt with Current Niche & Links", use_container_width=True):
            st.session_state.active_prompt_text = _build_filled_prompt(
                st.session_state.chosen_prompt_name,
                st.session_state.niche_input,
                st.session_state.topic_input,
                st.session_state.competitor_input,
                st.session_state.ref_links_input,
                st.session_state.custom_brief_input,
            )
            st.rerun()
    with b_col2:
        if st.button("✨ Tailor Prompt via Gemini from My Brief", use_container_width=True):
            meta_prompt = f"""
You are a viral short-form video strategist.
Niche: {st.session_state.niche_input}
Topic: {st.session_state.topic_input}
Reference Links:
{st.session_state.ref_links_input or "None"}

Creator's Words / Brief / Modification Notes:
{st.session_state.custom_brief_input or "Create a high-retention family & kids mythology Reel prompt."}

Base Prompt Template:
{st.session_state.active_prompt_text}

Rewrite and customize the prompt above so it directly incorporates the creator's brief, niche, topic, and reference links while staying ready to edit. Output ONLY the final prompt text.
"""
            with st.spinner("Tailoring prompt from your brief and reference links..."):
                try:
                    st.session_state.active_prompt_text = call_gemini_text(gemini_key, meta_prompt)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    edited_prompt = st.text_area(
        "Editable Prompt (Modify any line directly before running):",
        value=st.session_state.active_prompt_text,
        height=210,
    )
    st.session_state.active_prompt_text = edited_prompt

    if st.button("⚡ Run Prompt with Gemini", type="primary", use_container_width=True):
        with st.spinner("Generating response for your current niche and brief..."):
            try:
                st.session_state.strategy_output = call_gemini_text(gemini_key, st.session_state.active_prompt_text)
            except Exception as exc:
                st.error(str(exc))

    if st.session_state.strategy_output:
        st.markdown("### 📊 Generated Output")
        st.markdown(st.session_state.strategy_output)
        st.download_button(
            "⬇️ Download Output (.txt)",
            data=st.session_state.strategy_output,
            file_name="reel_strategy_output.txt",
            mime="text/plain",
        )

# ==============================================================================
# TAB 2: VIRAL REEL SCRIPT GENERATOR (ENGLISH + KANNADA + VISUAL PROMPTS)
# ==============================================================================
with tab2:
    st.subheader("2. Bilingual Reel / Short Script Builder (English + Kannada)")
    st.caption(f"Current Niche: **{st.session_state.niche_input}** | Current Topic: **{st.session_state.topic_input}**")
    num_scenes = st.slider("Number of Reel Scenes (3 to 12)", 3, 12, max(3, min(12, len(st.session_state.scenes))))
    script_mod_notes = st.text_area(
        "Modification Instructions for Script & Scenes:",
        value=st.session_state.custom_brief_input,
        placeholder="Describe tone, pacing, character focus, or changes based on your reference links...",
        height=75,
    )

    if st.button("✨ Generate / Update Bilingual Reel Script", type="primary", use_container_width=True):
        script_prompt = f"""
Create a high-retention {num_scenes}-scene faceless Reel / YouTube Short script.
Niche: {st.session_state.niche_input}
Topic: {st.session_state.topic_input}
Reference Links: {st.session_state.ref_links_input or "None"}
Visual Style: {st.session_state.selected_style}
Creator Modification Notes: {script_mod_notes or "None"}

Rules:
- Scene 1 MUST be a pattern-interrupt 0-3 second scroll-stopping hook with zero greeting.
- Keep each scene's English narration crisp (1-2 punchy sentences, ~4-6 seconds spoken).
- Provide an accurate, natural, engaging Kannada translation in Kannada script for every scene.
- Provide a vivid visual scene description without text overlays.

Return ONLY a valid JSON array of {num_scenes} objects with exact keys:
"narration_en", "narration_kn", "visual", "motion"
where "motion" is one of ["Zoom In", "Zoom Out", "Pan Right", "Pan Left"].
"""
        with st.spinner("Generating bilingual English + Kannada scenes..."):
            try:
                raw = call_gemini_text(gemini_key, script_prompt)
                if raw.startswith("```"):
                    raw = "\n".join(ln for ln in raw.splitlines() if not ln.strip().startswith("```")).strip()
                parsed = json.loads(raw)
                if isinstance(parsed, list) and parsed:
                    st.session_state.scenes = parsed[:num_scenes]
                    st.session_state.scene_images = [""] * len(st.session_state.scenes)
                    st.session_state.scene_videos = [""] * len(st.session_state.scenes)
                    st.session_state.scene_durations = [4.5] * len(st.session_state.scenes)
                    st.session_state.scene_audios = [""] * len(st.session_state.scenes)
                    st.session_state.widget_rev += 1
                    st.success(f"Updated {len(st.session_state.scenes)} scenes for '{st.session_state.topic_input}'!")
                    st.rerun()
            except Exception as exc:
                st.error(f"Script generation error: {exc}")

    rev = st.session_state.widget_rev
    for idx, sc in enumerate(st.session_state.scenes):
        with st.expander(f"🎬 Scene {idx + 1}", expanded=True):
            c_en, c_kn = st.columns(2)
            with c_en:
                sc["narration_en"] = st.text_area(
                    "English Voice / Subtitle Line",
                    value=sc.get("narration_en", ""),
                    height=85,
                    key=f"en_{idx}_{rev}",
                )
            with c_kn:
                sc["narration_kn"] = st.text_area(
                    "Kannada Voice / Subtitle Line (ಕನ್ನಡ)",
                    value=sc.get("narration_kn", ""),
                    height=85,
                    key=f"kn_{idx}_{rev}",
                )
            v_col, m_col = st.columns([3, 1])
            with v_col:
                sc["visual"] = st.text_input("Visual Scene Prompt", value=sc.get("visual", ""), key=f"vis_{idx}_{rev}")
            with m_col:
                cur_m = sc.get("motion", "Zoom In")
                sc["motion"] = st.selectbox(
                    "Camera Motion",
                    MOTION_MODES,
                    index=MOTION_MODES.index(cur_m) if cur_m in MOTION_MODES else 0,
                    key=f"mot_{idx}_{rev}",
                )

# ==============================================================================
# TAB 3: GENERATE 10-STYLE ARTWORK, INSERT BETWEEN SCENES & PER-SCENE EDITS
# ==============================================================================
with tab3:
    st.subheader(f"3. Render Visuals in Style: {st.session_state.selected_style}")
    clip_duration = st.slider("Default Visual Duration per Scene (seconds)", 3.0, 7.0, 4.5, 0.5)
    _sync_media_lists(len(st.session_state.scenes), default_dur=clip_duration)

    if st.button("🎨 Generate All Scene Artworks & Animated Clips", type="primary", use_container_width=True):
        style_suffix = ANIMATION_STYLES_10[st.session_state.selected_style]
        prog = st.progress(0.0)
        status = st.empty()
        ok_count = 0

        for idx, sc in enumerate(st.session_state.scenes):
            status.info(f"Rendering Scene {idx + 1}/{len(st.session_state.scenes)}...")
            try:
                src_name = _render_single_scene(
                    idx=idx,
                    sc=sc,
                    duration=clip_duration,
                    target_w=target_w,
                    target_h=target_h,
                    style_suffix=style_suffix,
                    gemini_key=gemini_key,
                    hf_token=hf_token,
                    cf_acc=cf_acc,
                    cf_tok=cf_tok,
                    fal_key=fal_key,
                    poll_key=poll_key,
                    regen_image=True,
                    seed_offset=0,
                )
                ok_count += 1
                st.toast(f"Scene {idx + 1} rendered via {src_name}")
            except Exception as exc:
                st.error(f"Scene {idx + 1} failed: {exc}")
            prog.progress((idx + 1) / len(st.session_state.scenes))

        if ok_count:
            status.success(f"All {ok_count} animated clips ready! Scroll down to insert images between scenes or tweak any single scene.")

    # --- INSERT YOUR OWN IMAGES IN BETWEEN SCENES ---
    with st.expander("➕ Insert Your Own Images In Between Scenes", expanded=True):
        ins_files = st.file_uploader(
            "Select image(s) to insert into your timeline",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="insert_between_imgs",
        )
        pos_options = [f"Before Scene {i + 1}" for i in range(len(st.session_state.scenes))] + [
            f"After Scene {len(st.session_state.scenes)} (At End)"
        ]
        ins_pos = st.selectbox("Where should the image(s) be inserted?", pos_options, index=len(pos_options) - 1)
        ins_motion = st.selectbox("Motion for Inserted Image Clip", MOTION_MODES, index=0)
        ins_dur = st.slider("Duration per Inserted Image (seconds)", 2.5, 8.0, float(clip_duration), 0.5, key="ins_dur_slider")
        ins_note = st.text_input("Optional caption/note for the inserted scene", placeholder="e.g., Added transition frame between Scene 2 and Scene 3")

        if st.button("📥 Insert Image(s) Into Timeline", use_container_width=True):
            if not ins_files:
                st.warning("Please choose at least one image file first.")
            else:
                os.makedirs("reels_keyframes", exist_ok=True)
                os.makedirs("reels_clips", exist_ok=True)
                insert_at = len(st.session_state.scenes) if "At End" in ins_pos else int(ins_pos.split("Scene ")[1].split()[0]) - 1
                style_suffix = ANIMATION_STYLES_10[st.session_state.selected_style]

                for offset, uf in enumerate(ins_files):
                    idx_target = insert_at + offset
                    img_out = os.path.join("reels_keyframes", f"custom_ins_{idx_target}_{int(time.time() * 1000)}.png")
                    vid_out = os.path.join("reels_clips", f"clip_ins_{idx_target}_{int(time.time() * 1000)}.mp4")

                    with Image.open(uf) as raw_im:
                        fitted = ensure_exact_size(raw_im, target_w, target_h)
                        fitted.save(img_out)

                    build_animated_scene_clip(
                        img_path=img_out,
                        out_mp4=vid_out,
                        target_w=target_w,
                        target_h=target_h,
                        duration=ins_dur,
                        motion=ins_motion,
                        idx=idx_target,
                    )

                    new_sc = {
                        "narration_en": ins_note.strip() or f"Custom visual moment {idx_target + 1}.",
                        "narration_kn": ins_note.strip() or f"ವಿಶೇಷ ದೃಶ್ಯ {idx_target + 1}.",
                        "visual": f"{style_suffix}. {ins_note.strip() or 'Custom uploaded visual frame'}",
                        "motion": ins_motion,
                    }
                    st.session_state.scenes.insert(idx_target, new_sc)
                    st.session_state.scene_images.insert(idx_target, img_out)
                    st.session_state.scene_videos.insert(idx_target, vid_out)
                    st.session_state.scene_durations.insert(idx_target, float(ins_dur))
                    st.session_state.scene_audios.insert(idx_target, "")

                st.session_state.widget_rev += 1
                st.success(f"Inserted {len(ins_files)} image clip(s) at {ins_pos}!")
                st.rerun()

    # --- PER-SCENE PREVIEW, IMPROVE/MODIFY SINGLE IMAGE & ALTER ANIMATION ---
    st.markdown("### 🎞️ Scene-by-Scene Preview, Missing Detail Fix & Motion Controls")
    style_suffix = ANIMATION_STYLES_10[st.session_state.selected_style]

    for idx, sc in enumerate(st.session_state.scenes):
        ip = st.session_state.scene_images[idx] if idx < len(st.session_state.scene_images) else ""
        vp = st.session_state.scene_videos[idx] if idx < len(st.session_state.scene_videos) else ""
        cur_dur = float(st.session_state.scene_durations[idx]) if idx < len(st.session_state.scene_durations) else float(clip_duration)

        with st.expander(f"🖼️ Scene {idx + 1} — Visual, Fix Details & Animation", expanded=(idx < 2)):
            left_col, right_col = st.columns([1.1, 1.9])
            with left_col:
                if ip and os.path.exists(ip):
                    st.image(ip, caption=f"Scene {idx + 1} Image", use_container_width=True)
                else:
                    st.info("No image generated yet for this scene.")
                if vp and os.path.exists(vp):
                    st.caption("Animated Motion Clip Preview:")
                    st.video(vp)

            with right_col:
                mod_note = st.text_input(
                    f"Modification / Missing Detail Note for Scene {idx + 1} Only:",
                    placeholder="e.g., Add glowing golden sunrise rays, show calm expression, fix background...",
                    key=f"sc_mod_note_{idx}",
                )
                m_c1, m_c2 = st.columns(2)
                with m_c1:
                    cur_mot = sc.get("motion", "Zoom In")
                    new_mot = st.selectbox(
                        f"Scene {idx + 1} Animation Motion",
                        MOTION_MODES,
                        index=MOTION_MODES.index(cur_mot) if cur_mot in MOTION_MODES else 0,
                        key=f"sc_mot_edit_{idx}",
                    )
                with m_c2:
                    new_dur = st.slider(
                        f"Scene {idx + 1} Duration (s)",
                        2.0,
                        9.0,
                        cur_dur,
                        0.5,
                        key=f"sc_dur_edit_{idx}",
                    )

                btn_c1, btn_c2 = st.columns(2)
                with btn_c1:
                    if st.button(f"🔁 Recreate ONLY Scene {idx + 1} Image + Clip", key=f"regen_sc_{idx}", use_container_width=True):
                        sc["motion"] = new_mot
                        if mod_note.strip():
                            base_vis = sc.get("visual", "").strip()
                            sc["visual"] = f"{base_vis}. Improvisation & missing details: {mod_note.strip()}".strip(". ")
                        with st.spinner(f"Recreating ONLY Scene {idx + 1} image and motion clip..."):
                            try:
                                src_name = _render_single_scene(
                                    idx=idx,
                                    sc=sc,
                                    duration=new_dur,
                                    target_w=target_w,
                                    target_h=target_h,
                                    style_suffix=style_suffix,
                                    gemini_key=gemini_key,
                                    hf_token=hf_token,
                                    cf_acc=cf_acc,
                                    cf_tok=cf_tok,
                                    fal_key=fal_key,
                                    poll_key=poll_key,
                                    regen_image=True,
                                    seed_offset=int(time.time()) % 997,
                                )
                                st.success(f"Scene {idx + 1} updated via {src_name} without touching other scenes!")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Scene {idx + 1} regeneration failed: {exc}")

                with btn_c2:
                    if st.button(f"🎬 Re-Animate ONLY Scene {idx + 1} Motion", key=f"reanim_sc_{idx}", use_container_width=True):
                        sc["motion"] = new_mot
                        if not ip or not os.path.exists(ip):
                            st.warning("Generate or upload an image for this scene first.")
                        else:
                            with st.spinner(f"Re-rendering motion for Scene {idx + 1} ({new_mot})..."):
                                try:
                                    _render_single_scene(
                                        idx=idx,
                                        sc=sc,
                                        duration=new_dur,
                                        target_w=target_w,
                                        target_h=target_h,
                                        style_suffix=style_suffix,
                                        gemini_key=gemini_key,
                                        hf_token=hf_token,
                                        cf_acc=cf_acc,
                                        cf_tok=cf_tok,
                                        fal_key=fal_key,
                                        poll_key=poll_key,
                                        regen_image=False,
                                    )
                                    st.success(f"Scene {idx + 1} motion updated to {new_mot} ({new_dur}s)!")
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Motion re-render failed: {exc}")

# ==============================================================================
# TAB 4: YOUR OWN VOICE (MIC RECORDING / UPLOAD) OR AI KANNADA/ENGLISH VOICE
# ==============================================================================
with tab4:
    st.subheader("4. Voice Dubbing Studio — Record Your Own Voice, Upload Audio, or Use AI Voice")
    os.makedirs("reels_audio", exist_ok=True)
    _sync_media_lists(len(st.session_state.scenes), default_dur=4.5)

    voice_source = st.radio(
        "Choose How You Want to Voice Your Reel:",
        [
            "🎙️ Record My Own Voice Live (Scene-by-Scene Mic Dubbing)",
            "📁 Upload My Recorded Voice File(s) (MP3 / WAV / M4A)",
            "🤖 AI Neural Voiceover (Kannada or English Free TTS)",
        ],
    )

    if "Record My Own Voice" in voice_source:
        for idx, sc in enumerate(st.session_state.scenes):
            with st.expander(f"🎙️ Dub Scene {idx + 1}", expanded=True):
                st.markdown(f"**English:** {sc.get('narration_en', '')}")
                st.markdown(f"**ಕನ್ನಡ:** {sc.get('narration_kn', '')}")
                rec_audio = st.audio_input(f"Record Voice for Scene {idx + 1}", key=f"mic_rec_{idx}")
                if rec_audio is not None:
                    out_wav = os.path.join("reels_audio", f"mic_scene_{idx}_{int(time.time())}.wav")
                    with open(out_wav, "wb") as f:
                        f.write(rec_audio.getbuffer())
                    st.session_state.scene_audios[idx] = out_wav
                    st.success(f"Saved your recorded dub for Scene {idx + 1}!")
                if st.session_state.scene_audios[idx] and os.path.exists(st.session_state.scene_audios[idx]):
                    st.audio(st.session_state.scene_audios[idx])

    elif "Upload My Recorded Voice" in voice_source:
        for idx, sc in enumerate(st.session_state.scenes):
            up_aud = st.file_uploader(
                f"Upload Voice Audio for Scene {idx + 1} ({sc.get('narration_en', '')[:45]}...)",
                type=["mp3", "wav", "m4a", "ogg"],
                key=f"up_aud_{idx}",
            )
            if up_aud is not None:
                ext = os.path.splitext(up_aud.name)[1] or ".mp3"
                out_p = os.path.join("reels_audio", f"upload_scene_{idx}_{int(time.time())}{ext}")
                with open(out_p, "wb") as f:
                    f.write(up_aud.getbuffer())
                st.session_state.scene_audios[idx] = out_p
                st.success(f"Loaded audio for Scene {idx + 1}")
            if st.session_state.scene_audios[idx] and os.path.exists(st.session_state.scene_audios[idx]):
                st.audio(st.session_state.scene_audios[idx])

    else:
        ai_c1, ai_c2 = st.columns(2)
        with ai_c1:
            ai_lang_choice = st.selectbox("Spoken AI Language", ["English", "Kannada (ಕನ್ನಡ)"])
        with ai_c2:
            filtered_voices = [
                k for k in TTS_VOICES.keys()
                if ("Kannada" in k if "Kannada" in ai_lang_choice else "English" in k)
            ]
            selected_tts_label = st.selectbox("Select AI Voice", filtered_voices)

        if st.button("🔊 Generate AI Voiceover for All Scenes", type="primary", use_container_width=True):
            voice_id = TTS_VOICES[selected_tts_label]
            new_auds = []
            with st.spinner("Generating neural voiceover..."):
                for idx, sc in enumerate(st.session_state.scenes):
                    txt = sc.get("narration_kn", "") if "Kannada" in ai_lang_choice else sc.get("narration_en", "")
                    if not txt.strip():
                        txt = sc.get("narration_en", f"Scene {idx + 1}")
                    mp3_out = os.path.join("reels_audio", f"tts_{idx}_{int(time.time())}.mp3")
                    run_async(edge_tts.Communicate(txt, voice_id).save(mp3_out))
                    new_auds.append(mp3_out)
            st.session_state.scene_audios = new_auds
            st.success("Generated AI voiceover tracks!")

        for idx, ap in enumerate(st.session_state.scene_audios):
            if ap and os.path.exists(ap):
                st.caption(f"Scene {idx + 1} Voice Preview:")
                st.audio(ap)

    st.divider()
    b1, b2 = st.columns(2)
    with b1:
        bgm_up = st.file_uploader("Optional Background Music (MP3 / WAV)", type=["mp3", "wav", "m4a"])
        if bgm_up is not None:
            bp = os.path.join("reels_audio", f"bgm_{int(time.time())}.mp3")
            with open(bp, "wb") as f:
                f.write(bgm_up.getbuffer())
            st.session_state.bgm_path = bp
            st.success("Background music loaded!")
    with b2:
        st.session_state.voice_volume = st.slider("Voice Volume", 0.5, 1.8, st.session_state.voice_volume, 0.05)
        st.session_state.bgm_volume = st.slider("Background Music Volume", 0.0, 0.45, st.session_state.bgm_volume, 0.02)

# ==============================================================================
# TAB 5: BILINGUAL SUBTITLES & FINAL MP4 EXPORT
# ==============================================================================
with tab5:
    st.subheader("5. Subtitles (Kannada / English / Dual) & Export Final MP4")
    _sync_media_lists(len(st.session_state.scenes), default_dur=4.5)
    s1, s2, s3 = st.columns(3)
    with s1:
        st.session_state.sub_mode = st.selectbox(
            "Subtitle Language Mode",
            SUBTITLE_MODES,
            index=SUBTITLE_MODES.index(st.session_state.sub_mode),
        )
    with s2:
        st.session_state.sub_pos = st.selectbox(
            "Subtitle Position",
            SUBTITLE_POSITIONS,
            index=SUBTITLE_POSITIONS.index(st.session_state.sub_pos),
        )
    with s3:
        st.session_state.sub_scale = st.slider("Subtitle Font Size", 0.65, 1.35, st.session_state.sub_scale, 0.05)

    h1, h2, h3 = st.columns([1.2, 2, 1.8])
    with h1:
        st.session_state.hook_banner_enabled = st.checkbox("Top Viral Hook Banner", value=st.session_state.hook_banner_enabled)
    with h2:
        st.session_state.hook_banner_text = st.text_input("Top Banner Text", value=st.session_state.hook_banner_text)
    with h3:
        st.session_state.hook_highlight_words = st.text_input("Yellow Highlight Words", value=st.session_state.hook_highlight_words)

    if st.button("🚀 Render Final Reel / Short MP4", type="primary", use_container_width=True):
        valid_pairs = [
            (i, p) for i, p in enumerate(st.session_state.scene_videos)
            if p and os.path.exists(p)
        ]
        if not valid_pairs:
            st.error("Please generate your scene visuals in Tab 3 first.")
        else:
            os.makedirs("final_reels", exist_ok=True)
            out_final = os.path.join("final_reels", f"Viral_Reel_{int(time.time())}.mp4")
            clips, handles = [], []
            try:
                with st.spinner("Assembling video, voice dubbing, Kannada & English subtitles, and music..."):
                    for idx, vp in valid_pairs:
                        vc = VideoFileClip(vp)
                        handles.append(vc)
                        sc = st.session_state.scenes[idx] if idx < len(st.session_state.scenes) else {}
                        aud_p = st.session_state.scene_audios[idx] if idx < len(st.session_state.scene_audios) else ""
                        sc_dur = float(st.session_state.scene_durations[idx]) if idx < len(st.session_state.scene_durations) else float(vc.duration or 4.0)

                        vo_clip = None
                        target_dur = max(1.0, float(vc.duration or sc_dur), sc_dur)
                        if aud_p and os.path.exists(aud_p):
                            vo_raw = AudioFileClip(aud_p)
                            handles.append(vo_raw)
                            vo_clip = vo_raw.volumex(st.session_state.voice_volume)
                            target_dur = max(target_dur, float(vo_clip.duration or 0.0) + 0.3)

                        cur_d = max(0.2, float(vc.duration or 4.0))
                        if target_dur <= cur_d:
                            vc_fit = vc.subclip(0, target_dur)
                        else:
                            reps = int(math.ceil(target_dur / cur_d))
                            vc_fit = concatenate_videoclips([vc] * reps).subclip(0, target_dur)
                        handles.append(vc_fit)

                        en_txt = sc.get("narration_en", "")
                        kn_txt = sc.get("narration_kn", "")

                        def overlay_frame(gf, t, e_s=en_txt, k_s=kn_txt):
                            pil = Image.fromarray(gf(t))
                            out_pil = burn_hook_and_subtitles(
                                frame_pil=pil,
                                en_text=e_s,
                                kn_text=k_s,
                                sub_mode=st.session_state.sub_mode,
                                sub_pos=st.session_state.sub_pos,
                                sub_scale=st.session_state.sub_scale,
                                hook_enabled=st.session_state.hook_banner_enabled,
                                hook_text=st.session_state.hook_banner_text,
                                hook_highlights=st.session_state.hook_highlight_words,
                            )
                            return np.asarray(out_pil, dtype=np.uint8)

                        final_sc = vc_fit.fl(overlay_frame)
                        if vo_clip is not None:
                            final_sc = final_sc.set_audio(vo_clip)
                        clips.append(final_sc)

                    merged = concatenate_videoclips(clips, method="compose")
                    handles.append(merged)

                    if st.session_state.bgm_path and os.path.exists(st.session_state.bgm_path):
                        bgm_raw = AudioFileClip(st.session_state.bgm_path)
                        handles.append(bgm_raw)
                        tot_d = float(merged.duration or 4.0)
                        b_cur = max(0.2, float(bgm_raw.duration or 4.0))
                        if tot_d <= b_cur:
                            bgm_fit = bgm_raw.subclip(0, tot_d)
                        else:
                            b_reps = int(math.ceil(tot_d / b_cur))
                            bgm_fit = concatenate_audioclips([bgm_raw] * b_reps).subclip(0, tot_d)
                        bgm_fit = bgm_fit.volumex(st.session_state.bgm_volume)
                        if merged.audio is not None:
                            merged = merged.set_audio(CompositeAudioClip([merged.audio, bgm_fit]))
                        else:
                            merged = merged.set_audio(bgm_fit)

                    merged.write_videofile(
                        out_final,
                        fps=FPS,
                        codec="libx264",
                        audio_codec="aac",
                        ffmpeg_params=["-crf", "19", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
                        logger=None,
                    )

                st.success("Your Reel / Short is ready to download and upload!")
                st.video(out_final)
                with open(out_final, "rb") as f:
                    st.download_button(
                        "⬇️ Download Final Reel MP4",
                        data=f.read(),
                        file_name=os.path.basename(out_final),
                        mime="video/mp4",
                        use_container_width=True,
                    )
            finally:
                for h in handles:
                    try:
                        h.close()
                    except Exception:
                        pass
                gc.collect()
