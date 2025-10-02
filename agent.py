import os
import time
import re
import pyttsx3

from moviepy.editor import (
    ImageClip, AudioFileClip, VideoFileClip,
    CompositeVideoClip, TextClip
)
from google.adk.agents import Agent, Tool

# -----------------------
# Setup
# -----------------------
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def _unique_name(prefix, ext):
    return os.path.join(OUTPUT_DIR, f"{prefix}_{int(time.time())}.{ext}")

# -----------------------
# Tool 1: Text -> Voice
# -----------------------
def text_to_voice_func(text: str) -> str:
    """Convert text to speech and return audio path"""
    path = _unique_name("voice", "mp3")
    engine = pyttsx3.init()
    engine.save_to_file(text, path)
    engine.runAndWait()
    return path

text_to_voice = Tool(
    name="text_to_voice",
    description="Converts text to speech (returns mp3 path).",
    func=text_to_voice_func,
)

# -----------------------
# Tool 2: Image + Audio -> Video
# -----------------------
def image_to_video_func(image_path: str, audio_path: str, max_duration: int = 60) -> str:
    """Combine image + audio into a short video"""
    audio = AudioFileClip(audio_path)
    dur = min(audio.duration, max_duration)

    clip = ImageClip(image_path).set_duration(dur).set_audio(audio)
    clip = clip.set_fps(24)

    out_path = _unique_name("video", "mp4")
    clip.write_videofile(out_path, codec="libx264", audio_codec="aac")
    return out_path

image_to_video = Tool(
    name="image_to_video",
    description="Combine image + audio into a video (mp4).",
    func=image_to_video_func,
)

# -----------------------
# Tool 3: Full pipeline (Text -> Voice -> Video -> Subtitles)
# -----------------------
def generate_video_from_prompt_func(prompt: str, image_path: str, max_duration: int = 60) -> str:
    """Pipeline: Text -> Voice -> Video -> Add subtitles"""
    audio_path = text_to_voice_func(prompt)
    video_path = image_to_video_func(image_path, audio_path, max_duration=max_duration)

    video = VideoFileClip(video_path)

    # Split prompt into sentences for subtitles
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', prompt) if s.strip()]
    if not sentences:
        sentences = [prompt]

    seg_dur = max(0.5, video.duration / len(sentences))
    subs = []
    for i, sent in enumerate(sentences):
        start = i * seg_dur
        txt = (TextClip(sent, fontsize=28, color="white", bg_color="black", method="caption", size=(video.w, 60))
               .set_position(("center", "bottom"))
               .set_start(start)
               .set_duration(min(seg_dur, video.duration - start)))
        subs.append(txt)

    final = CompositeVideoClip([video, *subs])
    out_path = _unique_name("final", "mp4")
    final.write_videofile(out_path, fps=24, codec="libx264", audio_codec="aac")
    return out_path

generate_video_from_prompt = Tool(
    name="generate_video_from_prompt",
    description="Takes user text + image, outputs a video with subtitles (mp4).",
    func=generate_video_from_prompt_func,
)

# -----------------------
# Root Agent (Generic)
# -----------------------
root_agent = Agent(
    name="media_creator_agent",
    model="gemini-2.0-flash",
    description="Agent that creates videos from user queries by combining text, voice, image, and subtitles.",
    instruction=(
        "Based on the user query, use generate_video_from_prompt(prompt, image_path). "
        "Always ensure subtitles are aligned with the spoken audio."
    ),
    tools=[text_to_voice, image_to_video, generate_video_from_prompt],
)

# -----------------------
# Run (Example Test)
# -----------------------
if __name__ == "__main__":
    user_prompt = input("Enter the text for video: ")
    user_image = input("Enter path to your image: ")

    result = root_agent.run(
        f"Generate video with this text: {user_prompt}",
        image_path=user_image
    )
    print("✅ Video generated:", result)
