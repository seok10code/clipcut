import os
import json
import subprocess
import whisper
from openai import OpenAI
from dotenv import load_dotenv
from silero_vad import load_silero_vad, read_audio, get_speech_timestamps

INPUT_DIR = "input"
OUTPUT_DIR = "output"

load_dotenv()
client = OpenAI()
vad_model = load_silero_vad()


def correct_segments_with_gpt(segments):
    subtitle_text = ""

    for idx, seg in enumerate(segments):
        subtitle_text += f"{idx}. {seg['text'].strip()}\n"

    prompt = f"""
다음은 Whisper STT로 추출한 한국어 자막이다.

자막:
{subtitle_text}

작업:
너는 한국어 STT 후처리 전문 교정기다.
사람이 실제로 말한 내용을 최대한 보존하면서 STT 오인식만 수정하라.

추가 정보:
- 자주 등장하는 사람 이름: 김석원
- STT 결과에서 비슷한 발음의 단어가 등장할 경우 문맥에 따라 김석원, 석원, 석원이로 교정할 수 있다.
- 단, 충분한 근거가 없으면 고유명사를 추측하여 수정하지 마라.

교정 규칙:
- 띄어쓰기와 맞춤법은 자연스럽게 수정하라.
- 문맥상 명백한 STT 오인식은 수정하라.
- 일반적으로 사용되는 단어가 명확하면 수정하라.
- 조사, 어미, 띄어쓰기, 맞춤법 오류는 적극적으로 수정하라.
- 깨진 문자(�)가 포함된 단어는 STT 오류로 간주하고 제거하거나 자연스럽게 복원하라.
- 의미 없는 반복 문자, 인식 실패 문자열, 잡음은 제거하라.
- 문맥과 무관한 단독 영문 단어, 의미 없는 외국어 조각, 배경음성, 노래 가사 조각, 잡음으로 판단되는 내용은 제거하라.
- 문맥상 실제 발화가 아닌 시스템 메시지, 로그 메시지, 파일 생성 메시지, 디버그 출력은 제거하라.
- 고유명사는 문맥상 명백한 오인식일 경우에만 수정하라.
- 문맥상 실제 사람이 말했을 가능성이 높은 내용은 최대한 유지하라.

제한 사항:
- 문장을 새로 만들지 마라.
- 원문에 없는 내용을 추가하지 마라.
- 의미를 추측하여 내용을 바꾸지 마라.
- 문장 구조를 바꾸지 마라.
- 구어체를 문어체로 바꾸지 마라.
- 정상 문장은 그대로 유지하라.
- 수정에 대한 충분한 근거가 없으면 원문을 유지하라.
- index 번호와 개수는 반드시 유지하라.
- JSON 배열만 출력하라.
- 설명, 주석, 코드블록, markdown은 출력하지 마라.
- 첫 글자는 '[' 여야 하며 마지막 글자는 ']' 여야 한다.

출력 예시:
[
  {{"index": 0, "text": "수정된 문장"}},
  {{"index": 1, "text": "수정된 문장"}}
]
"""

    response = client.responses.create(
        model="gpt-4o-mini",
        input=prompt
    )

    output_text = response.output_text.strip()

    try:
        corrected_items = json.loads(output_text)
    except json.JSONDecodeError:
        print("\nGPT JSON 파싱 실패. 원본 자막 사용.")
        print(output_text)
        return segments

    corrected_map = {
        item["index"]: item["text"]
        for item in corrected_items
        if "index" in item and "text" in item
    }

    for idx, seg in enumerate(segments):
        if idx in corrected_map:
            seg["text"] = corrected_map[idx]

    return segments


def normalize_video(input_video_path, output_video_path):
    command = [
        "ffmpeg",
        "-y",
        "-i", input_video_path,
        "-map", "0:v:0",
        "-map", "0:a:0",
        "-r", "30",
        "-fps_mode", "cfr",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-ar", "48000",
        "-ac", "2",
        output_video_path
    ]
    subprocess.run(command, check=True)


def extract_audio(video_path, audio_path):
    command = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-af", "afftdn",
        "-acodec", "pcm_s16le",
        audio_path
    ]
    subprocess.run(command, check=True)


def detect_speech_chunks(audio_path):
    wav = read_audio(audio_path, sampling_rate=16000)

    return get_speech_timestamps(
        wav,
        vad_model,
        sampling_rate=16000,
        return_seconds=True,
        threshold=0.35,
        min_speech_duration_ms=150,
        min_silence_duration_ms=800,
        speech_pad_ms=700
    )


def cut_audio_chunk(audio_path, chunk_path, start, end):
    command = [
        "ffmpeg",
        "-y",
        "-i", audio_path,
        "-ss", str(start),
        "-to", str(end),
        "-ac", "1",
        "-ar", "16000",
        "-acodec", "pcm_s16le",
        chunk_path
    ]
    subprocess.run(command, check=True)


def transcribe_audio_chunk(chunk_path, model, offset):
    result = model.transcribe(
        chunk_path,
        language="ko",
        fp16=False,
        verbose=False,
        condition_on_previous_text=False,
        word_timestamps=True
    )

    segments = []

    for seg in result["segments"]:
        text = seg["text"].strip()

        if not text:
            continue

        start = seg["start"] + offset
        end = seg["end"] + offset

        if end <= start:
            continue

        segments.append({
            "start": start,
            "end": end,
            "text": text
        })

    return segments


def transcribe_audio(audio_path, model, work_dir):
    print("\nVAD 음성 구간 탐지 중...")
    speech_chunks = detect_speech_chunks(audio_path)

    all_segments = []

    chunk_dir = os.path.join(work_dir, "chunks")
    os.makedirs(chunk_dir, exist_ok=True)

    for idx, chunk in enumerate(speech_chunks):
        start = chunk["start"]
        end = chunk["end"]

        chunk_path = os.path.join(chunk_dir, f"chunk_{idx:04}.wav")

        print(f"\n청크 추출 중: {start:.2f}s ~ {end:.2f}s")
        cut_audio_chunk(audio_path, chunk_path, start, end)

        print("Whisper STT 중...")
        chunk_segments = transcribe_audio_chunk(
            chunk_path,
            model,
            offset=start
        )

        for seg in chunk_segments:
            print(f"[{seg['start']:.3f} --> {seg['end']:.3f}] {seg['text']}")

        all_segments.extend(chunk_segments)

    all_segments = sorted(all_segments, key=lambda x: x["start"])

    print("\nGPT 문맥 기반 자막 교정 중...")
    all_segments = correct_segments_with_gpt(all_segments)

    full_text = " ".join(
        seg["text"].strip()
        for seg in all_segments
        if seg["text"].strip()
    )

    return {
        "segments": all_segments,
        "text": full_text
    }


def seconds_to_srt_time(seconds):
    seconds = max(0, seconds)

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))

    if millis == 1000:
        secs += 1
        millis = 0

    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def create_srt(result, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        srt_index = 1

        for seg in result["segments"]:
            text = seg["text"].strip()

            if not text:
                continue

            if seg["end"] <= seg["start"]:
                continue

            start = seconds_to_srt_time(seg["start"])
            end = seconds_to_srt_time(seg["end"])

            f.write(f"{srt_index}\n")
            f.write(f"{start} --> {end}\n")
            f.write(f"{text}\n\n")

            srt_index += 1


def get_video_files(folder):
    files = []

    for f in os.listdir(folder):
        if f.lower().endswith((".mp4", ".mov")):
            files.append(os.path.join(folder, f))

    return sorted(files)


def build_output_paths(video_path):
    base_name = os.path.splitext(os.path.basename(video_path))[0]

    output_dir = os.path.join(OUTPUT_DIR, base_name)
    os.makedirs(output_dir, exist_ok=True)

    return {
        "dir": output_dir,
        "normalized": os.path.join(output_dir, "normalized.mp4"),
        "audio": os.path.join(output_dir, "audio.wav"),
        "srt": os.path.join(output_dir, "subtitles.srt")
    }


def process_video(video_path, model):
    paths = build_output_paths(video_path)

    if os.path.exists(paths["srt"]):
        print(f"\n이미 SRT가 생성된 영상이라 건너뜀: {paths['srt']}")
        return

    print("\n==============================")
    print("[처리 시작]")
    print(video_path)
    print("==============================")

    if not os.path.exists(paths["normalized"]):
        print("\n원본 영상 표준화 중...")
        normalize_video(video_path, paths["normalized"])
    else:
        print("\n표준화 영상이 이미 있어서 건너뜀")

    if not os.path.exists(paths["audio"]):
        print("\n오디오 추출 + denoise 중...")
        extract_audio(paths["normalized"], paths["audio"])
    else:
        print("\n오디오 파일이 이미 있어서 건너뜀")

    print("\n텍스트 추출 중...")
    result = transcribe_audio(
        paths["audio"],
        model,
        paths["dir"]
    )

    print("\n[교정된 텍스트]")
    print(result["text"])

    print("\nSRT 자막 파일 생성 중...")
    create_srt(result, paths["srt"])

    print("\n완료")
    print(f"영상 파일: {paths['normalized']}")
    print(f"자막 파일: {paths['srt']}")
    print("\nCapCut 같은 앱에서 영상 파일을 먼저 넣고, SRT 자막 파일을 가져오면 됨.")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    video_files = get_video_files(INPUT_DIR)

    if not video_files:
        print("영상 파일이 없습니다.")
        return

    print("\n[영상 리스트]")
    for v in video_files:
        print(v)

    print("\nWhisper large-v3 모델 로딩 중...")
    model = whisper.load_model("large-v3")

    for video_path in video_files:
        process_video(video_path, model)


if __name__ == "__main__":
    main()