import io
import os
import time
import sys
import numpy as np
from queue import Queue, Empty
from threading import Thread
from flask import request, render_template, Response, Blueprint

import sounddevice as sd
import soundfile as sf
import resampy
import whisper


from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from torch import tensor

from main import main_bp

# ========== 配置 ==========
os.environ["OPENAI_API_KEY"] = "sk-3ef89ec2faf1458d98c3e40c16620901"
os.environ["OPENAI_BASE_URL"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# ========== 全局变量 ==========
fullText = ""
course = ""

# 音频参数
device_info = sd.query_devices(None, 'input')
samplerate = int(device_info['default_samplerate'])  # 可能是 44100, 48000 等
channels = 1
subtype = 'PCM_16'

print(f"设备采样率: {samplerate} Hz")

# 加载 Whisper 模型（首次运行会下载 small 模型 ~400MB）
print("正在加载 Whisper 模型...")
transModel = whisper.load_model("small")
print("Whisper 模型加载完成！")

# 队列
audio_queue = Queue()  # 音频数据
result_queue = Queue()  # ASR 结果
llm_token_queue = Queue()  # LLM 流式输出


# ========== 回调函数 ==========
def callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    audio_queue.put(indata.copy())


# ========== 本地 ASR（Whisper） ==========
# def audio_to_text(pcm_bytes: bytes) -> str:
#     try:
#         # 转为 float32 [-1, 1]
#         audio_data = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
#
#         # 重采样到 16000 Hz（Whisper 要求）
#         if samplerate != 16000:
#             audio_16k = resampy.resample(audio_data, samplerate, 16000)
#         else:
#             audio_16k = audio_data
#
#         # 转写（强制中文）
#         result = transModel.transcribe(
#             audio_16k,
#             fp16=False,  # CPU 不支持 fp16
#             language="zh",  # 中文
#             verbose=False  # 关闭日志
#         )
#         return result["text"].strip()
#     except Exception as e:
#         print("Whisper 转写错误:", e)
#         return ""

def audio_to_text(audio_16k: np.ndarray) -> str:
    try:
        # 转写（强制中文）
        result = transModel.transcribe(
            audio_16k,
            fp16=False,
            language="zh",
            temperature=0,
            beam_size=5,
            best_of=5,
            verbose=False
        )
        return result["text"].strip()
    except Exception as e:
        print("Whisper 转写错误:", e)
        return ""


import torch
import torchaudio
from silero_vad import get_speech_timestamps, collect_chunks


# speech_timestamps = get_speech_timestamps(
#     tensor, vad_model, sampling_rate=16000,
#     min_silence_duration_ms=400,  # 默认是 100ms，改大避免截断
#     threshold=0.3                  # 默认 0.5，调低更宽松
# )



# 加载 VAD 模型（只需要一次）
vad_model, utils = torch.hub.load(
    repo_or_dir='snakers4/silero-vad',
    model='silero_vad',
    force_reload=False  # 改为 True 可以强制重新下载
)
(get_speech_timestamps, _, read_audio, _, collect_chunks) = utils


def vad_filter(audio_16k: np.ndarray):
    """
    输入: numpy float32, 16kHz, 单声道
    输出: 有效语音片段 or None
    """
    # 转成 tensor
    tensor = torch.tensor(audio_16k, dtype=torch.float32)

    # 运行 VAD
    speech_timestamps = get_speech_timestamps(tensor, vad_model, sampling_rate=16000)

    if not speech_timestamps:
        return None

    # 只保留语音部分
    speech_audio = collect_chunks(speech_timestamps, tensor)
    return speech_audio.numpy()



# ========== Blueprint ==========
# main_bp = Blueprint('main', __name__, url_prefix='/main')


@main_bp.route('/index')
def index():
    return render_template('main.html')


@main_bp.route('/start', methods=['POST'])
def start():
    global course, fullText
    data = request.get_json()
    course = data.get('course', '课程')
    filename = data.get('fileName', 'recording')
    path = data.get('path', './recordings')

    fullText = ""  # 重置

    if not filename.endswith('.wav'):
        filename += '.wav'
    folder = os.path.abspath(path)
    os.makedirs(folder, exist_ok=True)
    file_path = os.path.join(folder, filename)

    if os.path.exists(file_path):
        base, ext = os.path.splitext(filename)
        ts = int(time.time())
        filename = f"{base}_{ts}{ext}"
        file_path = os.path.join(folder, filename)

    def record_and_transcribe():
        global fullText
        buffer_chunks = []
        accumulated_frames = 0
        window_seconds = 4.0  # 窗口长度
        step_seconds = 1.0  # 滑动步长
        frames_per_step = int(samplerate * step_seconds)
        frames_per_window = int(samplerate * window_seconds)

        try:
            with sf.SoundFile(file_path, mode='w', samplerate=samplerate, channels=channels, subtype=subtype) as f:
                with sd.InputStream(samplerate=samplerate, channels=channels, callback=callback):
                    while True:
                        indata = audio_queue.get()
                        if indata is None:
                            break

                        f.write(indata)
                        buffer_chunks.append(indata)
                        accumulated_frames += indata.shape[0]

                        # 每 step_seconds 触发一次识别
                        if accumulated_frames >= frames_per_step:
                            audio_chunk = np.concatenate(buffer_chunks, axis=0)
                            # 只保留最近 window_seconds
                            if audio_chunk.shape[0] > frames_per_window:
                                audio_chunk = audio_chunk[-frames_per_window:]
                            buffer_chunks = [audio_chunk]
                            accumulated_frames = 0

                            # 转为 float32
                            audio_data = audio_chunk.flatten().astype(np.float32)
                            # audio_data = audio_data / np.max(np.abs(audio_data) + 1e-9)

                            # 重采样到 16k
                            if samplerate != 16000:
                                audio_16k = resampy.resample(audio_data, samplerate, 16000)
                            else:
                                audio_16k = audio_data

                            # 先跑 VAD
                            audio_voiced = vad_filter(audio_16k)
                            if audio_voiced is None:
                                continue

                            text = audio_to_text(audio_voiced)
                            if text:
                                fullText += text
                                print("识别结果:", text)
                                result_queue.put(text)
        except Exception as e:
            print("录音线程异常:", e)
            result_queue.put(None)

    Thread(target=record_and_transcribe, daemon=True).start()
    return {"status": "ok"}


@main_bp.route('/end', methods=['POST'])
def end():
    audio_queue.put(None)
    result_queue.put(None)
    return {"status": "ended"}


@main_bp.route('/stream')
def stream():
    def generate():
        while True:
            try:
                text = result_queue.get(timeout=30)
                if text is None:
                    break
                yield f"data: {text}\n\n"
            except Empty:
                break

    return Response(generate(), mimetype="text/event-stream")


# ========== LLM 流式总结 ==========
class StreamingHandler(BaseCallbackHandler):
    def __init__(self, q):
        self.q = q

    def on_llm_new_token(self, token, **kwargs):
        self.q.put(token)


@main_bp.route('/summary')
def summary():  # 改为 GET，方便 EventSource
    global fullText, course

    if not fullText.strip():
        return Response("data: [提示] 请先录音再总结。\n\n", mimetype="text/event-stream")

    model = ChatOpenAI(
        model="qwen3-max",
        temperature=0.7,
        streaming=True,
        callbacks=[StreamingHandler(llm_token_queue)]
    )

    prompt = ChatPromptTemplate.from_template(
        "你是一位非常优秀的{课程}学生，擅长整理笔记。请根据以下课堂录音内容，整理一份结构清晰、重点突出的课堂笔记：\n\n{课堂录音}"
    )

    def generate():
        try:
            chain = prompt.partial(课程=course) | model | StrOutputParser()
            for chunk in chain.stream({"课堂录音": fullText}):
                llm_token_queue.put(chunk)
        except Exception as e:
            llm_token_queue.put(f"[错误] {str(e)}")
        finally:
            llm_token_queue.put(None)

    Thread(target=generate, daemon=True).start()

    def event_stream():
        while True:
            try:
                token = llm_token_queue.get(timeout=30)
                if token is None:
                    break
                yield f"data: {token}\n\n"
            except Empty:
                break

    return Response(event_stream(), mimetype="text/event-stream")