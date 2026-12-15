# Cohere Transcribe 2 本地识别 worker（2026-12-15 起作本地兜底首选，Whisper large-v3 退为下一级）
# 由 server.py 以独立 venv 的 Python 拉起（torch/transformers 不进翻译器系统 Python，避免污染依赖）。
# 协议：stdin 每行一个 JSON {"pcm_b64": "<16kHz 单声道 int16 PCM 的 base64>", "lang": "ja"|"zh"}
#       stdout 每行一个 JSON {"text": "..."} 或 {"error": "..."}；模型加载完先输出 {"ready": true}
# 环境变量：COHERE_MODEL_DIR 模型目录（默认 C:\dev\cohere-asr-test\model）
import base64
import tempfile
import json
import os
import sys
import wave

sys.stdout.reconfigure(encoding="utf-8")
sys.stdin.reconfigure(encoding="utf-8")

MODEL_DIR = os.environ.get("COHERE_MODEL_DIR", r"C:\dev\cohere-asr-test\model")


def main():
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    # use_kernels=False：Windows 无 triton，transformers 的 liger-kernels 加速用不了，必须关
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_DIR, dtype=torch.float16, device_map="cuda", use_kernels=False
    )
    print(json.dumps({"ready": True}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            pcm = base64.b64decode(req["pcm_b64"])
            lang = req.get("lang") or "ja"
            # apply_transcription_request 只收文件路径/音频数组，不收 BytesIO（2026-12-15 实测），落临时 WAV
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = tf.name
            try:
                with wave.open(tmp_path, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(16000)
                    w.writeframes(pcm)
                inputs = processor.apply_transcription_request(tmp_path, language=lang).to(
                    model.device, dtype=model.dtype
                )
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            with torch.no_grad():
                outputs = model.generate(**inputs)
            text = processor.decode(
                outputs, skip_special_tokens=True,
                audio_chunk_index=inputs["audio_chunk_index"],
            )[0]
            print(json.dumps({"text": text}, ensure_ascii=False), flush=True)
        except Exception as e:
            print(json.dumps({"error": repr(e)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
