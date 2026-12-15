# ja-zh-live-translator

Real-time Japanese ⇄ Chinese live subtitle translator you self-host.
Built for following Japanese meetings and site conversations from a phone:
open the page, tap record, and read the Chinese subtitles as people speak.

日中双向实时字幕翻译，自己部署、自己掌控。最初是为在日本开会、跑现场时
用手机看中文字幕而写的：打开网页、点收音，对方说话的同时出中文。

## How it works / 工作方式

Two independent chains run side by side, each backing up the other:

1. **Segmented chain** — Silero VAD cuts speech into sentences in the browser
   stream; each segment goes to cloud ASR in order
   **Alibaba Bailian `qwen3-asr-flash` → Azure Speech → local Cohere Transcribe 2**
   (runs as a subprocess in its own venv; ~4x real-time on a GTX 1660 Ti), then text translation via DeepL with fallbacks.
   Finalized sentences are de-duplicated so engine failover never replays a line.
2. **Gemini chain** — optional Gemini Live Translate streaming session with
   automatic reconnect (rate-limit and drop recovery) until you stop recording.

两条链并行、互为备份：一条是 VAD 分段后依次走百炼 → Azure → 本地 Cohere Transcribe 2
识别、DeepL 翻译，定版句去重防引擎切换时重复出句；另一条是 Gemini
Live Translate 流式会话，断线/限速自动重连。

Extras: push-to-talk mode with auto read-aloud, per-sentence TTS playback,
access-code rooms with isolated history (SQLite), a guest code with daily
quotas, and extra codes so family members each get their own room.

另有：按住说话模式（松手自动朗读）、逐句朗读、访问码房间与历史隔离、
带每日限额的访客码、家人一人一码的额外访问码。

## Requirements / 需要什么

- Python 3.11+
- API keys you bring yourself (any subset works; more keys = more fallbacks):
  - Alibaba Cloud Bailian (DashScope) — primary ASR, pay-as-you-go
  - Microsoft Azure Speech — backup ASR + TTS, free tier 5 h/month
  - DeepL — text translation, free tier available
  - Google Gemini — optional live-translate chain.
    Note: on Gemini's free tier, Google may use your content to improve its
    products. Use a paid key if that matters to you.
- Optional NVIDIA GPU (6 GB VRAM is enough) for the local Cohere fallback:
  create a venv with `torch` (CUDA build) + `transformers>=5.27`, download
  `CohereLabs/cohere-transcribe-2.0` from Hugging Face, and point
  `COHERE_PYTHON` / `COHERE_MODEL_DIR` in `.env` at them.
  Without it, the server simply runs cloud-only.

## Quick start / 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in your keys and set ACCESS_CODE
# download the Silero VAD model next to server.py:
curl -L -o silero_vad.onnx https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
python server.py
```

Open `http://localhost:8760`, enter your access code, allow microphone
access, and start talking. Microphone capture requires HTTPS or localhost,
so for phone use put it behind Tailscale or your own HTTPS reverse proxy.

打开 `http://localhost:8760`，输入访问码、允许麦克风即可。手机上用需要
HTTPS（浏览器限制），推荐走 Tailscale 或自备 HTTPS 反向代理。

## Security notes / 安全提示

- The access code is a shared secret, not strong authentication.
  Do not expose this server directly to the public internet;
  use Tailscale, a VPN, or an HTTPS reverse proxy with its own auth.
- Never commit your `.env`. It is already in `.gitignore`.
- You are transcribing other people's speech: make sure you have their
  consent and follow your local recording laws.

访问码只是共享口令，不是强认证，不要把服务直接暴露到公网；`.env`
切勿提交到仓库；转写他人对话前请征得同意并遵守当地录音法规。

## License / 许可证

MIT. The Silero VAD model you download separately is from the Silero VAD project (MIT).
Cloud services above are subject to their own terms and pricing;
this project is not affiliated with Alibaba, Microsoft, DeepL, or Google.

个人项目，随缘维护。Personal project, maintained as time allows.
