# 双向对话翻译器 — 后端（生活场景版）
# 功能：打字翻译（中→日 / 日→中，DeepL 主力 → 本地 Qwen 兜底）+ 历史会话（SQLite，每日自动备份）
#       + 识别（对方收音与我方按住说话同一条链）：百炼分段（云端主）→ Azure → 本地 Cohere Transcribe 2（家里显卡兜底）→ 百炼流式
#       2026-12-08 用户定：云端识别为主（准确率优先），本地只作兜底；本地由 Qwen3-ASR-1.7B 换成 Whisper large-v3；2026-12-15 实测 Cohere Transcribe 2 快约 2.6 倍、准确率接近，用户定本地全换 Cohere
#       + Azure 神经网络朗读 /api/tts（ja-JP-NanamiNeural）
#       + 访问码鉴权 + 多手机房间同步（/ws/room）
# 术语表已按用户决定停用（glossary.txt 文件保留在磁盘，不再加载）；百炼仅剩识别兜底在用
# 运行：python server.py  →  浏览器打开 http://localhost:8760
# 依赖：fastapi、uvicorn、requests、websockets、azure-cognitiveservices-speech
import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import requests
import websockets
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response
from xml.sax.saxutils import escape as xml_escape
from pydantic import BaseModel

BASE = Path(__file__).parent

# ---------- 日志落盘 ----------
# 任务计划程序在后台跑时不保存控制台输出，出问题时看不到 [ASR]/[MT]/[TTS] 是哪层挂了；
# 另外后台或重定向时 Windows 控制台编码是 cp936，打印日文可能抛 UnicodeEncodeError。
# 所以 print 和 uvicorn 的输出一律按 UTF-8 写进 logs/server_YYYYMMDD.log（带时间戳，只留 14 天），有控制台时同时显示。
import sys
LOG_DIR = BASE / "logs"

class _DailyLog:
    def __init__(self, console):
        self.console = console
        self.day = ""
        self.f = None
        self.bol = True  # 当前是否在行首（行首补时间戳）
        self.lock = threading.Lock()

    def _roll(self):
        day = datetime.now().strftime("%Y%m%d")
        if day != self.day:
            if self.f:
                self.f.close()
            LOG_DIR.mkdir(exist_ok=True)
            self.f = open(LOG_DIR / f"server_{day}.log", "a", encoding="utf-8", buffering=1)
            self.day = day
            for old in sorted(LOG_DIR.glob("server_*.log"))[:-14]:
                try:
                    old.unlink()
                except Exception:
                    pass

    def write(self, s):
        with self.lock:
            try:
                self._roll()
                out = []
                for part in s.splitlines(keepends=True):
                    if self.bol:
                        out.append(datetime.now().strftime("%H:%M:%S "))
                    out.append(part)
                    self.bol = part.endswith("\n")
                self.f.write("".join(out))
            except Exception:
                pass
            if self.console:
                try:
                    self.console.write(s)
                except Exception:
                    pass
        return len(s)

    def flush(self):
        try:
            if self.f:
                self.f.flush()
            if self.console:
                self.console.flush()
        except Exception:
            pass

    def isatty(self):
        return False

_console = sys.__stdout__
if _console is not None:
    try:
        _console.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
sys.stdout = sys.stderr = _DailyLog(_console)

# ---------- 配置 ----------
def load_env():
    env = {}
    p = BASE / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env

ENV = load_env()
API_KEY = ENV.get("DASHSCOPE_API_KEY", "")
MT_URL = "https://ws-ubkk2iu7h7w49twd.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions"  # 名字是历史遗留：现仅供百炼分段识别（qwen3-asr-flash 走 chat 接口）使用，翻译早已不走百炼
OLLAMA_MODEL = "qwen3.6:35b-a3b"  # 本地兜底翻译用（Ollama）
AZURE_KEY = ENV.get("AZURE_SPEECH_KEY", "")
AZURE_REGION = ENV.get("AZURE_SPEECH_REGION", "japaneast")
DEEPL_KEY = ENV.get("DEEPL_API_KEY", "")
GEMINI_API_KEY = ENV.get("GEMINI_API_KEY", "")  # Gemini Live Translate（实时语音翻译主链路，2026-12-10 加）：未填时该链路不可用，只走现有链路
GEMINI_WS_URL = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
GEMINI_MODEL = "models/gemini-4-live-translate"
GEMINI_STATE = {"skip_until": 0.0, "fails": 0}  # 429 熔断：免费档限速 20,000 token/分钟；429 后冷却 60 秒，期间不再重连
GEMINI_SESSION_RESTART_AFTER = 60  # 秒：Gemini Live 会话定期重启间隔——墙攒几分钟会越变越慢、越容易丢，约一分钟一切
PREVIEW_ENABLED = False  # 实时原文预览开关（2026-12-12 用户定：关）。预览用流式模型先出暂定日文、定版再换一次，同一句认两次、准头还不一样；关掉后原链路只出定版。想恢复把 False 改回 True。
ACCESS_CODE = ENV.get("ACCESS_CODE", "")  # .env 里设置后，所有接口都要带访问码
GUEST_CODE = ENV.get("GUEST_CODE", "")  # 可选：访客码。房间/历史与主码隔离，每日翻译有上限
EXTRA_CODES = [c.strip() for c in ENV.get("EXTRA_CODES", "").split(",") if c.strip()]  # 可选：额外访问码（逗号分隔）。每个码派生一个独立房间，无每日上限（家人一人一码用）
LOCAL_ASR_URL = ENV.get("LOCAL_ASR_URL", "1").strip()  # 本地识别开关（2026-12-08 起不再是 HTTP 服务地址）：非空 = 启用本地 Cohere 兜底；.env 里设为空 = 不用本地识别
LOCAL_ASR_MODEL = "cohere-transcribe-2.0"  # 本地兜底模型（家里显卡）
# Cohere Transcribe 2 本地兜底首选（2026-12-15 笔记本实测：比 Whisper 快约 2.6 倍，准确率略逊，兜底速度优先）。
# 以独立 venv 的 Python 子进程运行（cohere_worker.py），torch/transformers 不进系统 Python。
# COHERE_PYTHON 指向的解释器不存在时本地兜底不可用、只走云端（台式机未装时即如此，装上即恢复）。
COHERE_PYTHON = ENV.get("COHERE_PYTHON", r"C:\dev\cohere-asr-test\venv\Scripts\python.exe").strip()
COHERE_MODEL_DIR = ENV.get("COHERE_MODEL_DIR", r"C:\dev\cohere-asr-test\model").strip()
LOCAL_ASR_STATE = {"skip_until": 0.0, "fails": 0}  # 本地识别熔断（递增退避，见 _local_asr_trip）：熔断期内新连接不再试本地，直接走云端，免得每次重连都等超时
HTTP = requests.Session()  # DeepL / TTS 共用连接池，省掉每句重建 TLS 的几百毫秒（本地识别走 requests.post 不共用，防多线程互相干扰）
DEEPL_STATE = {"off": False, "skip_until": 0.0}  # DeepL 熔断：额度尽/密钥错停用到重启；瞬时失败跳过 60 秒
PORT = 8760

ASR_MODELS = ["fun-asr-realtime", "paraformer-realtime-v2"]  # 先用新引擎，不可用时自动回退旧引擎
ASR_URLS = [
    "wss://ws-ubkk2iu7h7w49twd.cn-beijing.maas.aliyuncs.com/api-ws/v1/inference/",
    "wss://dashscope.aliyuncs.com/api-ws/v1/inference/",
]

# ---------- 数据库 ----------
DB = BASE / "translator.db"
_lock = threading.Lock()

from contextlib import contextmanager

@contextmanager
def db():
    # sqlite3 连接自带的 with 只提交、不关闭，长跑会一直漏连接，必须自己关
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # WAL：多手机同时写历史时少等锁（设过即持久生效，重复设无害）
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

_ASR_JUNK = ("ご視聴ありがとうございました", "チャンネル登録お願いします")

# 纯语气词段过滤（2026-11-25 用户要求）：开着收音坐电车/在外面时，会不断收到 あ／うん／っ 这种
# 单独成段的语气音，单独翻译纯属浪费 DeepL 字数、还刷屏。只拦「整段全是语气音」的情况，
# 句子中间的语气词不动（删了反而可能改错原意，DeepL 自己会忽略）。
# 注意保留有信息量的短回答：はい（不在语气字表里，天然保留）、いえ／いいえ（否定回答，白名单保留）。
_FILLER_CHARS = set("あいうえおんっー〜ぁぃぅぇぉゃゅょゎアイウエオンッ")
_FILLER_WORDS = {"へえ", "へー", "はあ", "はー", "ふーん", "ふん", "ほー"}
_FILLER_KEEP = {"いえ", "いいえ"}

def _is_filler_only(core: str) -> bool:
    """core 是已剥掉标点的识别文本：整段只是语气音/语气词时返回 True。"""
    if not core or core in _FILLER_KEEP:
        return False
    if core in _FILLER_WORDS:
        return True
    return len(core) <= 5 and all(c in _FILLER_CHARS for c in core)

def _strip_repeat_loop(text):
    """识别解码偶尔陷入复读循环（2026-11-25 实测：うん、×数百、交通事故、×数百，整屏刷满）：
    找出第一处「短单元连续重复 ≥6 次」的位置——循环前有正常内容就只留内容（年中多発事故、車の衝突、
    交通事故、×N → 留前半句），整段基本是循环就整段丢弃。单元长 1-10 字，覆盖 うん、／この人、／交通事故、／この辺りから、。"""
    n = len(text)
    for start in range(n):
        for unit in range(1, 11):  # 单元最长 10 字：この辺りから、 是 7 字，6 字上限会漏（2026-11-25 二次实测后扩围）
            end = start + unit
            if end > n:
                continue
            pat = text[start:end]
            reps, j = 1, end
            while j + unit <= n and text[j:j + unit] == pat:
                reps += 1
                j += unit
            if reps >= 6:
                head = text[:start].strip(" 。、，,.!?！？…・「」")
                return head if len(head) >= 3 else ""
    return text


def _clean_asr_text(text):
    """识别结果统一清洗（本地 / 百炼分段共用）：去掉服务前缀；纯标点或噪音段幻听的套话返回空，免得白花 DeepL 字数还出怪译文。"""
    text = (text or "").strip()
    if "<asr_text>" in text:  # 部分服务会把 "language Japanese<asr_text>" 前缀原样返回
        text = text.split("<asr_text>")[-1].strip()
    text = _strip_repeat_loop(text)  # 复读循环先掐断：整段循环→空；句首正常、句尾循环→只留句首
    if not text:
        return ""
    core = text.strip(" 。、，,.!?！？…・「」")
    if not core or core in _ASR_JUNK:
        return ""
    if core.lower().startswith("transcribe audio to text"):  # 本地模型偶尔把任务指令原样当结果吐出（2026-11-24 两次实测），不是人话，丢弃
        return ""
    if _is_filler_only(core):  # 整段只有语气音（あ／うん／っ 等）：不显示、不翻译、不存历史
        return ""
    return text

def _local_asr_trip():
    # 本地识别熔断递增退避：连续失败 30 秒 → 2 分钟 → 5 分钟封顶；成功一次清零。
    # 服务真挂了时不再每 30 秒来回切一次（每次切换都要多等一轮超时）
    LOCAL_ASR_STATE["fails"] += 1
    LOCAL_ASR_STATE["skip_until"] = time.time() + (30, 120, 300)[min(LOCAL_ASR_STATE["fails"], 3) - 1]

def init_db():
    with db() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL)"
        )
        cols = [r[1] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()]
        if "room" not in cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN room TEXT NOT NULL DEFAULT ''")
        # 只迁移最早没有房间概念的旧数据（room 为空字符串）：已分好房间的（main / guest / 额外码的 r_…）一律不碰，
        # 否则每次重启都会把额外码房间的历史并进 main（2026-11-24 审核指出并核实）
        conn.execute("UPDATE sessions SET room = 'main' WHERE room = ''")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS lines ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL, "
            "ts TEXT NOT NULL, direction TEXT NOT NULL, "
            "source_text TEXT NOT NULL, translated_text TEXT NOT NULL)"
        )
        # 索引：取上下文 / 拉历史 / 历史列表计数都按 session_id 查，房间按 room 查；用几个月后不至于越用越慢
        conn.execute("CREATE INDEX IF NOT EXISTS idx_lines_session ON lines(session_id, id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_room ON sessions(room, id)")

init_db()

def _backup_loop():
    # 每日在线备份 SQLite（星链/家用电源，断电有小概率损坏库）：启动先备一次，之后每 24 小时一次，只留最近 7 天
    bdir = BASE / "backups"
    bdir.mkdir(exist_ok=True)
    while True:
        try:
            dst = bdir / f"translator_{datetime.now():%Y%m%d}.db"
            src = sqlite3.connect(DB)
            out = sqlite3.connect(dst)
            try:
                src.backup(out)  # 在线备份 API：WAL 模式下也一致
            finally:
                out.close()
                src.close()
            for old in sorted(bdir.glob("translator_*.db"))[:-7]:
                old.unlink()
        except Exception as e:
            print(f"[备份] 失败：{e}")
        time.sleep(24 * 3600)

threading.Thread(target=_backup_loop, daemon=True).start()

def latest_session_id(room_key="main"):
    with db() as conn:
        row = conn.execute(
            "SELECT id FROM sessions WHERE room = ? ORDER BY id DESC LIMIT 1",
            (room_key,),
        ).fetchone()
        if row:
            return row["id"]
        cur = conn.execute(
            "INSERT INTO sessions (created_at, room) VALUES (?, ?)",
            (datetime.now().isoformat(timespec="seconds"), room_key),
        )
        return cur.lastrowid

# ---------- 翻译 ----------
def call_mt(text, direction, context=None):
    # 生活场景（用户 2026-11-24 定）：质量优先 DeepL 主力。
    # 2026-12-15 改兜底：DeepL 连接闪断先重试一次、熔断缩到 15 秒；真断供先走百炼 qwen-flash 云端桥
    # （秒回），本地 Qwen 35B 冷加载要一分钟上下、退到最后一级只管长断供——此前一次闪断就卡一分钟。
    if DEEPL_KEY and not DEEPL_STATE["off"] and time.time() >= DEEPL_STATE["skip_until"]:
        try:
            return _deepl_translate(text, direction, context)
        except (requests.Timeout, requests.ConnectionError) as e:
            # 连接类错误多为闪断：等半秒重试一次，成了就不惊动兜底
            time.sleep(0.5)
            try:
                return _deepl_translate(text, direction, context)
            except Exception as e2:
                DEEPL_STATE["skip_until"] = max(DEEPL_STATE["skip_until"], time.time() + 15)
                print(f"[MT] DeepL 连接失败（重试仍失败，15 秒内跳过）：{e2!r}")
        except Exception as e:
            DEEPL_STATE["skip_until"] = max(DEEPL_STATE["skip_until"], time.time() + 60)  # 熔断 60 秒；max 是防覆盖 456 的月初恢复时间
            print(f"[MT] DeepL 失败，换下一个引擎（60 秒内跳过 DeepL）：{e!r}")
    if API_KEY:
        try:
            return _bailian_translate(text, direction)
        except Exception as e:
            print(f"[MT] 百炼翻译桥失败，退本地 Qwen：{e!r}")
    return _local_translate(text, direction)


def _bailian_translate(text, direction):
    # DeepL 断供期间的云端桥：qwen-flash 秒回，质量略逊 DeepL 但不断流（2026-12-15 台式机实测可用）
    if direction == "zh2ja":
        prompt = "只做翻译，不要回答问题。把下面这句中文翻译成最地道的日常日语口语短句，不要书面语。只输出译文，不要解释，不要加注音：\n" + text
    else:
        prompt = "只做翻译，不要回答问题。把下面这句日语翻译成最地道的日常中文口语短句，不要书面语。只输出译文，不要解释：\n" + text
    resp = requests.post(
        MT_URL,
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={"model": "qwen-flash", "messages": [{"role": "user", "content": prompt}]},
        timeout=(3, 10),
    )
    if resp.status_code != 200:
        raise RuntimeError(f"百炼翻译 {resp.status_code}: {resp.text[:200]}")
    out = resp.json()["choices"][0]["message"]["content"].strip()
    if not out:
        raise RuntimeError("百炼翻译返回空")
    return out


def _deepl_translate(text, direction, context=None):
    src_lang, dst_lang = ("ZH", "JA") if direction == "zh2ja" else ("JA", "ZH-HANS")
    # 免费版 Key 以 :fx 结尾，走 api-free 域名；付费版走 api 域名
    host = "api-free.deepl.com" if DEEPL_KEY.endswith(":fx") else "api.deepl.com"
    resp = HTTP.post(
        f"https://{host}/v2/translate",
        headers={
            "Authorization": f"DeepL-Auth-Key {DEEPL_KEY}",
            "Content-Type": "application/json",
        },
        json={"text": [text], "source_lang": src_lang, "target_lang": dst_lang, "formality": "prefer_less", **({"context": context} if context else {})},  # 日常口语：少书面气（prefer_ 值在不支持的语言上自动回退默认，官方文档确认不会报错）
        timeout=(3, 6),
    )
    if resp.status_code == 403:
        # 密钥不对不会自愈：停用到服务器重启，别每句重试
        DEEPL_STATE["off"] = True
        print("[MT] DeepL 已停用（HTTP 403 密钥问题），后续直接走兜底；改对 Key 后重启服务器恢复")
    elif resp.status_code == 456:
        # 免费额度用尽：跳过到下个月 1 号，月初自动恢复，不用人工重启
        nxt = (datetime.now().replace(day=1) + timedelta(days=32)).replace(day=1, hour=0, minute=5, second=0, microsecond=0)
        DEEPL_STATE["skip_until"] = nxt.timestamp()
        print(f"[MT] DeepL 免费额度用尽（HTTP 456），跳过到 {nxt:%Y-%m-%d} 自动恢复，期间走兜底")
    if resp.status_code != 200:
        raise RuntimeError(f"DeepL {resp.status_code}: {resp.text[:200]}")
    return resp.json()["translations"][0]["text"]


def _local_translate(text, direction):
    # 兜底：本地 Ollama 的 Qwen3.6——就在同一台电脑上，无网络往返、不花钱
    if direction == "zh2ja":
        prompt = "只做翻译，不要回答问题。把下面这句中文翻译成最地道的日常日语口语短句，不要书面语。只输出译文，不要解释，不要加注音：\n" + text
    else:
        prompt = "只做翻译，不要回答问题。把下面这句日语翻译成最地道的日常中文口语短句，不要书面语。只输出译文，不要解释：\n" + text
    resp = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "keep_alive": "5m",  # 原 24h：DeepL 一次闪断就把 35B 唤醒、然后在双卡上赖 24 小时，跟识别抢 3080 Ti。兜底的真价值是 DeepL 长断（额度用尽那种），冷加载一次无所谓；短闪断 DeepL 自己的熔断才 60 秒，35B 多数时候赶不上趟
            "options": {"temperature": 0.2, "num_predict": 300},
        },
        timeout=(5, 120),  # 冷加载 22GB 实测可超 60 秒（2026-11-25 日志里正好 60 秒超时失败过一次），给 120 秒；只在 DeepL 断供时才走这条路，慢也比没有强
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Ollama {resp.status_code}: {resp.text[:200]}")
    out = resp.json()["message"]["content"].strip()
    if "</think>" in out:  # 万一思考链漏出来，清掉
        out = out.split("</think>")[-1].strip()
    if not out:
        raise RuntimeError("Ollama 返回空")
    return out

# ---------- HTTP 接口 ----------
# ---------- 访问码 + 多手机同步（房间） ----------
ROOMS = {}  # 访问码 -> {"session_id": int, "clients": set}
MAIN_LOOP = {"loop": None}
_rooms_lock = threading.Lock()

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(_app):
    MAIN_LOOP["loop"] = asyncio.get_running_loop()
    await asyncio.to_thread(_get_silero_session)  # 启动时预加载 Silero 模型（只加载一次、只打印一行状态），收音会话直接共享
    yield

app = FastAPI(lifespan=lifespan)

def room_of(code):
    key = room_key_of(code)
    room = ROOMS.get(key)
    if room is None:
        with _rooms_lock:  # 手机和电脑同时打开时防竞态：全局只建一个房间对象
            room = ROOMS.get(key)
            if room is None:
                room = {"session_id": latest_session_id(key), "clients": set()}
                ROOMS[key] = room
    return room

def code_ok(code):
    # 未设主访问码时全放行（本地调试）；设了之后主码、额外码、访客码都算合法
    if not ACCESS_CODE:
        return True
    return code == ACCESS_CODE or code in EXTRA_CODES or (bool(GUEST_CODE) and code == GUEST_CODE)

def is_guest(code):
    return bool(GUEST_CODE) and code == GUEST_CODE

def room_key_of(code):
    # 房间名不直接用访问码：主码（或未设码）恒为 main（既有历史延续），访客码恒为 guest，
    # 额外码按码的哈希派生独立房间（每个码一个房间，互不串话；哈希截断 10 位足够区分家用几个码）
    if is_guest(code):
        return "guest"
    if code and code != ACCESS_CODE and code in EXTRA_CODES:
        return "r_" + hashlib.sha256(code.encode("utf-8")).hexdigest()[:10]
    return "main"

_guest_usage = {"date": "", "count": 0, "asr_sec": 0.0, "tts": 0}
_guest_lock = threading.Lock()  # 只护这个计数器，不跟数据库的 _lock 互相阻塞
GUEST_DAILY_TRANSLATE = 300  # 访客每天最多翻译句数，防别人拿着网址当免费翻译器刷额度

def _guest_roll():
    # 跨天清零（调用方须持 _guest_lock）
    today = datetime.now().strftime("%Y-%m-%d")
    if _guest_usage["date"] != today:
        _guest_usage.update({"date": today, "count": 0, "asr_sec": 0.0, "tts": 0})

def guest_quota_ok(code):
    if not is_guest(code):
        return True
    with _guest_lock:
        _guest_roll()
        if _guest_usage["count"] >= GUEST_DAILY_TRANSLATE:
            return False
        _guest_usage["count"] += 1
        return True

GUEST_ASR_DAILY_SEC = 30 * 60  # 访客识别每日上限 30 分钟：Azure 免费每月才 5 小时，超了还会落到付费的百炼兜底
GUEST_TTS_DAILY = 100  # 访客朗读每日上限 100 次

def guest_asr_budget_left():
    with _guest_lock:
        _guest_roll()
        return GUEST_ASR_DAILY_SEC - _guest_usage["asr_sec"]

def guest_asr_add(sec):
    with _guest_lock:
        _guest_roll()
        _guest_usage["asr_sec"] += sec

def guest_tts_ok():
    with _guest_lock:
        _guest_roll()
        if _guest_usage["tts"] >= GUEST_TTS_DAILY:
            return False
        _guest_usage["tts"] += 1
        return True

def own_session_id(code, session_id):
    """会话必须属于调用者的房间；不属于就改用本房间当前会话，防串台读/写。"""
    key = room_key_of(code)
    with db() as conn:
        row = conn.execute("SELECT room FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if row and row["room"] == key:
        return session_id
    return room_of(code)["session_id"]

async def broadcast_room(room_name, payload):
    # 按房间名直发：历史删除等只知房间名、不知访问码的场景用这个（别拿房间名冒充访问码，会发错房间）
    room = ROOMS.get(room_name)
    if not room:
        return
    async def _send_one(c):
        # 每台手机单独限时 3 秒：弱网手机卡住不拖累整个房间；超时的连接关掉，页面会自动重连并核对会话
        try:
            await asyncio.wait_for(c.send_json(payload), timeout=3)
            return None
        except Exception:
            return c

    dead = await asyncio.gather(*[_send_one(c) for c in list(room["clients"])])
    for c in dead:
        if c is None:
            continue
        room["clients"].discard(c)
        try:
            await asyncio.wait_for(c.close(), timeout=1)
        except Exception:
            pass

async def broadcast(code, payload):
    await broadcast_room(room_key_of(code), payload)

def broadcast_room_sync(room_name, payload):
    loop = MAIN_LOOP.get("loop")
    if loop and loop.is_running():
        asyncio.run_coroutine_threadsafe(broadcast_room(room_name, payload), loop)

def broadcast_sync(code, payload):
    broadcast_room_sync(room_key_of(code), payload)

@app.middleware("http")
async def access_guard(request: Request, call_next):
    if ACCESS_CODE and request.url.path.startswith("/api/"):
        if not code_ok(request.headers.get("x-access-code", "")):
            return JSONResponse({"error": "访问码不对"}, status_code=401)
    return await call_next(request)

@app.websocket("/ws/room")
async def ws_room(ws: WebSocket):
    code = ws.query_params.get("code", "")
    if not code_ok(code):
        await ws.close(code=4401)
        return
    await ws.accept()
    room = room_of(code)
    room["clients"].add(ws)
    try:
        while True:
            msg = await ws.receive_text()
            if msg == "ping":  # 页面心跳：回 pong 保活，也让页面确认连接是活的
                try:
                    await ws.send_text('{"type":"pong"}')
                except Exception:
                    break
    except Exception:
        pass
    finally:
        room["clients"].discard(ws)

MAX_TEXT = 1000  # 单句上限：正常说话/打字远到不了；防误粘贴长文一次吃掉大量 DeepL 字数

class TranslateIn(BaseModel):
    text: str
    direction: str  # zh2ja | ja2zh
    session_id: int

@app.get("/")
def index():
    # 注：服务只绑 127.0.0.1、只经 Tailscale Serve（https）访问，局域网 IP 直连根本进不来，
    # 早先给「家人用错 IP 地址」准备的 http 引导页已成死代码，删除。
    return FileResponse(BASE / "index.html")

@app.post("/api/session/current")
def session_current(request: Request):
    room = room_of(request.headers.get("x-access-code", ""))
    return {"session_id": room["session_id"]}

@app.post("/api/session/new")
def session_new(request: Request):
    code = request.headers.get("x-access-code", "")
    with _lock, db() as conn:
        cur = conn.execute(
            "INSERT INTO sessions (created_at, room) VALUES (?, ?)",
            (datetime.now().isoformat(timespec="seconds"), room_key_of(code)),
        )
        sid = cur.lastrowid
    room_of(code)["session_id"] = sid
    broadcast_sync(code, {
        "type": "reset",
        "session_id": sid,
        "origin": request.headers.get("x-client-id", ""),
    })
    return {"session_id": sid}

@app.post("/api/translate")
def translate(inp: TranslateIn, request: Request):
    text = inp.text.strip()
    if not text:
        return JSONResponse({"error": "文本为空"}, status_code=400)
    if len(text) > MAX_TEXT:
        return JSONResponse({"error": f"文本太长（{len(text)} 字，上限 {MAX_TEXT}）"}, status_code=400)
    if inp.direction not in ("zh2ja", "ja2zh"):
        return JSONResponse({"error": "方向不对"}, status_code=400)
    code = request.headers.get("x-access-code", "")
    if not guest_quota_ok(code):
        return JSONResponse({"error": "访客今日用量已达上限"}, status_code=429)
    sid = own_session_id(code, inp.session_id)
    # 取同会话最近 4 句给 DeepL 当上下文（context 按官方说明不计费）：一来一回都带上，帮它处理「那个多少钱」这类省略短句
    context = None
    with db() as conn:
        rows = conn.execute(
            "SELECT direction, source_text, translated_text FROM lines WHERE session_id = ? ORDER BY id DESC LIMIT 4",
            (sid,),
        ).fetchall()
    if rows:
        # 同方向取原文、反方向取译文（正好是当前原文的语言）：上下文保持同一种语言、按对话顺序，对方刚说的话也带上
        ctx = [r["source_text"] if r["direction"] == inp.direction else r["translated_text"] for r in reversed(rows)]
        context = "\n".join(ctx) or None
    try:
        translated = call_mt(text, inp.direction, context)
    except Exception as e:
        print(f"[MT] 翻译失败（{inp.direction}，原文 {len(text)} 字）：{e}")
        return JSONResponse({"error": f"翻译接口出错：{e}"}, status_code=502)
    with _lock, db() as conn:
        cur = conn.execute(
            "INSERT INTO lines (session_id, ts, direction, source_text, translated_text) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                sid,
                datetime.now().isoformat(timespec="seconds"),
                inp.direction,
                text,
                translated,
            ),
        )
        line_id = cur.lastrowid
    broadcast_sync(request.headers.get("x-access-code", ""), {
        "type": "line",
        "line": {
            "id": line_id,
            "session_id": sid,
            "direction": inp.direction,
            "source_text": text,
            "translated_text": translated,
        },
        "origin": request.headers.get("x-client-id", ""),
    })
    if inp.direction == "zh2ja" and AZURE_KEY and not is_guest(code):
        # 朗读预合成：页面马上会来要这句的音频，后台先合成进缓存，省掉它再多等一个来回。
        # 访客不预合成：不然音频提前进缓存，访客来取时直接命中，会绕过 /api/tts 的次数上限。
        threading.Thread(target=_prefetch_tts, args=(translated.strip()[:300],), daemon=True).start()
    return {"translated": translated, "line_id": line_id}

class SaveIn(BaseModel):
    session_id: int
    direction: str
    source_text: str
    translated_text: str

@app.post("/api/save")
def save_line(inp: SaveIn, request: Request):
    """原文和译文都已有的场合直接存历史（如云端同传结果）。"""
    if inp.direction not in ("zh2ja", "ja2zh") or len(inp.source_text) > 2 * MAX_TEXT or len(inp.translated_text) > 2 * MAX_TEXT:
        return JSONResponse({"error": "参数不对或文本太长"}, status_code=400)
    if not guest_quota_ok(request.headers.get("x-access-code", "")):
        return JSONResponse({"error": "访客今日用量已达上限"}, status_code=429)
    inp.session_id = own_session_id(request.headers.get("x-access-code", ""), inp.session_id)
    with _lock, db() as conn:
        cur = conn.execute(
            "INSERT INTO lines (session_id, ts, direction, source_text, translated_text) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                inp.session_id,
                datetime.now().isoformat(timespec="seconds"),
                inp.direction,
                inp.source_text,
                inp.translated_text,
            ),
        )
        line_id = cur.lastrowid
    broadcast_sync(request.headers.get("x-access-code", ""), {
        "type": "line",
        "line": {
            "id": line_id,
            "session_id": inp.session_id,
            "direction": inp.direction,
            "source_text": inp.source_text,
            "translated_text": inp.translated_text,
        },
        "origin": request.headers.get("x-client-id", ""),
    })
    return {"line_id": line_id}

class TtsIn(BaseModel):
    text: str

TTS_CACHE = {}
TTS_INFLIGHT = {}  # text -> {"ev": Event, "err": 失败原因}：同句正在合成的登记，防重复调 Azure；失败原因留给等待者，省得它再白打一次
TTS_STATE = {"skip_until": 0.0}  # TTS 熔断（照 DeepL 的做法）：失败一次后 60 秒内新句子直接失败、走手机朗读

class _TtsNoTrip(RuntimeError):
    pass  # 不刷新熔断的失败（熔断期内的假失败、Azure 限流 429）

class _TtsBreakerOpen(_TtsNoTrip):
    pass  # 熔断期内的「假失败」专用异常：except 里靠它区分，不许刷新熔断时间

def _synth_tts(text):
    """合成一句日语朗读并写入缓存。同句并发只合成一次：后到的等先到的完事再取缓存，不重复花钱。"""
    while True:
        with _lock:
            cached = TTS_CACHE.get(text)
            if cached:
                return cached
            ent = TTS_INFLIGHT.get(text)
            if ent is None:
                ent = TTS_INFLIGHT[text] = {"ev": threading.Event(), "err": None}
                owner = True
            else:
                owner = False
        if not owner:
            ent["ev"].wait(5)  # 等别人合成完（完成/失败会 set 立即唤醒）：5 秒只是一轮的复查上限
            if ent["err"] is not None:
                raise RuntimeError(f"同句合成刚失败过，不再重复打 Azure：{ent['err']}")
            continue  # 没失败：回顶部查缓存（或登记已被清、自己接手）
        try:
            if time.time() < TTS_STATE["skip_until"]:
                raise _TtsBreakerOpen("Azure TTS 熔断中（刚失败过，60 秒内直接走手机朗读）")
            ssml = (
                "<speak version='1.0' xml:lang='ja-JP'>"
                f"<voice name='ja-JP-NanamiNeural'>{xml_escape(text)}</voice></speak>"
            )
            for attempt in range(2):
                resp = HTTP.post(
                    f"https://{AZURE_REGION}.tts.speech.microsoft.com/cognitiveservices/v1",
                    headers={
                        "Ocp-Apim-Subscription-Key": AZURE_KEY,
                        "Content-Type": "application/ssml+xml",
                        "X-Microsoft-OutputFormat": "audio-16khz-32kbitrate-mono-mp3",
                    },
                    data=ssml.encode("utf-8"),
                    timeout=(5, 20),
                )
                if resp.status_code != 429 or attempt:
                    break
                # 429 是 Azure 自动扩容期间的常见瞬时限流（额度内也会出现）：退避 1~2 秒重试一次，不熔断
                try:
                    wait = float(resp.headers.get("Retry-After", "1"))
                except ValueError:
                    wait = 1.0
                time.sleep(min(max(wait, 0.5), 2.0))
            if resp.status_code == 429:
                raise _TtsNoTrip("Azure TTS 限流（429），本句走手机朗读，不熔断")
            if resp.status_code != 200:
                raise RuntimeError(f"Azure TTS 返回 {resp.status_code}")
            with _lock:
                if len(TTS_CACHE) > 200:
                    TTS_CACHE.clear()
                TTS_CACHE[text] = resp.content
            return resp.content
        except Exception as e:
            ent["err"] = e  # 先把失败写进登记（赶在 set 唤醒等待者之前），等待者醒来直接抛，不再重复打 Azure
            if not isinstance(e, _TtsNoTrip):
                TTS_STATE["skip_until"] = time.time() + 60  # 熔断 60 秒：只有真调 Azure 失败才计时；假失败不续期，否则熔断永远解除不了
            raise
        finally:
            with _lock:
                if TTS_INFLIGHT.get(text) is ent:
                    TTS_INFLIGHT.pop(text, None)
            ent["ev"].set()

def _prefetch_tts(text):
    # 预合成专用包装：失败只打一行日志，不把整段异常刷屏
    try:
        _synth_tts(text)
    except Exception as e:
        print(f"[TTS] 预合成失败：{e}")

@app.post("/api/tts")
def tts(inp: TtsIn, request: Request):
    """Azure 神经网络日语朗读（ja-JP-NanamiNeural），返回 MP3。自然，且不受手机静音拨片影响。"""
    text = (inp.text or "").strip()[:300]
    if not text:
        return JSONResponse({"error": "文本为空"}, status_code=400)
    if not AZURE_KEY:
        return JSONResponse({"error": "未配置 Azure，无法用云端朗读"}, status_code=503)
    with _lock:
        cached = TTS_CACHE.get(text)
    if cached:
        return Response(content=cached, media_type="audio/mpeg")
    if is_guest(request.headers.get("x-access-code", "")) and not guest_tts_ok():
        return JSONResponse({"error": "访客今日朗读次数已用完"}, status_code=429)  # 页面收到 429 会自动回退手机本地朗读
    try:
        audio = _synth_tts(text)
    except Exception as e:
        print(f"[TTS] 合成失败：{e}")
        return JSONResponse({"error": "朗读接口出错"}, status_code=502)
    return Response(content=audio, media_type="audio/mpeg")

_USAGE_CACHE = {"t": 0.0, "deepl": None, "fail_t": 0.0}  # fail_t：查询失败时间，60 秒内不再重试，免得 DeepL 挂了时每次都白等 5 秒

@app.get("/api/usage")
def usage(request: Request):
    """DeepL 本月用量（10 分钟缓存）+ 各引擎当前状态，页面顶部显示剩余字数，别等月底突然全降级到本地 Qwen。"""
    if is_guest(request.headers.get("x-access-code", "")):
        return {}
    now = time.time()
    if DEEPL_KEY and (now - _USAGE_CACHE["t"] > 600 or _USAGE_CACHE["deepl"] is None) and now - _USAGE_CACHE["fail_t"] > 60:
        host = "api-free.deepl.com" if DEEPL_KEY.endswith(":fx") else "api.deepl.com"
        try:
            r = HTTP.get(f"https://{host}/v2/usage", headers={"Authorization": f"DeepL-Auth-Key {DEEPL_KEY}"}, timeout=(3, 5))
            j = r.json() if r.status_code == 200 else {}
            if "character_count" in j:
                _USAGE_CACHE["deepl"] = {"count": j.get("character_count"), "limit": j.get("character_limit")}
                _USAGE_CACHE["t"] = now
            else:
                _USAGE_CACHE["fail_t"] = now
                print(f"[用量] DeepL 用量查询返回 {r.status_code}")
        except Exception as e:
            _USAGE_CACHE["fail_t"] = now
            print(f"[用量] DeepL 用量查询失败：{e!r}")
    return {
        "deepl": _USAGE_CACHE["deepl"],
        "deepl_off": DEEPL_STATE["off"] or DEEPL_STATE["skip_until"] > now,
        "local_asr_ok": bool(LOCAL_ASR_URL) and now >= LOCAL_ASR_STATE["skip_until"],
        "tts_ok": bool(AZURE_KEY) and now >= TTS_STATE["skip_until"],
    }

@app.get("/api/history")
def history(request: Request):
    key = room_key_of(request.headers.get("x-access-code", ""))
    with db() as conn:
        rows = conn.execute(
            "SELECT s.id, s.created_at, COUNT(l.id) AS cnt, "
            "(SELECT source_text FROM lines WHERE session_id = s.id ORDER BY id LIMIT 1) AS preview "
            "FROM sessions s LEFT JOIN lines l ON l.session_id = s.id "
            "WHERE s.room = ? "
            "GROUP BY s.id ORDER BY s.id DESC",
            (key,),
        ).fetchall()
    return {"sessions": [dict(r) for r in rows if r["cnt"] > 0]}

@app.get("/api/history/{session_id}")
def history_lines(session_id: int, request: Request):
    key = room_key_of(request.headers.get("x-access-code", ""))
    with db() as conn:
        srow = conn.execute("SELECT room FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if not srow or srow["room"] != key:
            return {"lines": []}  # 不是本房间的会话：当作不存在，不泄露别人的记录
        rows = conn.execute(
            "SELECT id, ts, direction, source_text, translated_text "
            "FROM lines WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    return {"lines": [dict(r) for r in rows]}

@app.delete("/api/history/{session_id}")
def history_delete(session_id: int, request: Request):
    key = room_key_of(request.headers.get("x-access-code", ""))
    with db() as conn:
        srow = conn.execute("SELECT room FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if not srow or srow["room"] != key:
        return {"ok": True}  # 不是本房间的会话：静默不动
    with _lock, db() as conn:
        conn.execute("DELETE FROM lines WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    broadcast_sync(request.headers.get("x-access-code", ""), {
        "type": "delete_session",
        "session_id": session_id,
        "origin": request.headers.get("x-client-id", ""),
    })
    # 删的正是某些房间的当前会话 → 自动新建一个并广播 reset，防其他手机掉进幽灵会话
    affected = [c for c, r in list(ROOMS.items()) if r["session_id"] == session_id]
    for c in affected:
        # 每个受影响房间各自新建本房间的会话（房间隔离后不能再共用一个新会话）
        with _lock, db() as conn:
            cur = conn.execute(
                "INSERT INTO sessions (created_at, room) VALUES (?, ?)",
                (datetime.now().isoformat(timespec="seconds"), c),
            )
            new_id = cur.lastrowid
        ROOMS[c]["session_id"] = new_id
        broadcast_room_sync(c, {  # c 是房间名不是访问码，按房间名直发
            "type": "reset",
            "session_id": new_id,
            "origin": request.headers.get("x-client-id", ""),
        })
    return {"ok": True}

@app.delete("/api/line/{line_id}")
def line_delete(line_id: int, request: Request):
    key = room_key_of(request.headers.get("x-access-code", ""))
    with db() as conn:
        lrow = conn.execute(
            "SELECT s.room AS room FROM lines l JOIN sessions s ON s.id = l.session_id WHERE l.id = ?",
            (line_id,),
        ).fetchone()
    if not lrow or lrow["room"] != key:
        return {"ok": True}  # 不是本房间的行：静默不动
    with _lock, db() as conn:
        conn.execute("DELETE FROM lines WHERE id = ?", (line_id,))
    broadcast_sync(request.headers.get("x-access-code", ""), {
        "type": "delete_line",
        "line_id": line_id,
        "origin": request.headers.get("x-client-id", ""),
    })
    return {"ok": True}

# ---------- 流式语音识别中继 ----------
# 主模式：分段识别——按停顿把语音切成段，整段送 paraformer-v2（非实时模型，准确度高于实时流式）
# 备模式：分段不可用时自动切回 fun-asr-realtime 流式识别
import array
import math

SEGMENT_MODEL = "qwen3-asr-flash"
SEGMENT_URLS = [ASR_URLS[1], ASR_URLS[0]]  # 非实时模型走通用接入点优先，工作区域名兜底
# 2026-12-08 回退记录：曾切到 qwen-audio-3.1-asr-flash（原生接口，说话人分离开），
# 真实远场微弱人声下编造大段没人说过的对话（含意大利语/荷兰语），比旧版更差，已回退 qwen3；
# 3.1 待离线复现根因（说话人分离/润色二选一）后再评估，不要直接再上生产。

def _frame_rms(frame: bytes) -> float:
    a = array.array("h")
    a.frombytes(frame[: len(frame) // 2 * 2])
    if not a:
        return 0.0
    return math.sqrt(sum(s * s for s in a) / len(a))


def _amplify_pcm(pcm: bytes) -> bytes:
    """整段增益归一化：峰值太小时整体放大到约 24000（只放大不衰减，倍数上限 20）。
    手机离电视远时整段 RMS 只有一两百，识别模型对这种音量容易返回空；放大后再喂识别。
    在每个识别函数入口调用：失败段补发时从原始段重新放大，不会叠加放大。
    纯 Python 逐点循环，15 秒段约 24 万个采样点、几十毫秒量级——调用方必须经 asyncio.to_thread，别堵事件循环。"""
    if not pcm:
        return pcm
    a = array.array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2])
    if not a:
        return pcm
    peak = max(-min(a), max(a))
    if peak <= 0 or peak >= 24000:
        return pcm
    gain = min(20.0, 24000.0 / peak)
    for i, v in enumerate(a):
        x = int(v * gain)
        a[i] = 32767 if x > 32767 else (-32768 if x < -32768 else x)
    return a.tobytes()

# ---------- Silero VAD 语音门控（可选，2026-11-25 加） ----------
# 能量门限分不清「响」与「有人说话」：水泵/收音机够响就被当成说话，没人说话的段照样切出来送识别，
# 解码器对着噪声开始编、复读、拖时间（积压与复读循环的源头之一）。Silero 是个 2MB 的小模型，
# 逐 32ms 判断「有没有人声」，纯噪声/纯音乐段在切段前就被拦下。模型文件 silero_vad.onnx 放在 server.py 同目录，
# 再加 pip 装的 onnxruntime，两样都在才启用；缺任一或运行期出错都自动回退原来的能量门限，行为与之前一致。
_SILERO_PATH = BASE / "silero_vad.onnx"
_SILERO_THRESHOLD = 0.5  # 官方常用工作点：实测人声均值 0.76-0.82、水泵类噪声 <0.05，0.5 两边余量都大
_SILERO_MIN_RATIO = 0.30  # 门控复查：一段里「像人声」的窗口占比低于 30% 就丢弃，不送识别。
# 沙箱实测：真人声 ≥0.5 的窗口占 75-81%，纯白噪 ≈0%，水泵类噪声 <5%；
# 铁轨声、广播混响等节奏型噪声能零星蒙过单窗阈值、但整段占比上不去，0.30 夹在中间两边都有余量。
# 丢弃时打日志（[ASR] 门控复查），车站实测后可按日志里的占比分布再调。
# 占比的统计范围是「第一个说话帧 → 最后一个说话帧」之间（segment_loop 里的 span 计数）：
# 段前的静默、段尾 0.7 秒静音不计入——否则安静房间里「静默几秒 + 一句话」的段会被整段稀释到
# 30% 以下误杀（2026-11-25 复核发现：原实现按切段间隔全程计数，诊室里医生停顿几秒说一句话
# 占比只有约 20%，会被丢；短句 はい 之类同理）。段内的停顿仍计入，那是句子的一部分。


_SILERO_SESSION = None  # 全局共享的 ONNX 推理会话：模型只加载一次，所有收音会话共用
_SILERO_LOAD_TRIED = False  # 只尝试加载一次：成功/失败都只在首次打印一行，免得每次重连刷屏
_SILERO_LOAD_LOCK = threading.Lock()


def _get_silero_session():
    """返回共享的 Silero InferenceSession；不可用返回 None。只有第一次调用会真正加载（同步阻塞，
    调用方须放在线程里或启动阶段调用）。ONNX Runtime 的 InferenceSession.run 支持多线程并发调用，
    模型本身无状态——每条会话的状态/上下文/缓冲都在各自的 _SileroGate 实例里，互不串扰。
    （2026-11-25 外部审核指出后改：原先每条收音会话都在事件循环里同步重载一遍模型，几十到
    一两百毫秒的阻塞会让所有连着的手机都卡一下；而朗读一句就重连一次收音，等于每句都卡。）"""
    global _SILERO_SESSION, _SILERO_LOAD_TRIED
    if _SILERO_LOAD_TRIED:
        return _SILERO_SESSION
    with _SILERO_LOAD_LOCK:
        if _SILERO_LOAD_TRIED:
            return _SILERO_SESSION
        _SILERO_LOAD_TRIED = True
        if not _SILERO_PATH.exists():
            print("[ASR] Silero 未启用：找不到 silero_vad.onnx（应与 server.py 在同一目录）")
            return None
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            _SILERO_SESSION = ort.InferenceSession(str(_SILERO_PATH), providers=["CPUExecutionProvider"], sess_options=opts)
            print("[ASR] Silero 模型已加载（全部收音会话共享一份，不再每次重连重载）")
        except Exception as e:
            print(f"[ASR] Silero 未启用：加载失败：{e}")
    return _SILERO_SESSION


class _SileroGate:
    """按官方 OnnxWrapper 的语义喂模型：每窗 512 采样（32ms），且必须把上一窗末尾 64 采样作上下文拼在前面——
    漏掉上下文模型会近乎失聪（2026-11-25 沙箱实测：人声概率从 0.8 掉到 0.03）。状态/上下文都是每会话独立一份，
    推理会话（模型）是全局共享的一份，见 _get_silero_session。"""

    def __init__(self):
        import numpy as np

        sess = _get_silero_session()
        if sess is None:
            raise RuntimeError("Silero 模型不可用")
        self._sess = sess
        self._np = np
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((1, 64), dtype=np.float32)
        self._sr = np.array(16000, dtype=np.int64)
        self._buf = np.zeros(0, dtype=np.float32)
        self.n_pos = 0  # 门控复查用：自上次 reset 以来「像人声」的窗口数
        self.n_total = 0  # 同上：窗口总数（每窗 32ms）
        self.last_pos = 0  # 最近一次 feed() 处理的窗口里「像人声」的数量（供 segment_loop 做 span 计数）
        self.last_total = 0  # 最近一次 feed() 处理的窗口总数

    def feed(self, pcm: bytes) -> bool:
        """喂一段 PCM16 音频，返回这段里是否检出人声（任一窗概率 ≥ 阈值）。须经 asyncio.to_thread 调用。
        窗口必须全部跑完不能提前退出：状态与上下文要跟音频时间轴对齐，跳窗会让后续判断失真。
        每次喂窗都计入 n_pos/n_total，供切段时的「人声占比」复查。"""
        np = self._np
        if pcm:
            self._buf = np.concatenate([self._buf, np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0])
        hit = False
        pos0, tot0 = self.n_pos, self.n_total
        while len(self._buf) >= 512:
            win, self._buf = self._buf[:512], self._buf[512:]
            inp = np.concatenate([self._ctx, win.reshape(1, -1)], axis=1)
            out, self._state = self._sess.run(None, {"input": inp, "state": self._state, "sr": self._sr})
            self._ctx = inp[:, -64:]
            p = float(out[0][0])
            self.n_total += 1
            if p >= _SILERO_THRESHOLD:
                self.n_pos += 1
                hit = True
        self.last_pos = self.n_pos - pos0
        self.last_total = self.n_total - tot0
        return hit

    def ratio(self) -> float:
        """自上次 reset 以来「像人声」的窗口占比（0-1）；窗口数为 0 时返回 0。"""
        return self.n_pos / self.n_total if self.n_total else 0.0

    def reset_ratio(self):
        self.n_pos = 0
        self.n_total = 0


def _new_silero_gate():
    """门控可用则返回新实例（每条收音会话一个，只带自己的状态）；模型不可用返回 None，调用方回退能量门限。
    模型加载与不可用原因只在 _get_silero_session 首次加载时打印一次，这里不再重复打印。"""
    if _get_silero_session() is None:
        return None
    try:
        return _SileroGate()
    except Exception:
        return None


# Cohere 本地兜底 worker：模块级单例，全进程共用一个子进程（2026-12-15 审查修复：
# 原先记录写在 ws_asr() 内，每次收音连接触发兜底都会新拉一个进程且不回收，显存越积越多）。
_COHERE = {"proc": None}
_cohere_lock = threading.Lock()


def _cohere_available():
    return bool(COHERE_PYTHON) and os.path.isfile(COHERE_PYTHON) and os.path.isdir(COHERE_MODEL_DIR)


def _readline_timeout(proc, timeout):
    """带超时读 worker 一行输出。Windows 管道不能 select，用守护线程读。超时返回 None。"""
    box = {}

    def _reader():
        try:
            box["line"] = proc.stdout.readline()
        except Exception:
            box["line"] = ""

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    t.join(timeout)
    return box.get("line")  # None = 超时


def _start_cohere():
    import subprocess
    env = dict(os.environ)
    env["COHERE_MODEL_DIR"] = COHERE_MODEL_DIR
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    (BASE / "logs").mkdir(exist_ok=True)
    err_log = open(BASE / "logs" / "cohere_worker.log", "a", encoding="utf-8")
    proc = subprocess.Popen(
        [COHERE_PYTHON, str(BASE / "cohere_worker.py")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_log,
        text=True, encoding="utf-8", env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    line = _readline_timeout(proc, 90)  # 等模型加载完的 ready 行（冷启动约 12-20 秒）
    if not line or '"ready"' not in line:
        proc.kill()
        raise RuntimeError(f"Cohere worker 启动失败：{line!r}（详情见 logs/cohere_worker.log）")
    print("[ASR] 本地 Cohere Transcribe 2 已加载（子进程，cuda/fp16）")
    return proc


def _cohere_decode(pcm: bytes, lang: str) -> str:
    import base64
    with _cohere_lock:
        try:
            if _COHERE["proc"] is None or _COHERE["proc"].poll() is not None:
                _COHERE["proc"] = _start_cohere()
            proc = _COHERE["proc"]
            req = json.dumps({"pcm_b64": base64.b64encode(pcm).decode(), "lang": lang})
            proc.stdin.write(req + "\n")
            proc.stdin.flush()
            # 超时按音频时长放宽：正常约 0.25 倍时长，45 秒起步足够；超时杀进程抛错，上层熔断
            timeout = max(45.0, len(pcm) / 32000 * 2 + 15)
            line = _readline_timeout(proc, timeout)
            if line is None:
                raise RuntimeError(f"Cohere worker 超时无响应（{timeout:.0f} 秒），已杀进程")
            if not line:
                raise RuntimeError("Cohere worker 无响应（进程已退出，详情见 logs/cohere_worker.log）")
            resp = json.loads(line)
            if "error" in resp:
                raise RuntimeError(f"Cohere 识别错误：{resp['error']}")
            return resp.get("text") or ""
        except Exception:
            # worker 出问题就杀掉，下次重新拉起；连续失败由上层熔断控制
            try:
                if _COHERE["proc"] is not None:
                    _COHERE["proc"].kill()
            except Exception:
                pass
            _COHERE["proc"] = None
            raise


@app.websocket("/ws/asr")
async def ws_asr(ws: WebSocket):
    if not code_ok(ws.query_params.get("code", "")):
        await ws.close(code=4401)
        return
    await ws.accept()
    try:
        cfg = await ws.receive_json()
    except Exception:
        await ws.close()
        return
    lang = cfg.get("lang", "ja")
    ptt_mode = bool(cfg.get("ptt"))  # 按住说话：整段识别，不走静音切分
    chain_mode = str(cfg.get("mode") or "dual").strip().lower()  # 收音链路三档（2026-12-10 加）：gemini 主用 / legacy 现有链路 / dual 双跑对比
    if chain_mode not in ("gemini", "legacy", "dual"):
        chain_mode = "dual"
    use_gemini = (not ptt_mode) and chain_mode in ("gemini", "dual") and bool(GEMINI_API_KEY) and time.time() >= GEMINI_STATE["skip_until"]
    feed_legacy = {"on": ptt_mode or chain_mode in ("legacy", "dual")}  # 现有链路是否消费音频：gemini 主用时先不喂，切回时再开，防旧帧积压
    headers = {"Authorization": f"Bearer {API_KEY}"}
    state = {"stop": False, "failed": None, "model_idx": 0, "last_result": time.time()}
    guest = is_guest(ws.query_params.get("code", ""))
    conn_t0 = time.time()
    if guest and guest_asr_budget_left() <= 0:
        try:
            await ws.send_json({"type": "error", "message": "访客今日识别时长已用完"})
        except Exception:
            pass
        await ws.close(code=4403)
        return
    audio_q: asyncio.Queue = asyncio.Queue(maxsize=1000)
    gemini_q: asyncio.Queue = asyncio.Queue(maxsize=1000)  # Gemini 链路的音频副本队列（只在 use_gemini 时喂）
    preview_q: asyncio.Queue = asyncio.Queue(maxsize=1000)  # 实时原文预览的音频副本队列（只在预览开启时喂）
    preview_on = {"on": False}  # 预览是否消费音频：现有链路开始跑分段识别时才开
    preview_seen = {"text": False}  # 预览出过真实原文后，分段的占位 interim 不再刷屏

    _recent_finals = []  # 最近发出的定版句（去重用）：[(key, ts)]。引擎切换重放会把已认过的话再认一遍、存两条（2026-12-12 台式机实证：同一句 23:01:50/23:02:30 各存一条，流式版带空格、准头还不一样），这里拦掉。
    def _is_dup_final(text):
        """同一句（去空白后完全相同）在 30 秒内已发出过 → 视为重放重复，跳过。只拦长句（去空白后 ≥10 字），短句重复多为真重复。"""
        import re as _re
        key = _re.sub(r"\s+", "", text or "")
        if len(key) < 10:
            return False
        now = time.time()
        _recent_finals[:] = [(k, t) for (k, t) in _recent_finals if now - t < 30]
        if any(k == key for (k, t) in _recent_finals):
            print(f"[ASR] 去重：跳过 30 秒内重复的定版句：{(text or '')[:40]}")
            return True
        _recent_finals.append((key, now))
        return False

    from collections import deque

    replay_buf = deque(maxlen=240)  # 最近约 20 秒音频副本（每帧约 85ms）：引擎切换时补喂，防丢段
    failed_audio = []  # 分段识别失败的整段音频缓存（独立于帧队列，切流式时按小帧补发）

    async def browser_reader():
        # 只负责收手机来的音频/停止指令放进队列，识别侧断线重连不受影响
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    try:
                        if feed_legacy["on"]:
                            audio_q.put_nowait(msg["bytes"])
                        if use_gemini:
                            gemini_q.put_nowait(msg["bytes"])
                        if preview_on["on"]:
                            preview_q.put_nowait(msg["bytes"])
                        replay_buf.append(msg["bytes"])
                    except asyncio.QueueFull:
                        pass
                elif msg.get("text"):
                    try:
                        data = json.loads(msg["text"])
                    except Exception:
                        continue
                    if data.get("action") == "stop":
                        break
        except Exception:
            pass
        finally:
            state["stop"] = True
            try:
                audio_q.put_nowait(None)
            except asyncio.QueueFull:
                pass
            try:
                gemini_q.put_nowait(None)  # Gemini 泵收到结束标记后发 audioStreamEnd 收尾
            except asyncio.QueueFull:
                pass
            try:
                preview_q.put_nowait(None)  # 预览泵收到结束标记后收尾
            except asyncio.QueueFull:
                pass

    async def connect_ds():
        last_err = None
        for url in ASR_URLS:
            try:
                return await websockets.connect(
                    url,
                    additional_headers=headers,
                    max_size=None,
                    ping_interval=None,  # 百炼网关不回 WS ping，开着会误判超时断线（1011）
                    ping_timeout=None,
                    close_timeout=5,
                )
            except Exception as e:
                last_err = e
                print(f"[ASR] 连接失败 {url}: {e!r}")
        raise RuntimeError(f"识别服务连接失败：{last_err}")

    async def recognize_segment_local(pcm: bytes) -> str:
        """本地兜底识别：Cohere Transcribe 2（2026-12-15 用户定全换，Whisper 已退役）。
        整段 PCM 直接识别。失败抛异常，由上层熔断退避、云端链继续。"""
        if not _cohere_available():
            _local_asr_trip()
            raise RuntimeError("本地 Cohere 未安装（COHERE_PYTHON/COHERE_MODEL_DIR 不存在）")
        pcm = await asyncio.to_thread(_amplify_pcm, pcm)
        try:
            text = await asyncio.to_thread(_cohere_decode, pcm, lang)
        except Exception as e:
            _local_asr_trip()
            raise RuntimeError(f"本地识别失败：{e}")
        LOCAL_ASR_STATE["fails"] = 0  # 成功一次：退避清零
        return _clean_asr_text(text or "")

    def _encode_upload_audio(pcm: bytes):
        """PCM -> (mp3 字节, "mp3")；av 缺失/失败回退 (WAV 字节, "wav")。"""
        try:
            import av
            import io as _io
            buf = _io.BytesIO()
            container = av.open(buf, mode="w", format="mp3")
            stream = container.add_stream("libmp3lame", rate=16000)
            stream.bit_rate = 32000
            stream.layout = "mono"
            frame = av.AudioFrame(format="s16", layout="mono", samples=len(pcm) // 2)
            frame.sample_rate = 16000
            frame.planes[0].update(pcm)
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)
            container.close()
            return buf.getvalue(), "mp3"
        except Exception:
            import io as _io
            import wave as _wave
            bio = _io.BytesIO()
            with _wave.open(bio, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm)
            return bio.getvalue(), "wav"

    async def recognize_segment(pcm: bytes, engine: str = "bailian") -> str:
        """一整段 PCM 包成 WAV 走 HTTP 识别。engine="local" 走家里显卡的 Cohere Transcribe 2，默认百炼 qwen3-asr-flash。失败抛异常。"""
        if engine == "local":
            return await recognize_segment_local(pcm)
        pcm = await asyncio.to_thread(_amplify_pcm, pcm)
        import base64

        # 上传前压成 mp3 32kbps（2026-12-15）：9 秒段 WAV+base64 约 380KB，走星链上行
        # 发北京晚高峰屡屡写超时；mp3 约 48KB 小近十倍。台式机实测百炼收 mp3。
        # av 不可用时回退 WAV，不影响识别。
        audio_bytes, audio_fmt = await asyncio.to_thread(_encode_upload_audio, pcm)
        data_url = f"data:audio/{audio_fmt};base64," + base64.b64encode(audio_bytes).decode()

        def _post(with_opts):
            body = {
                "model": SEGMENT_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": data_url, "format": audio_fmt}}
                        ],
                    }
                ],
            }
            if with_opts:
                body["asr_options"] = {"language": lang, "enable_itn": True}
            # 快速失败（2026-12-15）：正常一段一两秒回，超时压到 20 秒且不重试——
            # 此前 60 秒超时+重试一次，请求挂住时后面段按序排队积压十几秒到两分钟，
            # 切 Azure 后积压连着涌出。判失败直接切 Azure，只影响这一段。
            return requests.post(
                MT_URL,
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=(5, 20),
            )

        resp = await asyncio.to_thread(_post, True)
        if resp.status_code != 200:
            resp2 = await asyncio.to_thread(_post, False)  # asr_options 不被认时去掉重试
            if resp2.status_code == 200:
                resp = resp2
            else:
                raise RuntimeError(f"HTTP {resp2.status_code}: {resp2.text[:300]}")
        data = resp.json()
        return _clean_asr_text(data["choices"][0]["message"]["content"] or "")  # 百炼兜底也过滤噪音套话

    async def segment_loop(engine: str = "bailian") -> str:
        """按停顿切段→逐段识别（engine 选本地/百炼）。返回 finished / failed。"""
        seg_q: asyncio.Queue = asyncio.Queue()
        seg_state = {"failed": None, "done": 0}  # done：已按序发出的段数，诊断行里和已切段数对照就是积压量（串行后防延迟越积越大）
        pending = {}  # seq -> pcm：已切出但还没识别完的段（失败切换时收进失败缓存用）
        seg_tasks = []  # 正在跑的识别任务（失败收尾时要先取消，防它们随后又发出译文与补发重复）
        tail = {"pcm": b""}  # 失败瞬间正在攒的那一段：最新，补发时排最后

        async def recognizer():
            # 本地最多 1 段在途：llama.cpp 两个请求共享一张显卡时，音频编码互相挤占，单段延迟翻倍、
            # 屡屡撞穿 15 秒超时（2026-11-25 实测：空卡状态下仍每 4-6 段必失败一次）；串行后每段独占显卡反而稳。
            # 云端（百炼）是 API 调用、不占本地显卡，保持 2 段并发。结果按段序号顺序发给页面
            sem = asyncio.Semaphore(1 if engine == "local" else 2)
            emit_lock = asyncio.Lock()
            results = {}
            emit_state = {"next": 0}

            async def emit_ready():
                async with emit_lock:
                    while emit_state["next"] in results:
                        cur = emit_state["next"]
                        text = results.pop(cur)
                        emit_state["next"] += 1
                        seg_state["done"] += 1
                        if text and not _is_dup_final(text):
                            try:
                                state["last_result"] = time.time()
                                await ws.send_json({"type": "final", "text": text})
                            except Exception:
                                pass
                        # 发出去之后才从 pending 删：没发出去的成功段（在等前序段）失败收尾时仍会按序补给下一个引擎，不丢句
                        pending.pop(cur, None)

            async def work(seq, pcm, seconds):
                async with sem:
                    try:
                        text = await recognize_segment(pcm, engine)
                    except Exception as e:
                        seg_state["failed"] = str(e)
                        print(f"[ASR] 分段识别失败（{engine}）：{e}")
                        # 失败段留在 pending、不写 results：发送停在失败段之前，它和之后的段都按序号补给下一个引擎，顺序不乱
                        return
                    if text:
                        print(f"[ASR] 片段（{engine}）{seconds:.1f} 秒 → {text}")
                    results[seq] = text or ""  # pending 等真正发出去时由 emit_ready 删
                    await emit_ready()

            seq = 0
            while True:
                item = await seg_q.get()
                if item is None:
                    break
                pcm, seconds = item
                pending[seq] = pcm
                seg_tasks.append(asyncio.create_task(work(seq, pcm, seconds)))
                seg_tasks[:] = [t for t in seg_tasks if not t.done()]  # 及时清掉已完成任务，防列表无限膨胀
                seq += 1
            if seg_tasks:
                await asyncio.gather(*seg_tasks, return_exceptions=True)
            await emit_ready()

        rec_task = asyncio.create_task(recognizer())
        buf = bytearray()
        speech_ms = 0.0
        silence_ms = 0.0
        total_ms = 0.0
        noise_floor = 80.0  # 环境噪音底初值（自适应阈值用，随非说话帧更新）。原 150：开局阈值被锚在 300，噪音底靠每帧 5% 的 EMA 要约 2-3 秒才降到位，远处小声说话的第一句可能被当静音（2026-11-25 外部审核指出后改 80：开局阈值 160、约 1.4 秒到位）。不设更低：吵闹环境开局噪音 RMS 若高于阈值会被当成说话、且噪音底只在非说话帧更新，会停不下来
        announced = False
        dbg_rx_ms = 0.0  # 诊断：本会话累计收到的音频时长/最大 RMS/切出段数（排查「收音没输出」用）
        dbg_max_rms = 0.0
        dbg_segs = 0
        dbg_dropped = 0  # 门控复查丢弃的低人声占比段数
        dbg_last_log_ms = 0.0
        ratio_valid = True  # 门控运行期掉线后，残缺的窗口统计不再用于复查
        run_pos = 0  # 门控复查 span 计数：自本段第一个说话帧起累计的「像人声」窗口/总窗口
        run_total = 0
        span_pos = 0  # 截至本段最后一个说话帧的 run 快照——占比只在「首个说话帧→最后说话帧」之间算
        span_total = 0
        in_span = False  # 本段是否已等到第一个说话帧（段前静默不进 span）
        gate = await asyncio.to_thread(_new_silero_gate)  # 语音门控：可用时用它判「有没有人声」，不用音量大小判（理由见 _SileroGate 处注释）；建门控放线程里，首次加载模型也不堵事件循环
        print(f"[ASR] 语音门控：{'Silero VAD（阈值 ' + str(_SILERO_THRESHOLD) + '）' if gate else '能量门限（Silero 不可用：模型文件或 onnxruntime 缺失）'}")
        try:
            while True:
                item = await audio_q.get()
                if item is None:
                    break
                if seg_state["failed"]:
                    buf.extend(item)  # 当前帧先收进缓冲再走，别丢这 0.1 秒
                    if buf:  # 不卡 300ms：已取出的音频都留给下一个引擎自己判断，防句首被截
                        tail["pcm"] = bytes(buf)  # 正在攒的最新一段：收尾时排在补发队列最后
                    return "failed"
                frame_ms = (len(item) // 2) / 16.0
                buf.extend(item)
                total_ms += frame_ms
                rms = _frame_rms(item)
                dbg_rx_ms += frame_ms
                if rms > dbg_max_rms:
                    dbg_max_rms = rms
                if dbg_rx_ms - dbg_last_log_ms >= 10000:
                    dbg_last_log_ms = dbg_rx_ms
                    print(f"[ASR] 诊断：已收 {dbg_rx_ms / 1000:.0f} 秒，最大 RMS {dbg_max_rms:.0f}，噪音底 {noise_floor:.0f}，阈值 {max(50.0, noise_floor * 2.0):.0f}，已切 {dbg_segs} 段，已出 {seg_state['done']} 段，已丢 {dbg_dropped} 段")
                threshold = max(50.0, noise_floor * 2.0)  # 自适应阈值：跟着环境噪音底走。原为 max(300, 底×3)：手机离声源远时整段 RMS 只有一两百（2026-11-24 实测 98–163、噪音底 22–38），300 的下限把真说话全程当静音、切出 0 段；且 3 倍系数下阈值被初始噪音底 150 锚在 450，信号拉不动。改 2 倍+下限 50：实测环境阈值约 50–76，说话帧 80–163 能过，偶发误切靠识别端的空结果/套话过滤兜底
                if gate is not None:
                    try:
                        is_speech = await asyncio.to_thread(gate.feed, item)
                        if is_speech:
                            if not in_span:
                                in_span = True
                                run_pos, run_total = gate.last_pos, gate.last_total
                            else:
                                run_pos += gate.last_pos
                                run_total += gate.last_total
                            span_pos, span_total = run_pos, run_total
                        elif in_span:
                            run_pos += gate.last_pos
                            run_total += gate.last_total
                    except Exception:
                        gate = None  # 门控运行期出错：本会话回退能量门限，别让它每帧反复抛错
                        ratio_valid = False  # 残缺的窗口统计不再用于复查
                        is_speech = rms > threshold
                else:
                    is_speech = rms > threshold
                if is_speech:
                    speech_ms += frame_ms
                    silence_ms = 0.0
                    if not announced:
                        announced = True
                        if not preview_seen["text"]:
                            try:
                                await ws.send_json({"type": "interim", "text": "正在听对方说话…"})
                            except Exception:
                                return "finished"
                else:
                    silence_ms += frame_ms
                    noise_floor = noise_floor * 0.95 + rms * 0.05  # 非说话帧持续更新噪音底
                # 停顿 0.7 秒且已说够 0.7 秒 → 切段；或满 9 秒强制切段
                # 原为 15 秒：电视声连续不断时段总是攒满上限，而本地转写满长段要 10 秒以上、撞穿超时被误杀（2026-11-25 实测）；缩到 9 秒后单段转写约 2-5 秒，超时留 15 秒余量，结果出得也更勤
                if (silence_ms >= 700 and speech_ms >= 300) or total_ms >= 9000:
                    # 门控复查（2026-11-25 车站实测后加）：单窗阈值拦不住铁轨声/广播混响这类零星蒙混的噪声，
                    # 但一整段里「像人声」的窗口占比上不去；低于下限的段直接丢弃，不送识别、不占识别队列。
                    # 门控不可用（能量门限）或运行期掉线时不复查，走老路。
                    drop_seg = False
                    if speech_ms >= 300 and gate is not None and ratio_valid:
                        r = (span_pos / span_total) if span_total else 0.0
                        if r < _SILERO_MIN_RATIO:
                            drop_seg = True
                            dbg_dropped += 1
                            print(f"[ASR] 门控复查：丢弃低人声占比段（占比 {r:.0%}，窗口 {span_pos}/{span_total}，时长 {total_ms / 1000:.1f} 秒）")
                    if speech_ms >= 300 and not drop_seg:
                        dbg_segs += 1
                        await seg_q.put((bytes(buf), total_ms / 1000.0))
                    if gate is not None:
                        gate.reset_ratio()
                    run_pos = run_total = span_pos = span_total = 0
                    in_span = False
                    buf = bytearray()
                    speech_ms = silence_ms = total_ms = 0.0
                    announced = False
            # 收尾：最后一段（同样过门控复查）
            if speech_ms >= 300 and buf:
                drop_tail = False
                if gate is not None and ratio_valid:
                    r = (span_pos / span_total) if span_total else 0.0
                    if r < _SILERO_MIN_RATIO:
                        drop_tail = True
                        dbg_dropped += 1
                        print(f"[ASR] 门控复查：丢弃低人声占比段（占比 {r:.0%}，窗口 {span_pos}/{span_total}，时长 {total_ms / 1000:.1f} 秒）")
                if not drop_tail:
                    dbg_segs += 1
                    await seg_q.put((bytes(buf), total_ms / 1000.0))
            print(f"[ASR] 诊断汇总：共收 {dbg_rx_ms / 1000:.1f} 秒音频，最大 RMS {dbg_max_rms:.0f}，切出 {dbg_segs} 段，丢弃 {dbg_dropped} 段")
            await seg_q.put(None)
            await rec_task
            return "failed" if seg_state["failed"] else "finished"
        finally:
            # 先取消还在跑的识别：防它们随后成功又发出译文，跟下面的补发重复
            for t in seg_tasks:
                t.cancel()
            if not rec_task.done():
                rec_task.cancel()
            # 失败切换时：还没识别完的积压段（识别中+排队中）音频收进失败缓存，切走时补发，不丢
            for pcm in list(pending.values()):
                failed_audio.append(pcm)
            pending.clear()
            while True:
                try:
                    item = seg_q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if item is None:
                    break
                failed_audio.append(item[0])
            if tail["pcm"]:
                failed_audio.append(tail["pcm"])  # 补发顺序：积压段（按序号）→ 排队段 → 正在攒的段，与说话顺序一致

    async def run_one_session():
        """流式备模式：跑一条百炼连接。返回 finished / failed / closed。"""
        task_id = uuid.uuid4().hex
        try:
            ds = await connect_ds()
            print("[ASR] 流式模式已连接")
        except Exception as e:
            state["failed"] = str(e)
            return "failed"

        model = ASR_MODELS[state["model_idx"]]
        params = {
            "format": "pcm",
            "sample_rate": 16000,
            "language_hints": [lang],
        }
        if model.startswith("paraformer"):
            params.update({
                "disfluency_removal_enabled": True,
                "semantic_punctuation_enabled": True,
                "inverse_text_normalization_enabled": True,
                "max_sentence_silence": 1000,
            })
        print(f"[ASR] 流式识别引擎：{model}")
        run_msg = {
            "header": {"action": "run-task", "task_id": task_id, "streaming": "duplex"},
            "payload": {
                "task_group": "audio",
                "task": "asr",
                "function": "recognition",
                "model": model,
                "parameters": params,
                "input": {},
            },
        }
        finish_msg = {
            "header": {"action": "finish-task", "task_id": task_id, "streaming": "duplex"},
            "payload": {"input": {}},
        }
        started = asyncio.Event()
        flush_done = asyncio.Event()
        outcome = {"kind": "closed"}
        last_interim = {"text": ""}  # 最近一条未定版的识别文本（收尾时兜底用）

        async def pump_results():
            try:
                async for raw in ds:
                    data = json.loads(raw)
                    header = data.get("header", {})
                    event = header.get("event")
                    if event == "task-started":
                        started.set()
                    elif event == "result-generated":
                        sentence = data.get("payload", {}).get("output", {}).get("sentence", {})
                        if sentence.get("heartbeat"):
                            continue
                        text = sentence.get("text", "")
                        if not text:
                            continue
                        if sentence.get("sentence_end"):
                            print(f"[ASR] 流式定版：{text}")
                            last_interim["text"] = ""
                            state["last_result"] = time.time()
                            if not _is_dup_final(text):
                                await ws.send_json({"type": "final", "text": text})
                        else:
                            last_interim["text"] = text
                            state["last_result"] = time.time()
                            await ws.send_json({"type": "interim", "text": text})
                    elif event == "task-failed":
                        state["failed"] = header.get("error_message") or header.get("error_code") or "识别失败"
                        print(f"[ASR] task-failed: {header}")
                        outcome["kind"] = "failed"
                        return
                    elif event == "task-finished":
                        if last_interim["text"]:
                            # 引擎收尾没给这句定版：用最后一条中间结果兜底，别整句丢掉
                            print(f"[ASR] 流式收尾兜底定版：{last_interim['text']}")
                            try:
                                if not _is_dup_final(last_interim["text"]):
                                    await ws.send_json({"type": "final", "text": last_interim["text"]})
                            except Exception:
                                pass
                            last_interim["text"] = ""
                        outcome["kind"] = "finished"
                        return
            except Exception as e:
                print(f"[ASR] 识别连接断开：{e!r}")
                outcome["kind"] = "closed"

        async def pump_audio():
            try:
                await asyncio.wait_for(started.wait(), timeout=10)
            except asyncio.TimeoutError:
                outcome["kind"] = "closed"
                return
            try:
                await asyncio.wait_for(flush_done.wait(), timeout=15)  # 先补发失败缓存，再发实时音频，防交错
            except asyncio.TimeoutError:
                pass
            while True:
                item = await audio_q.get()
                if item is None:
                    try:
                        await ds.send(json.dumps(finish_msg))
                    except Exception:
                        pass
                    return
                try:
                    await ds.send(item)
                except Exception:
                    outcome["kind"] = "closed"
                    return

        await ds.send(json.dumps(run_msg))
        t1 = asyncio.create_task(pump_results())

        async def flush_failed_audio():
            # 分段模式失败缓存的整段音频：切成小帧补发给流式识别（不塞回帧队列）
            try:
                if not failed_audio:
                    return
                try:
                    await asyncio.wait_for(started.wait(), timeout=10)
                except asyncio.TimeoutError:
                    return
                total = sum(len(p) for p in failed_audio)
                print(f"[ASR] 补发失败缓存音频 {total / 32000:.1f} 秒")
                chunks = list(failed_audio)
                failed_audio.clear()
                for pcm in chunks:
                    for i in range(0, len(pcm), 6400):
                        if state["stop"]:
                            return
                        try:
                            await ds.send(pcm[i:i + 6400])
                        except Exception:
                            return
                        await asyncio.sleep(0.02)
            finally:
                flush_done.set()

        t0 = asyncio.create_task(flush_failed_audio())
        t2 = asyncio.create_task(pump_audio())
        done, _pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
        if t2 in done and t1 not in done:
            # 音频侧先完（已发 finish-task）：等识别侧把最后一句吐完再收，最多 5 秒
            # 短句全靠收尾这一句，抢先取消就会整句丢失（PTT 表现为「没听清」）
            try:
                await asyncio.wait_for(asyncio.shield(t1), timeout=5)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
        for t in (t1, t2):
            if not t.done():
                t.cancel()
        if not t0.done():
            t0.cancel()
        try:
            await ds.close()
        except Exception:
            pass
        if state["stop"] and outcome["kind"] == "closed":
            return "finished"
        return outcome["kind"]

    async def _preview_session():
        """一条预览流式会话（2026-12-10 加）：只转发 interim 给页面看实时日文原文。
        绝不发 final、不碰 state（不改 failed/model_idx/last_result）、不触发兜底。
        返回 True=收到过预览文本，False=没收到就断了（调用方决定是否重连）。"""
        task_id = uuid.uuid4().hex
        try:
            ds = await connect_ds()
        except Exception as e:
            print(f"[预览] 连接失败：{type(e).__name__}")
            return False
        model = ASR_MODELS[0]  # 固定首选引擎，不动兜底链的 model_idx
        params = {"format": "pcm", "sample_rate": 16000, "language_hints": [lang]}
        if model.startswith("paraformer"):
            params.update({
                "disfluency_removal_enabled": True,
                "semantic_punctuation_enabled": True,
                "inverse_text_normalization_enabled": True,
                "max_sentence_silence": 1000,
            })
        run_msg = {
            "header": {"action": "run-task", "task_id": task_id, "streaming": "duplex"},
            "payload": {
                "task_group": "audio", "task": "asr", "function": "recognition",
                "model": model, "parameters": params, "input": {},
            },
        }
        finish_msg = {
            "header": {"action": "finish-task", "task_id": task_id, "streaming": "duplex"},
            "payload": {"input": {}},
        }
        started = asyncio.Event()
        outcome = {"kind": "closed"}
        got_text = {"n": 0}

        async def pump_results():
            try:
                async for raw in ds:
                    data = json.loads(raw)
                    header = data.get("header", {})
                    event = header.get("event")
                    if event == "task-started":
                        started.set()
                    elif event == "result-generated":
                        sentence = data.get("payload", {}).get("output", {}).get("sentence", {})
                        if sentence.get("heartbeat"):
                            continue
                        text = sentence.get("text", "")
                        if not text:
                            continue
                        if sentence.get("sentence_end"):
                            continue  # 预览不发 final：定版句由分段识别出，绝不重复
                        got_text["n"] += 1
                        preview_seen["text"] = True  # 出过真实原文：占位 interim 此后不再刷屏
                        try:
                            await ws.send_json({"type": "interim", "text": text})
                        except Exception:
                            return
                    elif event == "task-failed":
                        print(f"[预览] task-failed：{header.get('error_message') or header.get('error_code')}")
                        outcome["kind"] = "failed"
                        return
                    elif event == "task-finished":
                        outcome["kind"] = "finished"
                        return
            except Exception as e:
                print(f"[预览] 识别连接断开：{type(e).__name__}")
                outcome["kind"] = "closed"

        async def pump_audio():
            try:
                await asyncio.wait_for(started.wait(), timeout=10)
            except asyncio.TimeoutError:
                outcome["kind"] = "closed"
                return
            while True:
                item = await preview_q.get()
                if item is None:
                    try:
                        await ds.send(json.dumps(finish_msg))
                    except Exception:
                        pass
                    return
                try:
                    await ds.send(item)
                except Exception:
                    outcome["kind"] = "closed"
                    return

        try:
            await ds.send(json.dumps(run_msg))
        except Exception as e:
            print(f"[预览] 发送 run-task 失败：{type(e).__name__}")
            try:
                await ds.close()
            except Exception:
                pass
            return False
        t1 = asyncio.create_task(pump_results())
        t2 = asyncio.create_task(pump_audio())
        try:
            done, _pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            if t2 in done and t1 not in done:
                # 音频侧先完（已发 finish-task）：等识别侧把最后一句吐完再收，最多 5 秒
                try:
                    await asyncio.wait_for(asyncio.shield(t1), timeout=5)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass
        finally:
            for t in (t1, t2):
                if not t.done():
                    t.cancel()
            try:
                await ds.close()
            except Exception:
                pass
        return got_text["n"] > 0

    async def preview_loop():
        """实时原文预览主循环：与分段识别并行跑流式会话，只出 interim。
        出错静默重连（收到过文本后断开立即重连；连续失败 5 次后放弃，分段识别不受影响）。"""
        fails = 0
        while not state["stop"]:
            try:
                ok = await _preview_session()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                print(f"[预览] 会话异常：{type(e).__name__}")
                ok = False
            if state["stop"]:
                return
            if ok:
                fails = 0
                await asyncio.sleep(1)
            else:
                fails += 1
                if fails >= 5:
                    print("[预览] 连续失败 5 次，不再重连（分段识别不受影响）")
                    return
                await asyncio.sleep(2)

    async def run_gemini_session() -> str:
        """Gemini Live Translate 会话（2026-12-10 加）：语音进、中文语音出，只取翻译文本当字幕。
        返回 finished（用户已停）/ failed（连接失败）/ rate_limited（429 限速）。
        Key 只放 WebSocket URL 的 key 参数，任何日志都不打印 URL 或异常原文（异常里可能带 URL）。
        转录按增量累积（与官方示例一致）；若实测出现重复文本，改按 startOffset/endOffset 去重。"""
        import base64

        if not GEMINI_API_KEY:
            return "failed"
        resume = {"handle": None}  # 会话恢复句柄：服务端下发；10 分钟断连后重连时带上

        async def _connect():
            """建一个 Live 会话（连接 + setup），失败返回 (None, None)。定期重启时复用。"""
            try:
                gs = await websockets.connect(
                    GEMINI_WS_URL + "?key=" + GEMINI_API_KEY,
                    max_size=None,
                    ping_interval=None,  # 百炼网关不回 WS ping；Google 端同样不依赖客户端 ping 探活，关掉防误判
                    ping_timeout=None,
                    close_timeout=5,
                )
            except Exception as e:
                print(f"[Gemini] 连接失败：{type(e).__name__}")
                return None, None
            setup_ok = asyncio.Event()
            try:
                setup = {
                    "model": GEMINI_MODEL,
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "translationConfig": {"targetLanguageCode": "zh", "echoTargetLanguage": False},
                    },
                    "inputAudioTranscription": {},
                    "outputAudioTranscription": {},
                    "sessionResumption": {"handle": resume["handle"]} if resume["handle"] else {},
                }
                await gs.send(json.dumps({"setup": setup}))
            except Exception:
                print("[Gemini] 建会话失败")
                try:
                    await gs.close()
                except Exception:
                    pass
                return None, None
            return gs, setup_ok

        turn = {"src": "", "src_interim": "", "dst": ""}  # 本轮累计的原文/原文中间版/译文（turnComplete 时成对发出）
        pump_buf = bytearray()  # 泵的未满块音频缓存：跨定期重启共享，重启时半块音频不丢

        async def _flush_turn(tag):
            """把本轮已累计的原文/译文作为 gemini_pair 发出（所有退出路径 + 定期重启的共用出口）。
            只有 src 和 dst 都非空时才发；发完才清状态——发不出去（turn 还没攒全）时不清，
            留给新会话继续攒，迟到的 turnComplete 到时 turn 为空，不会重复发。
            发送失败（手机连接已死）时记日志、不抛错，调用方照常收尾。返回是否发出。"""
            src = _clean_asr_text(turn["src"] or turn["src_interim"])
            dst = (turn["dst"] or "").strip()
            if not src or not dst:
                return False
            turn["src"] = ""
            turn["src_interim"] = ""
            turn["dst"] = ""
            state["last_result"] = time.time()
            try:
                await ws.send_json({"type": "gemini_pair", "src": src, "dst": dst})
            except Exception:
                print(f"[Gemini] 补发失败（{tag}），本轮墙丢失：src {len(src)} 字 / dst {len(dst)} 字，头：{src[:40]}")
                return False
            print(f"[Gemini] {src} → {dst}（{tag}补发）")
            return True

        async def _recv(gs, setup_ok):
            try:
                async for raw in gs:
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        continue
                    if "setupComplete" in msg:
                        setup_ok.set()
                        print("[Gemini] 会话已建立")
                        continue
                    if "goAway" in msg:
                        print("[Gemini] 服务端 GoAway，准备重连")
                        return "goaway"
                    if "sessionResumptionUpdate" in msg:
                        h = (msg.get("sessionResumptionUpdate") or {}).get("newHandle")
                        if h:
                            resume["handle"] = h
                        continue
                    if "error" in msg:
                        err = msg.get("error") or {}
                        print(f"[Gemini] 服务端错误：{err.get('status') or err.get('code')}")
                        if err.get("code") == 429 or err.get("status") == "RESOURCE_EXHAUSTED":
                            return "rate_limited"
                        return "failed"
                    sc = msg.get("serverContent") or {}
                    if not sc:
                        continue
                    it = sc.get("inputTranscription") or {}
                    if it.get("text"):
                        turn["src"] += it["text"]
                    iit = sc.get("interimInputTranscription") or {}
                    if iit.get("text"):
                        turn["src_interim"] = iit["text"]
                        try:
                            await ws.send_json({"type": "gemini_interim", "text": iit["text"]})
                        except Exception:
                            return "closed"
                    ot = sc.get("outputTranscription") or {}
                    if ot.get("text"):
                        turn["dst"] += ot["text"]
                        try:
                            await ws.send_json({"type": "gemini_interim", "text": turn["dst"]})
                        except Exception:
                            return "closed"
                    if sc.get("turnComplete"):
                        src = _clean_asr_text(turn["src"] or turn["src_interim"])  # 复用现有清洗（去套话/语气词/复读）
                        dst = (turn["dst"] or "").strip()
                        turn["src"] = ""
                        turn["src_interim"] = ""
                        turn["dst"] = ""
                        if src and dst:
                            state["last_result"] = time.time()
                            print(f"[Gemini] {src} → {dst}")
                            try:
                                await ws.send_json({"type": "gemini_pair", "src": src, "dst": dst})
                            except Exception:
                                return "closed"
            except websockets.exceptions.ConnectionClosed as e:
                reason = str(getattr(e, "reason", "") or "")
                print(f"[Gemini] 连接关闭：code={e.code} reason={reason}")  # reason 是服务端原话，不含 Key，照打方便排障
                if e.code == 1011 and ("429" in reason or "RESOURCE_EXHAUSTED" in reason):
                    return "rate_limited"
                return "closed"
            except Exception as e:
                print(f"[Gemini] 接收失败：{type(e).__name__}")
                return "closed"
            return "closed"

        async def _pump(gs, setup_ok):
            try:
                await asyncio.wait_for(setup_ok.wait(), timeout=10)  # 等 setupComplete 再发音频
            except asyncio.TimeoutError:
                return
            while True:
                item = await gemini_q.get()
                if item is None:
                    try:
                        await gs.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}}))
                    except Exception:
                        pass
                    return
                pump_buf.extend(item)
                while len(pump_buf) >= 3200:  # 100ms 一块（16kHz 单声道 16-bit）
                    chunk = bytes(pump_buf[:3200])
                    del pump_buf[:3200]  # 原地删块：pump_buf 跨重启共享，不能重绑
                    try:
                        await gs.send(json.dumps({"realtimeInput": {"audio": {"mimeType": "audio/pcm", "data": base64.b64encode(chunk).decode()}}}))
                    except Exception:
                        return

        # 会话循环：定期重启时重建会话，录音不中断；正常收尾/失败时跳出
        outcome = "closed"
        while True:
            gs, setup_ok = await _connect()
            if gs is None:
                return "failed"
            t_recv = asyncio.create_task(_recv(gs, setup_ok))
            t_pump = asyncio.create_task(_pump(gs, setup_ok))
            session_start = time.time()
            restarted = False
            try:
                while True:
                    remaining = GEMINI_SESSION_RESTART_AFTER - (time.time() - session_start)
                    if remaining <= 0:
                        if turn["src"] or turn["src_interim"] or turn["dst"]:
                            await _flush_turn("定期重启")
                            turn["src_interim"] = ""  # 临时预览清掉，src/dst 留给新会话继续攒
                            restarted = True
                            break
                        session_start = time.time()  # 静默中 turn 为空：不重启，只重置计时
                        continue
                    done, _pending = await asyncio.wait(
                        {t_recv, t_pump}, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
                    )
                    if done:
                        break
                if not restarted:
                    if t_pump in done and t_recv not in done:
                        # 音频侧先完（用户已停）：等识别侧把最后一句吐完再收，最多 3 秒
                        try:
                            await asyncio.wait_for(asyncio.shield(t_recv), timeout=3)
                        except asyncio.TimeoutError:
                            # turnComplete 在 3 秒内没到：直接把本轮累计的原文/译文当成对字幕发出，
                            # 否则 PTT 下最后一句永远没有 gemini_pair；先清状态防迟到的 turnComplete 重复发
                            await _flush_turn("turnComplete 超时")
                        except asyncio.CancelledError:
                            pass
            finally:
                # 兜底（2026-12-10）：任何退出路径——任务被取消、WS 断开/GoAway/限速、异常——
                # 都先把本轮未发出的墙补发出去，否则连续说话攒了几分钟的翻译会整段丢失；
                # _flush_turn 只有 src/dst 齐全才发、发完才清，迟到的 turnComplete 到时 turn 为空，不会重复发；
                # 屏蔽取消，保证补发能完成（ws_asr 收尾会等它，最多 3 秒）
                for t in (t_recv, t_pump):
                    if not t.done():
                        t.cancel()
                try:
                    await asyncio.shield(_flush_turn("退出"))
                except asyncio.CancelledError:
                    pass
                try:
                    await gs.close()
                except Exception:
                    pass
            if restarted:
                if state["stop"]:
                    return "finished"
                continue
            if t_recv.done() and not t_recv.cancelled():
                try:
                    outcome = t_recv.result() or "closed"
                except Exception:
                    outcome = "closed"
            break
        if outcome == "rate_limited":
            GEMINI_STATE["fails"] += 1
            GEMINI_STATE["skip_until"] = time.time() + 60  # 429 冷却 60 秒，期间不再重连
            print("[Gemini] 限速 429，冷却 60 秒")
        if state["stop"]:
            return "finished"
        if outcome in ("goaway", "closed"):
            return "failed"
        return outcome

    async def run_azure_session():
        """Azure 只做识别（语音→文字），翻译走 DeepL 链路。返回 finished / failed / closed。"""
        try:
            import azure.cognitiveservices.speech as speechsdk
        except Exception as e:
            state["failed"] = f"Azure SDK 未安装：{e}"
            print(f"[ASR] Azure SDK 未安装：{e!r}")
            return "failed"
        loop = asyncio.get_running_loop()
        evt_q: asyncio.Queue = asyncio.Queue()

        def push_evt(item):
            loop.call_soon_threadsafe(evt_q.put_nowait, item)

        try:
            cfg = speechsdk.SpeechConfig(subscription=AZURE_KEY, region=AZURE_REGION)
            cfg.speech_recognition_language = {"ja": "ja-JP", "zh": "zh-CN"}.get(lang, "ja-JP")
            cfg.set_property(speechsdk.PropertyId.Speech_SegmentationSilenceTimeoutMs, "600")  # 停顿 0.6 秒就断句出结果，少等一层
            stream_format = speechsdk.audio.AudioStreamFormat(
                samples_per_second=16000, bits_per_sample=16, channels=1
            )
            push_stream = speechsdk.audio.PushAudioInputStream(stream_format)
            audio_cfg = speechsdk.audio.AudioConfig(stream=push_stream)
            rec = speechsdk.SpeechRecognizer(speech_config=cfg, audio_config=audio_cfg)
        except Exception as e:
            state["failed"] = str(e)
            print(f"[ASR] Azure 初始化失败：{e!r}")
            return "failed"

        def on_recognizing(e):
            try:
                if e.result.text:
                    push_evt({"type": "interim", "text": e.result.text})
            except Exception:
                pass

        def on_recognized(e):
            try:
                if e.result.reason == speechsdk.ResultReason.RecognizedSpeech and e.result.text:
                    push_evt({"type": "final", "text": e.result.text})
            except Exception:
                pass

        def on_canceled(e):
            push_evt({"type": "end", "details": getattr(e, "error_details", "") or ""})

        def on_stopped(e):
            push_evt({"type": "end", "details": ""})

        rec.recognizing.connect(on_recognizing)
        rec.recognized.connect(on_recognized)
        rec.canceled.connect(on_canceled)
        rec.session_stopped.connect(on_stopped)
        outcome = {"kind": "closed"}
        t_start = time.time()  # 本次 Azure 兜底的起点：跑满 60 秒且本地熔断已过，就在停顿处切回本地

        async def forward_results():
            while True:
                item = await evt_q.get()
                if item["type"] in ("interim", "final"):
                    state["last_result"] = time.time()  # 静默自动关收音的活动计时
                if item["type"] == "end":
                    if item.get("details"):
                        print(f"[ASR] Azure 出错结束：{item['details']}")
                        state["failed"] = item["details"]
                        outcome["kind"] = "failed"
                    return
                if item["type"] == "final":
                    if _is_filler_only(item["text"].strip(" 。、，,.!?！？…・「」")):
                        continue  # 纯语气词段不发给手机（与本地/百炼路径的 _clean_asr_text 同一口径）
                    if _is_dup_final(item["text"]):
                        continue
                    print(f"[Azure识别] {item['text']}")
                try:
                    await ws.send_json(item)
                except Exception:
                    return

        async def pump_audio_azure():
            while True:
                item = await audio_q.get()
                if item is None:
                    # 关流后不立刻停：等 Azure 把最后的话识别完（防收尾丢句）
                    try:
                        push_stream.close()
                    except Exception:
                        pass
                    return
                try:
                    push_stream.write(item)
                except Exception:
                    return
                # 本地兜底期满：跑够 60 秒、熔断已过、对方停顿 1.5 秒以上 → 收尾切回本地（不切断半句话）
                if (not ptt_mode and LOCAL_ASR_URL and time.time() - t_start > 60
                        and time.time() >= LOCAL_ASR_STATE["skip_until"]
                        and time.time() - state["last_result"] > 1.5):
                    outcome["kind"] = "retry_local"
                    try:
                        push_stream.close()
                    except Exception:
                        pass
                    return

        try:
            await asyncio.to_thread(rec.start_continuous_recognition)  # 同步 SDK 调用别堵事件循环（停顿时会冻结所有手机连接）
        except Exception as e:
            state["failed"] = str(e)
            print(f"[ASR] Azure 启动失败：{e!r}")
            return "failed"
        t1 = asyncio.create_task(forward_results())
        t2 = asyncio.create_task(pump_audio_azure())
        done, _pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
        if t2 in done and t1 not in done:
            # 音频已停：最多再等 6 秒收尾结果，超时才强制结束
            try:
                await asyncio.wait_for(asyncio.shield(t1), timeout=6)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
        for t in (t1, t2):
            if not t.done():
                t.cancel()
        try:
            await asyncio.to_thread(rec.stop_continuous_recognition)  # 同上：停止最长要等几秒收尾
        except Exception:
            pass
        if state["stop"] and outcome["kind"] == "closed":
            return "finished"
        return outcome["kind"]

    async def ptt_loop(engine: str = "bailian") -> str:
        """按住说话专用：不切段、不卡静音阈值，整段攒完一次性识别，短句也不会被吞。engine 选本地/百炼。"""
        buf = bytearray()
        while True:
            item = await audio_q.get()
            if item is None:
                break
            buf.extend(item)
        if len(buf) < 3200:  # 不到 0.1 秒，视为空按
            return "finished"
        try:
            text = await recognize_segment(bytes(buf), engine)
        except Exception as e:
            state["failed"] = str(e)
            print(f"[ASR] PTT 整段识别失败：{e}，音频存回回放缓冲，交给流式兜底")
            # 整段音频切成小帧存回 replay_buf：紧接着的 inject_replay 才有东西可注，流式兜底不是空转。
            # 这里先不给页面报错：兜底还可能成功，真全军覆没时调度尾部会统一报错。
            replay_buf.clear()
            for i in range(0, len(buf), 6400):
                replay_buf.append(bytes(buf[i:i + 6400]))
            return "failed"
        if text:
            print(f"[ASR] PTT 整段 {len(buf) / 32000:.1f} 秒 → {text}")
            try:
                if not _is_dup_final(text):
                    await ws.send_json({"type": "final", "text": text})
            except Exception:
                pass
        else:
            try:
                # 识别没报错但返回空（没听清）：也要明确告诉页面，别让用户对着空气等
                await ws.send_json({"type": "error", "message": "没听清，请再按住说一次"})
            except Exception:
                pass
        return "finished"

    def inject_replay():
        # 兜底切换前先掏空队列再注入回放：残留帧与回放帧混排会重复错序；
        # 若收音已结束（不会再来结束标记），注入后自己补一个 None，防下游死等卡住。
        # 三个切换点（Azure→整段、整段→流式、Azure→分段）共用这一份，别在各处复制改版。
        while True:
            try:
                audio_q.get_nowait()
            except asyncio.QueueEmpty:
                break
        if replay_buf:
            for f in list(replay_buf):
                try:
                    audio_q.put_nowait(f)
                except asyncio.QueueFull:
                    break
            if not ptt_mode:
                replay_buf.clear()  # PTT 保留不清：一句话只有几秒，本地→Azure→百炼 每层都要能拿到完整一句
        if state["stop"]:
            try:
                audio_q.put_nowait(None)
            except asyncio.QueueFull:
                pass

    def inject_failed_audio():
        # 本地分段失败 → 切 Azure 专用：只补发没识别成功的段（failed_audio），不重放 replay_buf
        # （缓冲里最近几十秒大多已被本地识别翻译过，全重放会出重复译文还多扣 DeepL 字数）。
        # 顺序：先掏空队列把新音频暂存 → 注入失败段（更旧）→ 清失败缓存和回放缓冲 → 把新音频按原序放回。
        rest = []
        while True:
            try:
                rest.append(audio_q.get_nowait())
            except asyncio.QueueEmpty:
                break
        for pcm in failed_audio:
            for i in range(0, len(pcm), 6400):
                try:
                    audio_q.put_nowait(pcm[i:i + 6400])
                except asyncio.QueueFull:
                    break
        failed_audio.clear()
        replay_buf.clear()
        for it in rest:
            try:
                audio_q.put_nowait(it)
            except asyncio.QueueFull:
                break
        if state["stop"] and None not in rest:
            try:
                audio_q.put_nowait(None)
            except asyncio.QueueFull:
                pass

    async def _gemini_dual_loop():
        """双跑对比：Gemini 与现有链路并行；Gemini 常驻（2026-12-12 用户定）——
        断线/限速后一直重连，直到用户停止收音才退出；现有链路始终并行，不受影响，两边互相补足。"""
        _fails = 0
        _notified_rate = False
        while not state["stop"]:
            _kind = await run_gemini_session()
            if _kind == "finished" or state["stop"]:
                return
            if _kind == "rate_limited":
                # 限速是暂时的（429 冷却 60 秒）：等 60 秒再连；只通知用户一次，之后静默重试
                if not _notified_rate:
                    _notified_rate = True
                    try:
                        await ws.send_json({"type": "chain", "chain": "legacy", "reason": "Gemini 限速，60 秒后自动重连"})
                    except Exception:
                        pass
                print("[Gemini] 限速，60 秒后重连…")
                await asyncio.sleep(60)
                continue
            _fails += 1
            _wait = min(2 * _fails, 10)  # 2/4/6/8/10 秒退避，封顶 10 秒
            print(f"[Gemini] 第 {_fails} 次连接失败，{_wait} 秒后重连…")
            await asyncio.sleep(_wait)

    reader = asyncio.create_task(browser_reader())

    async def session_guard():
        # 访客识别时长到每日上限 → 收尾（额度类判断只信服务器）。
        # 静默自动关收音改由页面计时：页面跨连接重建不归零，服务器按连接算会误判。
        while not state["stop"]:
            await asyncio.sleep(15)
            if guest and guest_asr_budget_left() - (time.time() - conn_t0) <= 0:
                try:
                    await ws.send_json({"type": "error", "message": "访客今日识别时长已用完"})
                except Exception:
                    pass
                break
        state["stop"] = True
        try:
            audio_q.put_nowait(None)
        except asyncio.QueueFull:
            pass

    guard = asyncio.create_task(session_guard())
    try:
        gemini_task = None
        preview_task = None
        if use_gemini:
            if chain_mode == "gemini":
                # 主用：先跑 Gemini，最多重连两次；还连不上就切现有链路
                _gkind = "failed"
                for _attempt in range(3):
                    if state["stop"]:
                        _gkind = "finished"
                        break
                    _gkind = await run_gemini_session()
                    if _gkind in ("finished", "rate_limited"):
                        break
                    if _attempt < 2:
                        print(f"[Gemini] 第 {_attempt + 1} 次连接失败，2 秒后重连…")
                        await asyncio.sleep(2)
                    else:
                        print("[Gemini] 第 3 次连接失败，不再重连")
                if _gkind in ("failed", "rate_limited") and not state["stop"]:
                    try:
                        await ws.send_json({"type": "chain", "chain": "legacy", "reason": "Gemini 限速，已切回现有链路" if _gkind == "rate_limited" else "Gemini 断线，已切回现有链路"})
                    except Exception:
                        pass
                    feed_legacy["on"] = True
                    inject_replay()  # 把 Gemini 期间最后约 20 秒音频补给现有链路，防丢句
                    print("[Gemini] 已切回现有链路")
                # _gkind == "finished" 即用户已停：下面现有链路的 if not state["stop"] 会直接跳过，不用另处理
            else:  # dual：Gemini 与现有链路并行跑
                gemini_task = asyncio.create_task(_gemini_dual_loop())
        kind = "failed"
        azure_tried = False
        local_tried = False
        bailian_tried = False
        while True:
            # 2026-12-12 用户定：识别顺序改为 百炼分段 → Azure → 本地 Cohere。
            # Azure（云端）比本地快且准，尤其笔记本本地只有 1 倍速；本地只作最后兜底。
            # Azure 兜底满 60 秒且熔断已过会返回 retry_local，绕回来重进主引擎。
            if preview_task is None and not ptt_mode and feed_legacy["on"] and PREVIEW_ENABLED:
                # 实时原文预览：分段识别开始跑就并行开一条流式会话，只出 interim 看原文
                preview_on["on"] = True
                preview_task = asyncio.create_task(preview_loop())
            if not state["stop"]:
                bailian_tried = True
                if ptt_mode:
                    print("[ASR] PTT 云端整段识别（百炼）")
                    kind = await ptt_loop("bailian")
                else:
                    print("[ASR] 云端分段识别模式（百炼）")
                    kind = await segment_loop("bailian")
            if (ptt_mode or not state["stop"] or failed_audio) and AZURE_KEY and kind != "finished":  # 关收音瞬间前一引擎刚失败：失败缓存里还有没识别的话，也要交给 Azure  # PTT 松手后 stop 已为 True，仍要让 Azure 兜底
                azure_tried = True
                if local_tried or bailian_tried:
                    # PTT 重放整句没问题；常开收音只补没识别成功的段，防已翻译的话被 Azure 再识别一遍
                    inject_replay() if ptt_mode else inject_failed_audio()
                print("[ASR] Azure 识别模式（翻译走 DeepL 链路）")
                while True:  # 至少跑一次：PTT 松手后 stop 已为 True，原 while not stop 会整段跳过
                    kind = await run_azure_session()
                    if kind in ("finished", "failed", "retry_local") or state["stop"]:
                        break
                    print("[ASR] 2 秒后自动重连…")
                    await asyncio.sleep(2)
            if kind == "failed" and LOCAL_ASR_URL and not state["stop"] and time.time() >= LOCAL_ASR_STATE["skip_until"]:
                # Azure 也失败 → 本地 Cohere 最后兜底：只补没识别成功的段，不重放已翻译的
                local_tried = True
                inject_replay() if ptt_mode else inject_failed_audio()
                if ptt_mode:
                    print("[ASR] PTT 本地整段识别（Cohere Transcribe 2）")
                    kind = await ptt_loop("local")
                else:
                    print("[ASR] 本地分段识别模式（Cohere Transcribe 2）")
                    kind = await segment_loop("local")
            if kind != "retry_local" or state["stop"]:
                break
            print("[ASR] 本地识别熔断已过，切回云端分段…")
        if ptt_mode and kind != "finished":
            # 前面引擎没接住时：再整段识别一次（qwen3-asr-flash，识别准），流式只作最后手段
            if azure_tried or local_tried or bailian_tried:
                inject_replay()  # 前面引擎已消费的音频补回，整段识别能听到完整一句
            kind = await ptt_loop("bailian")
            if kind != "finished":
                print("[ASR] PTT 整段不可用，改流式兜底…")
                try:
                    await ws.send_json({"type": "reset_text"})  # 清掉已累积的半句，防和流式结果重复
                except Exception:
                    pass
                inject_replay()
                kind = await run_one_session()
        if kind == "failed" and (not state["stop"] or failed_audio):  # 同上：已停止但还有没识别的音频，照样交给百炼
            print("[ASR] 百炼分段再试一次…")
            # 前面引擎没走过 Azure 时只补未识别成功的段（同 BUG1）；走过 Azure 则照常重放它消费的音频
            inject_failed_audio() if ((local_tried or bailian_tried) and not azure_tried) else inject_replay()
            kind = await segment_loop("bailian")
        if kind == "failed" and not state["stop"]:
            print("[ASR] 分段模式不可用，切回流式模式…")
            while not state["stop"]:
                kind = await run_one_session()
                if kind == "failed":
                    if state["model_idx"] < len(ASR_MODELS) - 1:
                        print(f"[ASR] {ASR_MODELS[state['model_idx']]} 不可用，自动换下一个引擎…")
                        state["model_idx"] += 1
                        state["failed"] = None
                        continue
                    try:
                        await ws.send_json({"type": "error", "message": f"识别服务出错：{state['failed']}"})
                    except Exception:
                        pass
                    break
                if kind == "finished" or state["stop"]:
                    break
                print("[ASR] 2 秒后自动重连…")
                await asyncio.sleep(2)
        if ptt_mode and kind != "finished":
            # 所有引擎都没接住：明确报错，别让页面误报「没听清」
            try:
                await ws.send_json({"type": "error", "message": f"识别失败：{state['failed'] or '识别服务都不可用'}"})
            except Exception:
                pass
    finally:
        reader.cancel()
        guard.cancel()
        if preview_task is not None and not preview_task.done():
            preview_task.cancel()
        if gemini_task is not None and not gemini_task.done():
            # 竞态修复（2026-12-10）：Gemini 的 turnComplete 在音频结束之后最多约 3 秒才到，
            # 直接 cancel 会丢掉最后一对 gemini_pair（PTT 下每句都丢）；先等它自然收尾，最多 5 秒
            try:
                await asyncio.wait_for(asyncio.shield(gemini_task), timeout=5)
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                gemini_task.cancel()
                raise
            if not gemini_task.done():
                gemini_task.cancel()
                # 取消后等它收尾（run_gemini_session 的 finally 会先把未发出的墙补发出来），
                # 最多 3 秒；等补发完成再发 done、关连接，否则补发可能撞上 ws.close() 丢掉
                await asyncio.wait({gemini_task}, timeout=3)
        if guest:
            guest_asr_add(time.time() - conn_t0)
        try:
            await ws.send_json({"type": "done"})
        except Exception:
            pass
        try:
            await ws.close()
        except Exception:
            pass
    print("[ASR] 会话结束")


if __name__ == "__main__":
    import uvicorn

    print(f"百炼 Key（云端识别主用）：{'已加载（' + str(len(API_KEY)) + ' 个字符）' if API_KEY else '未加载！请检查 .env 里的 DASHSCOPE_API_KEY'}")
    if LOCAL_ASR_URL:
        print("本地识别（Cohere Transcribe 2 兜底，独立子进程）：首次兜底时加载模型（cuda/fp16）")
    else:
        print("本地识别：未启用（.env 的 LOCAL_ASR_URL 为空）")
    try:
        tags = HTTP.get("http://localhost:11434/api/tags", timeout=2).json()
        names = [m.get("name", "") for m in tags.get("models", [])]
        print(f"本地兜底模型：{OLLAMA_MODEL + ' 已就绪' if OLLAMA_MODEL in names else '未在 Ollama 中找到 ' + OLLAMA_MODEL + '（兜底翻译不可用，先 ollama pull）'}")
    except Exception:
        print("本地兜底模型：Ollama 没在运行（兜底翻译不可用）")
    print(f"DeepL Key：{'已加载' if DEEPL_KEY else '未填（翻译走兜底链）'}")
    print(f"Azure Key：{'已加载' if AZURE_KEY else '未填（Azure 识别不可用）'}，区域：{AZURE_REGION}")
    print(f"Gemini Key：{'已加载' if GEMINI_API_KEY else '未填（Gemini 链路不可用）'}")
    print(f"访问码：{'已启用' if ACCESS_CODE else '未设置（在 .env 加一行 ACCESS_CODE=你的访问码 启用）'}")
    print(f"访客码：{'已启用（房间/历史隔离，每日上限 ' + str(GUEST_DAILY_TRANSLATE) + ' 句）' if GUEST_CODE else '未设置（在 .env 加一行 GUEST_CODE=临时码 可启用）'}")
    print(f"额外码：{'已启用 ' + str(len(EXTRA_CODES)) + ' 个（每个码一个独立房间，无每日上限）' if EXTRA_CODES else '未设置（在 .env 加一行 EXTRA_CODES=码1,码2 可启用）'}")
    print(f"打开浏览器访问 http://localhost:{PORT}")
    uvicorn.run(app, host="127.0.0.1", port=PORT, access_log=False)  # 只经 Tailscale Serve 反代访问：绑本机即可，局域网直连不进来；关访问日志防 ?code= 访问码落盘
