# -*- coding: utf-8 -*-
"""
AI阅读助手 — Flask 主程序

功能概览：
1. 根路由 `/` 返回单页 `index.html`
2. `POST /process`：抓取 URL 正文、清洗文本，调用大模型生成摘要/大纲/思维导图
3. `POST /chat`：基于最近一次分析的全文做问答（Session 存全文，避免超大 JSON）

运行：在项目根目录执行 `python app.py`，浏览器访问 http://127.0.0.1:5000
"""

from __future__ import annotations

import json
import io
import os
import re
from typing import Any

import requests
import trafilatura
from bs4 import BeautifulSoup
from flask import Flask, jsonify, render_template, request, session

# -----------------------------------------------------------------------------
# Flask 应用与 Session（用于在服务端保存「最近一次」清洁正文，供 /chat 使用）
# -----------------------------------------------------------------------------
app = Flask(__name__)
# session 签名密钥：生产环境务必改为随机长字符串，并勿提交到公开仓库
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-ai-reading-assistant-change-me")
# 会话 cookie 仅在同站点发送，降低 CSRF 面（本示例为本地演示）
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


# -----------------------------------------------------------------------------
# DeepSeek API 配置
# -----------------------------------------------------------------------------
# API Key：
# - 强烈建议仅通过环境变量 DEEPSEEK_API_KEY 注入，不要将真实 Key 提交到 Git。
# - 以下为便于本地演示的占位默认值；若环境变量未设置则使用该值（按你的要求写在代码里）。
# ⚠️ 若项目会公开，请立即在 DeepSeek 控制台轮换密钥，并改用环境变量。
DEEPSEEK_API_KEY = os.environ.get(
    "DEEPSEEK_API_KEY",
    "sk-e96b5500d25f4ae58d63fa3300670229",
)
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
# deepseek-chat 对应 DeepSeek-V3 对话能力（以官方文档为准）
DEEPSEEK_MODEL = "deepseek-chat"


def ask_ai_with_text(prompt: str, text: str) -> str:
    """
    调用 DeepSeek Chat Completion API，将「任务说明 prompt」与「待处理长文本 text」发给模型。

    参数说明：
    - prompt: 告诉模型要完成什么任务（摘要、大纲、思维导图、问答等）。
    - text:   需要模型阅读的正文；若过长会在本函数前由 prepare_text_for_llm 截断/拼接。

    messages 角色组织方式（OpenAI 兼容格式）：
    - system: 固定系统人设，约束输出语言与忠实度。
    - user:   把 prompt 与 text 组合成一条用户消息，模型按指令处理 text。

    返回值：模型回复的纯文本 content；失败时抛出异常由上层捕获。
    """
    if not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY.startswith("请填写"):
        raise RuntimeError("未配置有效的 DEEPSEEK_API_KEY。")

    # 将任务说明与正文清晰分段，降低模型混淆「指令」与「素材」的概率
    # 若 text 为空（例如问答场景已将全文写入 prompt），则不再追加多余分隔
    if text and text.strip():
        user_content = f"{prompt}\n\n---\n\n{text}"
    else:
        user_content = prompt

    # 请求体：model / messages / temperature 等均为 OpenAI 兼容字段
    payload: dict[str, Any] = {
        "model": DEEPSEEK_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是专业的中文阅读助手。请严格根据用户提供的文章材料完成任务，"
                    "不要编造文章中不存在的事实。"
                ),
            },
            {
                "role": "user",
                "content": user_content,
            },
        ],
        # temperature：较低更稳、更贴合原文；略大于 0 仍有一定措辞灵活性
        "temperature": 0.3,
        # max_tokens：单次回复上限，防止思维导图等内容被截得过短
        "max_tokens": 4096,
    }

    headers = {
        # Bearer Token：DeepSeek 使用 API Key 作为 Bearer
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(
            DEEPSEEK_API_URL,
            headers=headers,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=120,
        )
    except requests.RequestException as e:
        raise RuntimeError(f"网络请求失败：{e}") from e

    if resp.status_code != 200:
        try:
            err_body = resp.json()
            err_msg = err_body.get("error", {}).get("message", resp.text)
        except Exception:
            err_msg = resp.text[:500]
        raise RuntimeError(f"API 错误 HTTP {resp.status_code}：{err_msg}")

    try:
        data = resp.json()
        choice0 = data["choices"][0]
        message = choice0["message"]
        content = (message.get("content") or "").strip()
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"解析 API 响应失败：{e}") from e

    return content


def chunk_text(
    text: str,
    max_chunk_size: int = 6000,
    overlap: int = 400,
) -> list[str]:
    """
    将长文本切成多个片段，相邻片段之间保留 overlap 字符重叠，避免句子在边界被硬切断而丢上下文。

    参数：
    - max_chunk_size: 单段最大字符数（中文下粗略对应 token 量级，需小于模型上下文减去 prompt）。
    - overlap:        下一段开头重复上一段结尾的字数，用于保留跨段语义。
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chunk_size, n)
        chunk = text[start:end]
        chunks.append(chunk)
        if end >= n:
            break
        # 下一段从「当前段末尾往回 overlap」处开始，形成重叠窗口
        start = max(0, end - overlap)
    return chunks


def prepare_text_for_llm(
    full_text: str,
    max_chars: int = 12000,
    chunk_size: int = 6000,
    overlap: int = 400,
) -> str:
    """
    为单次 LLM 调用准备「不会撑爆上下文」的正文材料。

    策略：
    - 若全文不超过 max_chars，原样返回。
    - 否则：用 chunk_text 切片后，取前几段用分隔线拼接，并在首尾说明「仅包含部分章节」，
      避免把几十万字一次性塞进 messages。
    """
    full_text = full_text.strip()
    if len(full_text) <= max_chars:
        return full_text

    parts = chunk_text(full_text, max_chunk_size=chunk_size, overlap=overlap)
    merged: list[str] = []
    used = 0
    header = (
        f"[说明] 原文共约 {len(full_text)} 字，以下仅包含按顺序拼接的部分片段（含重叠），"
        "请基于这些可见内容作答，不要臆测未展示部分。\n\n"
    )
    used += len(header)
    merged.append(header)

    for i, p in enumerate(parts):
        block = f"===== 片段 {i + 1}/{len(parts)} =====\n{p}"
        if used + len(block) > max_chars:
            merged.append("\n\n[后续片段因长度限制未全部载入]\n")
            break
        merged.append(block)
        used += len(block)

    return "\n\n".join(merged)


def fetch_and_extract_clean_text(url: str) -> str:
    """
    使用 requests 拉取 HTML，优先用 trafilatura 做新闻/博客类正文抽取；
    失败时回退 BeautifulSoup：去掉 script/style 后取 body 文本。

    返回：清洁后的纯文本（已做空白规范化）。
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }

    def pick_main_text_from_soup(soup: BeautifulSoup) -> str:
        """
        在 trafilatura 抽取失败/过短时，用启发式方法从 soup 中找“最像正文”的节点。

        设计目标：
        - 不要把整页 get_text（会夹带目录、导航、侧栏、脚注等噪音）
        - 优先使用 article/main/内容相关 id/class 的容器
        - 同时显式删除 script/style/iframe 等不可用节点
        """
        # 删除明显噪音节点（这些节点即便 get_text 也不会帮助阅读）
        for tag in soup.select("script, style, noscript, iframe, svg, canvas, form, input, button"):
            tag.decompose()

        # 删除常见“布局/广告/导航/侧栏”容器（启发式：id/class 中包含关键词则删除）
        noise_keywords = [
            # 通用导航/页眉页脚
            "nav",
            "header",
            "footer",
            "breadcrumb",
            "sidebar",
            "menu",
            "toolbar",
            "comment",
            # 广告/推荐/相关
            "ad",
            "ads",
            "advert",
            "recommend",
            "related",
            "share",
            # 站内弹窗/浮层
            "popup",
            "modal",
            # 中文站点常见
            "友情链接",
            "目录",
            "猜你喜欢",
            "相关推荐",
        ]

        def looks_noisy(tag) -> bool:
            attrs = " ".join(
                [
                    " ".join(tag.get("class") or []),
                    str(tag.get("id") or ""),
                    str(tag.get("role") or ""),
                ]
            ).lower()
            return any(k.lower() in attrs for k in noise_keywords)

        # 只对带有 class/id/role 的标签做启发式删除，减少遍历成本
        for tag in soup.find_all(True):
            if tag.get("class") or tag.get("id") or tag.get("role"):
                if looks_noisy(tag):
                    tag.decompose()

        # 候选容器：优先正文语义元素，其次选择包含“内容/文章/正文”关键词的容器
        candidate_selectors = [
            "article",
            "main",
            "[role='main']",
            "div[class*='content' i]",
            "div[id*='content' i]",
            "div[class*='article' i]",
            "div[id*='article' i]",
            "div[class*='post' i]",
            "div[id*='post' i]",
            "section[class*='content' i]",
            "section[id*='content' i]",
            # 一些中文站点的常见容器名
            "div[class*='正文' i]",
            "div[id*='正文' i]",
            "div[class*='article-content' i]",
        ]

        candidates = []
        for sel in candidate_selectors:
            candidates.extend(soup.select(sel))

        # 若候选为空，退回到 body（至少不会完全丢失信息）
        if not candidates:
            candidates = [soup.body] if soup.body else [soup]

        best_text = ""
        best_len = 0

        for node in candidates:
            if not node:
                continue
            # 进一步在节点内部删除脚本等
            for t in node.select("script, style, noscript, iframe, svg, canvas"):
                t.decompose()
            txt = normalize_whitespace(node.get_text(separator="\n", strip=True))
            if len(txt) > best_len:
                best_len = len(txt)
                best_text = txt

        return best_text

    try:
        r = requests.get(url, headers=headers, timeout=30, allow_redirects=True)
        r.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"无法下载网页：{e}") from e

    raw_html = r.content
    downloaded = r.text

    # 1) 优先：trafilatura 的网络抓取 + 提取（它内部往往比直接 extract 更“贴合语义”）
    try:
        fetched = trafilatura.fetch_url(url)
        extracted = trafilatura.extract(
            fetched,
            url=url,
            include_comments=False,
            include_tables=True,
        )
        text = normalize_whitespace((extracted or "").strip())
        if len(text) >= 80:
            return text
    except Exception:
        # 不要因为某些站点 trafilatura fetch 失败就直接放弃，后面还有兜底
        pass

    # 2) 次优：直接使用已下载的 HTML 做 extract（通常对常规文章页有效）
    try:
        extracted = trafilatura.extract(
            downloaded,
            url=url,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )
        text = normalize_whitespace((extracted or "").strip())
        if len(text) >= 80:
            return text
    except Exception:
        pass

    # 3) 最后：BeautifulSoup 启发式选取“最像正文”的节点再抽取
    soup = BeautifulSoup(raw_html, "lxml")
    best_text = pick_main_text_from_soup(soup)
    return normalize_whitespace(best_text)


def normalize_whitespace(text: str) -> str:
    """合并多余空行与空格，得到更适合模型阅读的紧凑纯文本。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_main_text_from_html_fallback(html: str) -> str:
    """
    HTML 兜底正文抽取（用于上传 html 或当 trafilatura 抽不到正文时）。

    启发式策略：
    - 移除 script/style/iframe 等噪音
    - 在 article/main/content 等候选节点中选择“文本最长”的节点作为正文
    - 规范化空白，得到尽量干净的 cleaned_text
    """
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "noscript", "iframe", "svg", "canvas", "form", "input", "button"]):
        tag.decompose()

    candidate_selectors = [
        "article",
        "main",
        "[role='main']",
        "div[class*='content' i]",
        "div[id*='content' i]",
        "div[class*='article' i]",
        "div[id*='article' i]",
        "div[class*='post' i]",
        "div[id*='post' i]",
        "section[class*='content' i]",
        "section[id*='content' i]",
        "div[class*='正文' i]",
        "div[id*='正文' i]",
        "div[class*='article-content' i]",
    ]

    candidates: list[Any] = []
    for sel in candidate_selectors:
        candidates.extend(soup.select(sel))

    if not candidates:
        candidates = [soup.body] if soup.body else [soup]

    best_text = ""
    best_len = 0
    for node in candidates:
        if not node:
            continue
        for t in node.select("script, style, noscript, iframe, svg, canvas"):
            t.decompose()
        txt = normalize_whitespace(node.get_text(separator="\n", strip=True))
        if len(txt) > best_len:
            best_len = len(txt)
            best_text = txt

    return best_text


def extract_text_from_uploaded_file(file_storage) -> str:
    """
    从用户上传的文件中提取文本，并进行初步清理（得到 cleaned_text）。

    支持：
    - `.txt`：直接当文本解码
    - `.html`/`.htm`：先用 trafilatura 抽取正文，失败则用 BeautifulSoup 兜底
    - `.pdf`：用 PyPDF2 抽取每页文本（对“扫描版 PDF”可能无内容）
    """
    filename = (file_storage.filename or "").strip()
    lower = filename.lower()
    raw_bytes = file_storage.read()

    if not raw_bytes:
        raise RuntimeError("上传文件为空，请选择一个有效文件。")

    # PDF
    if lower.endswith(".pdf"):
        try:
            from PyPDF2 import PdfReader
        except Exception as e:
            raise RuntimeError(f"缺少 PDF 文本抽取依赖：{e}") from e

        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages_text: list[str] = []
            for page in reader.pages:
                pages_text.append(page.extract_text() or "")
            text = "\n\n".join(pages_text).strip()
        except Exception as e:
            raise RuntimeError(f"PDF 解析失败：{e}") from e

        return normalize_whitespace(text)

    # HTML
    if lower.endswith(".html") or lower.endswith(".htm"):
        html = raw_bytes.decode("utf-8", errors="ignore")

        try:
            extracted = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=True,
                no_fallback=False,
            )
            text = normalize_whitespace((extracted or "").strip())
            if len(text) >= 20:
                return text
        except Exception:
            pass

        return normalize_whitespace(extract_main_text_from_html_fallback(html))

    # 其他：按文本解码
    # utf-8 容错解码失败一般不会抛错（errors='ignore'），但会丢少量字符；用于“可用性优先”的场景足够。
    text = raw_bytes.decode("utf-8", errors="ignore")
    if not text.strip():
        # 再兜底一次，兼容少量非 utf-8 编码（例如部分 GBK 页面）
        text = raw_bytes.decode("gb18030", errors="ignore")
    return normalize_whitespace(text)


@app.route("/")
def index():
    """根路由：返回前端页面。"""
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    """
    处理用户上传/提交的内容：
    1. 若为 multipart/form-data：从上传文件抽取 cleaned_text
    2. 将 cleaned_text 写入 session，供 /chat 使用（避免前端反复上传超长 JSON）
    3. 连续三次调用 ask_ai_with_text 生成摘要、大纲、Mermaid 思维导图
    4. 以 JSON 返回前端展示

    兼容旧逻辑：
    - 如果请求不是 multipart/form-data，则仍支持 JSON 形式传入 `url`（便于你回退/测试）。
    """
    cleaned_text = ""

    # A) 上传模式（multipart/form-data）
    if request.content_type and request.content_type.startswith("multipart/form-data"):
        file_storage = request.files.get("document")
        if not file_storage:
            return jsonify({"error": "缺少上传文件：字段名应为 `document`。"}), 400
        try:
            cleaned_text = extract_text_from_uploaded_file(file_storage)
        except RuntimeError as e:
            return jsonify({"error": str(e)}), 400

    # B) 兼容 JSON url 模式（非上传）
    else:
        data = request.get_json(silent=True) or {}
        url = (data.get("url") or "").strip()
        if not url:
            return jsonify({"error": "缺少参数：请上传 document 文件或传入 url。"}), 400
        try:
            cleaned_text = fetch_and_extract_clean_text(url)
        except RuntimeError as e:
            return jsonify({"error": str(e)}), 400

    # 抽取有时会因为反爬/登录/强 JS 导致正文很短。
    # 先不“硬失败”，让前端也能看到已抽取到的文本；若仍几乎为空，再提示上传文档。
    if len(cleaned_text) < 5:
        return (
            jsonify(
                {
                    "error": "未能从上传内容中提取到足够文本。请确认文件包含正文内容（例如 txt/html/pdf），或换一份更完整的文档。"
                }
            ),
            400,
        )

    # 服务端保存全文，聊天接口优先使用（前端仍可传 article_text 作为覆盖）
    session["cleaned_article"] = cleaned_text
    # 用于聊天页面展示/调试：上传时保存文件名，URL 模式保存 URL
    if request.content_type and request.content_type.startswith("multipart/form-data"):
        session["article_url"] = getattr(file_storage, "filename", "") or ""
    else:
        session["article_url"] = url

    # 为三次 LLM 调用准备「长度受控」的同一素材，保证摘要/大纲/导图基于一致可见范围
    llm_text = prepare_text_for_llm(cleaned_text)

    try:
        summary = ask_ai_with_text(
            "请用中文为以下文章撰写一段不超过200字的精炼摘要，突出重点。",
            llm_text,
        )
        outline = ask_ai_with_text(
            "请提取以下文章的核心脉络，生成一个清晰的中文大纲，用数字列表呈现。",
            llm_text,
        )
        mindmap = ask_ai_with_text(
            "请基于以下文章内容，生成一个Mermaid格式的思维导图语法文本。"
            "主题是文章核心观点，分三级展开主要论点和关键事实。只输出代码块。",
            llm_text,
        )
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 502

    return jsonify(
        {
            "summary": summary,
            "outline": outline,
            "mindmap": mindmap,
            "cleaned_text": cleaned_text,
        }
    )


@app.route("/chat", methods=["POST"])
def chat():
    """
    基于文章内容的问答。

    请求 JSON：
    - user_question: 必填，用户问题
    - article_text:  可选；若省略则使用 session 中 /process 保存的全文

    使用 ask_ai_with_text，prompt 严格限定「只根据文章内容回答」。
    """
    data = request.get_json(silent=True) or {}
    user_question = (data.get("user_question") or "").strip()
    if not user_question:
        return jsonify({"error": "缺少 user_question"}), 400

    article_text = (data.get("article_text") or "").strip()
    if not article_text:
        article_text = (session.get("cleaned_article") or "").strip()
    if not article_text:
        return jsonify({"error": "没有可用的文章内容，请先执行一次文章分析。"}), 400

    # 问答场景同样做长度控制，防止超出模型上下文
    llm_article = prepare_text_for_llm(article_text)

    # 与用户约定的提示词结构一致：先给文章，再给问题；无答案时固定句式拒绝
    prompt = (
        "请严格根据以下提供的文章内容来回答问题。"
        "如果文章内容不包含答案，请直接说‘根据文章，无法回答此问题’。\n"
        f"文章内容：{llm_article}\n\n"
        f"问题：{user_question}"
    )
    # 第二个参数给空字符串：任务与材料已全部写在 prompt 里，避免重复粘贴全文
    try:
        answer = ask_ai_with_text(prompt, "")
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 502

    return jsonify({"answer": answer})


if __name__ == "__main__":
    # debug=True 仅本地开发；上线请关闭并使用正式 WSGI 服务器
    app.run(host="127.0.0.1", port=5000, debug=True)
