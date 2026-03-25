# SmartDoc AI (智能文档分析助手)

SmartDoc AI 是一款基于 Python Flask 和 DeepSeek 大语言模型的智能文档分析工具。它可以帮助用户快速阅读和理解长篇文章、PDF 文档或网页内容，自动生成摘要、结构化大纲和可视化的思维导图，并支持针对文档内容进行实时问答。

## 🌟 核心功能

- **多格式支持**：支持上传 `.txt`、`.pdf`、`.html` 文件，或直接输入网页 URL 进行分析。
- **智能摘要**：自动提取文档核心内容，生成精炼的中文摘要。
- **结构化大纲**：清晰展现文章脉络，提取关键论点。
- **可视化思维导图**：利用 Mermaid 引擎自动生成三级思维导图，直观呈现文档结构。
- **文档对话 (Chat with Doc)**：基于文档内容进行实时问答，助手会严格根据原文回答问题。
- **文本清洗**：内置强大的正文提取引擎（基于 `trafilatura` 和 `BeautifulSoup`），有效过滤广告、导航等干扰信息。

## 🛠️ 技术栈

- **后端**: [Flask](https://flask.palletsprojects.com/) (Python)
- **大模型**: [DeepSeek API](https://www.deepseek.com/) (V3 模型)
- **文档解析**: `trafilatura`, `BeautifulSoup4`, `PyPDF2`
- **前端**: 原生 HTML5/CSS3/JavaScript (响应式设计)
- **图形渲染**: [Mermaid.js](https://mermaid.js.org/)

## 🚀 快速开始

### 1. 环境准备

确保已安装 Python 3.9 或更高版本。

### 2. 克隆项目并安装依赖

```bash
git clone <repository-url>
cd Smartdoc-chat
pip install -r requirements.txt
```

### 3. 配置 API Key

在运行项目前，需要配置 DeepSeek 的 API Key。推荐使用环境变量：

```powershell
# Windows (PowerShell)
$env:DEEPSEEK_API_KEY = "your-api-key-here"

# Linux / macOS
export DEEPSEEK_API_KEY="your-api-key-here"
```

或者直接修改 `app.py` 中的 `DEEPSEEK_API_KEY`（不推荐在生产环境这样做）。

### 4. 运行应用

```bash
python app.py
```

访问 [http://127.0.0.1:5000](http://127.0.0.1:5000) 即可开始使用。

## 📝 使用说明

1. **上传/提交**：在首页选择本地文件（PDF/TXT/HTML）或在代码中配置 URL 模式。
2. **分析**：点击“分析文章”，系统将自动提取正文并调用 AI 生成分析报告。
3. **查看结果**：页面会展示生成的摘要、大纲和思维导图。
4. **对话**：在摘要下方的对话框中输入问题，AI 将基于当前分析的文档内容为你解答。

## ⚠️ 注意事项

- **隐私安全**：请勿上传包含高度敏感信息的私密文档。
- **API 额度**：本工具依赖 DeepSeek API，请确保你的账户有足够余额或额度。
- **超长文档**：对于极长文档，系统会自动进行分段截断（默认 12,000 字符），以适配大模型的上下文窗口。

## 📄 开源协议

MIT License
