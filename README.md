<div align="center">

# 🪶 InkCanvas

### Turn any topic into an illustrated blog with AI-generated visuals.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-153B3B?logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-6254DB?logo=googlegemini&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-F55036?logoColor=white)

[**Launch InkCanvas ↗**](https://quillflux.streamlit.app/) · [Try a brief](#try-a-brief) · [Inside the graph](#inside-the-graph) · [Run locally](#run-locally)

</div>

InkCanvas researches your topic, writes a source-backed article, and creates original illustrations with Gemini. You can also retrieve openly licensed web images or write a text-only article. Open **Plan** to inspect the outline, **Evidence** to follow the source links, or **Preview** to read the article before you export it.

## Try a brief

> Explain why a convolutional neural network can recognize the same edge in different parts of a photo. Walk through a tiny numerical example, illustrate the filter, and cite the original research.

1. Enter your [Tavily key](https://app.tavily.com/) and a [Gemini](https://aistudio.google.com/apikey) or [Groq](https://console.groq.com/keys) key. With both supplied, Gemini goes first and Groq handles fallback. **Test API keys** sends small live requests.
2. Paste the brief, choose an as-of date and choose Gemini image generation, openly licensed web images or text only.
3. Select **Generate blog**. Review the references and any flagged claims, then download Markdown or a ZIP with the article’s local images.

## Inside the graph

```mermaid
flowchart LR
    A[Brief] --> B{Route}
    B -->|Research| C[Tavily]
    B -->|Evergreen| D[Outline]
    C --> D
    D --> E[Section writers]
    E --> F[Merge]
    F --> G[Check citations]
    G --> H[Illustrate]
    H --> I[Markdown + ZIP]
    style B fill:#4c1d95,color:#fff
    style G fill:#065f46,color:#fff
    style I fill:#be123c,color:#fff
```

| When something goes wrong | What InkCanvas does |
| --- | --- |
| A model invents a reference | Checks citations against collected evidence and flags gaps for review. |
| A provider hits a limit | Uses bounded retries and the alternate provider when configured. |
| A step fails mid-draft | Offers **Resume failed run** using in-memory LangGraph checkpoints. |
| An image is unavailable | Keeps the article readable and reports the issue separately. |

## Run locally

```bash
git clone https://github.com/Darshan-nahsraD/InkCanvas.git
cd InkCanvas
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run frontend.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Run the offline suite with `python -m pytest -q`.

**Hosting notes** · Visitors supply keys through masked inputs. The Streamlit server uses them to call the selected providers. Provider quotas apply. Blog history is scoped to the browser session. Generated files live on the host and checkpoints live in memory, so download your work before leaving.

Inspired by [CampusX’s blog writing agent](https://github.com/campusx-official/blog-writing-agent). Built by [Darshan Mujalde](https://github.com/Darshan-nahsraD).
