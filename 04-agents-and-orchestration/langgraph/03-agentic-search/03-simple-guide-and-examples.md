# Session 3: Agentic Search — Simple Guide & Modern Examples

[← Previous: Session 2](../02-langgraph-components/02-simple-guide-and-examples.md) | [LangGraph Index](../README.md) | [Original Notebook](./Lesson_3_Student.md) | [Next: Session 4 →](../04-persistence-and-streaming/04-simple-guide-and-examples.md)

---

## 1. Simple Explanation: Regular Search vs. Agentic Search

Why can't an AI agent just use a regular search engine (like DuckDuckGo/Google) + `BeautifulSoup` web scraping?

| Aspect | Regular Search + Scraping (Legacy) | Agentic Search (e.g., Tavily / Vertex AI Grounding) |
|---|---|---|
| **What it returns** | A list of URLs (`https://weather.com/...`) | Clean, pre-extracted text snippets + direct answers + source URLs |
| **Extra work needed** | You must HTTP-fetch each URL, parse messy HTML with `BeautifulSoup`, strip navbars/ads/scripts | **Zero scraping** — ready to feed straight into an LLM prompt |
| **Token cost** | Huge! Raw HTML can be 50,000+ characters of noise | Compact, relevance-ranked chunks (~500–2,000 chars) |
| **Reliability** | Often blocked by rate limits, CAPTCHAs, or JavaScript-rendered pages | Managed API built specifically for AI agents |

**Simple Analogy:**
- **Regular Search** hands you 10 thick library books and says *"go find the answer yourself."*
- **Agentic Search** reads the books for you, highlights the exact 3 relevant paragraphs, and hands you a clean summary card with citations.

---

## 2. What Changed in Modern LangChain / GCP?

1. **Tavily's dedicated package:** Instead of deprecated `langchain_community.tools.tavily_search.TavilySearchResults`, modern apps use **`langchain-tavily`** (`from langchain_tavily import TavilySearch`).
2. **GCP-Native Alternative (Zero Extra API Key!):** When running on Google Cloud **Vertex AI**, Gemini has **built-in Google Search Grounding** — you don't even need a separate Tavily account for live web search!

---

## 3. Our Custom Simple Examples

### Example A: Modern Tavily Agentic Search Tool (Works With OpenAI or Gemini)
```python
# pip install langchain-tavily
from langchain_tavily import TavilySearch

search_tool = TavilySearch(
    max_results=2,
    topic="general",       # or "news" / "finance"
    include_answer=True,   # returns a direct synthesized answer too
)

response = search_tool.invoke({"query": "Latest Google Cloud Vertex AI Gemini Flash pricing"})
print("Direct Answer:", response.get("answer"))
for r in response.get("results", []):
    print(f"- {r['title']} ({r['url']})")
    print(f"  Snippet: {r['content'][:160]}...\n")
```

**Sample Execution Output:**
```text
Direct Answer: Gemini Flash on Vertex AI uses pay-per-token pricing with lower input/output rates than Pro models, billed per 1M tokens.

- Vertex AI Pricing | Google Cloud (https://cloud.google.com/vertex-ai/generative-ai/pricing)
  Snippet: Vertex AI bills generative AI models based on input and output token counts, with Flash models optimized for high-volume, low-latency workloads...

- Gemini models on Vertex AI (https://cloud.google.com/vertex-ai/generative-ai/docs/models)
  Snippet: Gemini Flash models support multimodal inputs, tool calling, and structured outputs at a fraction of the cost of frontier reasoning models...
```

### Example B: GCP-Native Agentic Search (Vertex AI Gemini + Built-in Google Search Grounding)
If you are already on Google Cloud, you can enable live web search directly on Gemini with **one line**:

```python
from google import genai
from google.genai.types import Tool, GenerateContentConfig, GoogleSearch

client = genai.Client(vertexai=True, project="your-gcp-project", location="us-central1")

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="What is the current weather in San Francisco and is it good for outdoor sightseeing today?",
    config=GenerateContentConfig(
        tools=[Tool(google_search=GoogleSearch())]
    ),
)

print(response.text)
```

**Sample Execution Flow & Output:**
```text
Step 1 [Vertex AI]     -> Gemini decides it needs live weather data and automatically calls Google Search
Step 2 [Google Search] -> Returns clean, grounded weather data (no BeautifulSoup or scraping needed!)
Step 3 [Gemini]        -> Synthesizes a grounded answer with citations

Output:
"San Francisco is currently around 62°F (17°C) and partly cloudy with a light breeze.
Yes, it's good weather for outdoor sightseeing—just bring a light jacket for the bay breeze."
```

---

## Key Takeaways
- Never feed raw scraped HTML (`str(soup.body)[:50000]`) into an LLM — it wastes tokens and degrades answer quality.
- Use **Agentic Search** (**Tavily** for cross-cloud LangGraph agents, or **Vertex AI Google Search Grounding** when building natively on GCP).
