# Module 6: Chains (Legacy → Course → Modern LCEL & Routing)

[← Previous: Memory](./05-memory.md) | [Index](./README.md)

---

## Why Chains Exist (The Legacy Issue)
Real LLM workflows rarely consist of a single prompt. You often need to:
1. Run one prompt and feed its output into a second prompt (sequential pipelines).
2. Keep multiple intermediate outputs (e.g., translation + summary + detected language → follow-up email).
3. Dynamically route a user's question to the right specialist prompt (Physics vs. Math vs. History vs. Computer Science, or SQL vs. Python vs. GCP).

Without chains, you write nested manual function calls with fragile string passing, no built-in streaming, no parallel execution, and no observability across steps.

---

## 1. `LLMChain` (Single Prompt + Model)

### Classic LangChain (2023 Course Example)
```python
# CLASSIC LANGCHAIN (Deprecated)
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain

llm = ChatOpenAI(temperature=0.9, model="gpt-3.5-turbo")
prompt = ChatPromptTemplate.from_template(
    "What is the best name to describe a company that makes {product}?"
)

chain = LLMChain(llm=llm, prompt=prompt)
print(chain.run("Queen Size Sheet Set"))
```

### Modern Production Equivalent (LCEL `|`)
```python
# MODERN LANGCHAIN (LCEL — OpenAI or Vertex AI Gemini)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
# Or: from langchain_google_vertexai import ChatVertexAI

llm = ChatOpenAI(temperature=0.9, model="gpt-4o-mini")
prompt = ChatPromptTemplate.from_template(
    "What is the best name to describe a company that makes {product}?"
)

chain = prompt | llm | StrOutputParser()
print(chain.invoke({"product": "Queen Size Sheet Set"}))
```

**Sample Execution Flow & Output:**
```text
Step 1 [prompt]          -> "What is the best name to describe a company that makes Queen Size Sheet Set?"
Step 2 [llm]             -> AIMessage(content="Royal Rest Linens")
Step 3 [StrOutputParser] -> "Royal Rest Linens"

Royal Rest Linens
```

---

## 2. `SimpleSequentialChain` (1 Input → 1 Output per Step)

### Classic LangChain (2023 Course Example)
```python
# CLASSIC LANGCHAIN (Deprecated)
from langchain.chains import SimpleSequentialChain, LLMChain

first_prompt = ChatPromptTemplate.from_template(
    "What is the best name to describe a company that makes {product}?"
)
chain_one = LLMChain(llm=llm, prompt=first_prompt)

second_prompt = ChatPromptTemplate.from_template(
    "Write a 20 words description for the following company: {company_name}"
)
chain_two = LLMChain(llm=llm, prompt=second_prompt)

overall_simple_chain = SimpleSequentialChain(chains=[chain_one, chain_two], verbose=True)
overall_simple_chain.run("Queen Size Sheet Set")
```

### Modern Production Equivalent (LCEL `|`)
```python
# MODERN LANGCHAIN (LCEL)
chain_one = (
    ChatPromptTemplate.from_template(
        "What is the best name to describe a company that makes {product}?"
    )
    | llm | StrOutputParser()
)
chain_two = (
    ChatPromptTemplate.from_template(
        "Write a 20 words description for the following company: {company_name}"
    )
    | llm | StrOutputParser()
)

overall_simple_chain = {"company_name": chain_one} | chain_two
print(overall_simple_chain.invoke({"product": "Queen Size Sheet Set"}))
```

**Sample Execution Flow & Output:**
```text
Step 1 [chain_one] -> Input: {"product": "Queen Size Sheet Set"} -> Output: "Royal Rest Linens"
Step 2 [mapping]   -> Passes {"company_name": "Royal Rest Linens"} into chain_two
Step 3 [chain_two] -> Output:
"Royal Rest Linens crafts ultra-soft, breathable queen-size sheet sets designed to deliver luxurious, hotel-quality comfort every single night."
```

---

## 3. `SequentialChain` (Multiple Inputs & Multiple Outputs)

### A. Classic LangChain (2023 Course Example — 4-Step Review Pipeline)
```python
# CLASSIC LANGCHAIN (Deprecated)
from langchain.chains import SequentialChain, LLMChain

# Chain 1: Review -> English_Review
chain_one = LLMChain(
    llm=llm,
    prompt=ChatPromptTemplate.from_template("Translate the following review to english:\n\n{Review}"),
    output_key="English_Review",
)
# Chain 2: English_Review -> summary
chain_two = LLMChain(
    llm=llm,
    prompt=ChatPromptTemplate.from_template("Can you summarize the following review in 1 sentence:\n\n{English_Review}"),
    output_key="summary",
)
# Chain 3: Review -> language
chain_three = LLMChain(
    llm=llm,
    prompt=ChatPromptTemplate.from_template("What language is the following review:\n\n{Review}"),
    output_key="language",
)
# Chain 4: summary + language -> followup_message
chain_four = LLMChain(
    llm=llm,
    prompt=ChatPromptTemplate.from_template(
        "Write a follow up response to the following summary in the specified language:"
        "\n\nSummary: {summary}\n\nLanguage: {language}"
    ),
    output_key="followup_message",
)

overall_chain = SequentialChain(
    chains=[chain_one, chain_two, chain_three, chain_four],
    input_variables=["Review"],
    output_variables=["English_Review", "summary", "followup_message"],
    verbose=True,
)
result = overall_chain(df.Review[5])
```

### B. Modern Production Equivalent — Andrew Ng's Review Pipeline (LCEL `RunnablePassthrough.assign`)
```python
# MODERN LANGCHAIN (English_Review & language run IN PARALLEL!)
from langchain_core.runnables import RunnablePassthrough

translate_chain = ChatPromptTemplate.from_template("Translate to English:\n\n{Review}") | llm | StrOutputParser()
language_chain = ChatPromptTemplate.from_template("What language is this review?\n\n{Review}") | llm | StrOutputParser()
summary_chain = ChatPromptTemplate.from_template("Summarize in 1 sentence:\n\n{English_Review}") | llm | StrOutputParser()
followup_chain = (
    ChatPromptTemplate.from_template("Write a follow up response in {language} for:\n\n{summary}")
    | llm | StrOutputParser()
)

overall_chain = (
    RunnablePassthrough.assign(English_Review=translate_chain, language=language_chain)
    | RunnablePassthrough.assign(summary=summary_chain)
    | RunnablePassthrough.assign(followup_message=followup_chain)
)
result = overall_chain.invoke({"Review": df.Review[5]})
print(result)
```

**Sample Execution Flow & Output (4-Step Multi-Output Pipeline):**
```text
Input: {"Review": "Je trouve le goût médiocre. La mousse ne tient pas, c'est bizarre..."}

Step 1 [PARALLEL] -> translate_chain produces 'English_Review'
                  -> language_chain  produces 'language' ("French")
Step 2 [summary]  -> summary_chain   reads 'English_Review' -> produces 'summary'
Step 3 [followup] -> followup_chain  reads 'summary' + 'language' -> produces 'followup_message'

Output Dict:
{
  'Review': "Je trouve le goût médiocre...",
  'English_Review': "I find the taste mediocre. The foam doesn't hold, it's weird...",
  'language': 'French',
  'summary': 'The customer is dissatisfied with the mediocre taste and poor foam consistency.',
  'followup_message': "Bonjour, nous sommes désolés d'apprendre que le goût et la mousse ne vous ont pas satisfait..."
}
```

### C. Our Custom Teaching Example: Job Description Analyzer (GCP Vertex AI Gemini)
A practical parallel + sequential LCEL chain that analyzes a raw AI Engineer job posting:

```python
# OUR CUSTOM EXAMPLE: Parallel + Sequential LCEL on Vertex AI Gemini
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_google_vertexai import ChatVertexAI

gemini = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0)

skills_chain = (
    ChatPromptTemplate.from_template("List the top 5 technical skills required:\n\n{job_description}")
    | gemini | StrOutputParser()
)
level_chain = (
    ChatPromptTemplate.from_template("Identify seniority level (Junior/Mid/Senior) in 1 word:\n\n{job_description}")
    | gemini | StrOutputParser()
)
project_chain = (
    ChatPromptTemplate.from_template(
        "Suggest 1 portfolio project on Google Cloud for a {level} candidate covering:\n{skills}"
    )
    | gemini | StrOutputParser()
)

career_pipeline = (
    RunnablePassthrough.assign(skills=skills_chain, level=level_chain)  # Runs in parallel!
    | RunnablePassthrough.assign(project_idea=project_chain)            # Uses both outputs!
)

out = career_pipeline.invoke({
    "job_description": "Hiring Mid-level AI Engineer skilled in Python, LangGraph, RAG, SQL, and GCP Vertex AI / Cloud Run."
})
print(out["level"], "\n", out["skills"], "\n", out["project_idea"])
```

**Sample Execution Flow & Output (Vertex AI Parallel LCEL):**
```text
Step 1 [PARALLEL] -> skills_chain + level_chain execute concurrently on Gemini 2.5 Flash
Step 2 [project]  -> project_chain receives BOTH 'level' and 'skills'

level:
Mid

skills:
1. Python  2. LangGraph  3. RAG  4. SQL  5. GCP (Vertex AI & Cloud Run)

project_idea:
Build an end-to-end Enterprise Document Q&A Agent on Google Cloud Run using Vertex AI Gemini,
LangGraph for stateful tool routing, and Cloud SQL (pgvector) for SQL + vector hybrid search.
```

---

## 4. `RouterChain` (Conditional Routing to Specialist Prompts)

### A. Classic LangChain (2023 Course Example: Physics / Math / History / CS / DEFAULT)
```python
# CLASSIC LANGCHAIN (Verbose & Deprecated)
from langchain.chains.router import MultiPromptChain
from langchain.chains.router.llm_router import LLMRouterChain, RouterOutputParser

# Required a ~30-line MULTI_PROMPT_ROUTER_TEMPLATE with {{{{ }}}} escaped JSON braces
router_chain = LLMRouterChain.from_llm(llm, router_prompt)
chain = MultiPromptChain(
    router_chain=router_chain,
    destination_chains=destination_chains,  # physics, math, History, computer science
    default_chain=default_chain,
    verbose=True,
)

chain.run("What is black body radiation?")                # -> physics
chain.run("what is 2 + 2")                                # -> math
chain.run("Why does every cell in our body contain DNA?") # -> DEFAULT
```

### B. Our Custom Teaching Example: Modern Engineering Router on GCP Vertex AI (Pydantic `Literal` + LCEL)
Instead of fragile JSON prompt templates, modern routers use **Pydantic `Literal` + `.with_structured_output()`** so the model is guaranteed to pick a valid route:

```python
# OUR CUSTOM EXAMPLE: Production AI/Data Engineering Router on Vertex AI Gemini
from typing import Literal
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_google_vertexai import ChatVertexAI

gemini = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0)

class RouteDecision(BaseModel):
    destination: Literal["sql_bigquery", "python_fastapi", "gcp_iam", "default"]

router_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Route the question to the best specialist: sql_bigquery, python_fastapi, gcp_iam, or default.",
    ),
    ("human", "{input}"),
])
router = router_prompt | gemini.with_structured_output(RouteDecision)

specialist_templates = {
    "sql_bigquery": "You are a BigQuery & SQL expert. Give an optimized SQL answer:\n{input}",
    "python_fastapi": "You are a Python & FastAPI backend engineer. Give clean async code:\n{input}",
    "gcp_iam": "You are a GCP Security & IAM architect. Follow least-privilege best practices:\n{input}",
    "default": "Answer clearly and concisely:\n{input}",
}

specialist_chains = {
    name: ChatPromptTemplate.from_template(tpl) | gemini | StrOutputParser()
    for name, tpl in specialist_templates.items()
}

def dispatch(data: dict) -> str:
    route = data["route"].destination
    return specialist_chains[route].invoke({"input": data["input"]})

engineering_router = (
    {"route": router, "input": lambda x: x["input"]}
    | RunnableLambda(dispatch)
)

print(engineering_router.invoke({"input": "How do I grant a Cloud Run app access to Vertex AI?"}))  # -> gcp_iam
print(engineering_router.invoke({"input": "How do I deduplicate rows using ROW_NUMBER() in SQL?"})) # -> sql_bigquery
print(engineering_router.invoke({"input": "Why is the sky blue?"}))                                 # -> default
```

**Sample Execution Flow & Output (Type-Safe Router Dispatch):**
```text
# Query 1: "How do I grant a Cloud Run app access to Vertex AI?"
Step 1 [router]   -> RouteDecision(destination='gcp_iam')
Step 2 [dispatch] -> Invokes specialist_chains['gcp_iam']
Output: "Create a dedicated IAM Service Account, assign it the 'Vertex AI User' (roles/aiplatform.user) role, and attach it to your Cloud Run service via --service-account."

# Query 2: "How do I deduplicate rows using ROW_NUMBER() in SQL?"
Step 1 [router]   -> RouteDecision(destination='sql_bigquery')
Step 2 [dispatch] -> Invokes specialist_chains['sql_bigquery']
Output: "SELECT * FROM (SELECT *, ROW_NUMBER() OVER(PARTITION BY id ORDER BY updated_at DESC) AS rn FROM my_table) WHERE rn = 1;"

# Query 3: "Why is the sky blue?"
Step 1 [router]   -> RouteDecision(destination='default')
Step 2 [dispatch] -> Invokes specialist_chains['default']
Output: "Sunlight scatters off gases in Earth's atmosphere (Rayleigh scattering), and shorter blue wavelengths scatter much more strongly than red wavelengths."
```

> **In LangGraph:** For complex multi-step routing with loops or tool calls, replace `RunnableLambda` with **`graph.add_conditional_edges("router", route_fn, {...})`**.

---

## Evolution Summary: Classic Chains vs. Modern LCEL / LangGraph

| Classic Course Class (2023) | Modern Production Equivalent (Current) |
|---|---|
| `LLMChain(llm, prompt)` + `.run()` | `prompt \| llm \| StrOutputParser()` + `.invoke()` |
| `SimpleSequentialChain([c1, c2])` | `{"key": c1} \| c2` |
| `SequentialChain(chains=[...])` | `RunnablePassthrough.assign(...)` (also supports parallel execution!) |
| `MultiPromptChain` + `LLMRouterChain` | Pydantic `Literal` + `.with_structured_output()` + `RunnableLambda` / **LangGraph conditional edges** |
