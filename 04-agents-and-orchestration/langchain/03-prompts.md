# Module 3: Prompts & Prompt Templates (Legacy → Course → Modern)

[← Previous: Models](./02-models.md) | [Index](./README.md) | [Next: Output Parsers →](./04-output-parsers.md)

---

## 1. The Legacy Issue: Raw Python f-strings

### Andrew Ng Course Example (Raw f-string)
In the course notebook, Andrew Ng first translates an angry pirate customer email using a raw Python f-string:

```python
# LEGACY / RAW f-string approach
customer_email = """
Arrr, I be fuming that me blender lid \
flew off and splattered me kitchen walls \
with smoothie! And to make matters worse, \
the warranty don't cover the cost of \
cleaning up me kitchen. I need yer help \
right now, matey!
"""

style = "American English in a calm and respectful tone"

prompt = f"""Translate the text \
that is delimited by triple backticks
into a style that is {style}.
text: ```{customer_email}```
"""

response = get_completion(prompt)
```

### Problems With Raw f-strings
- **Not reusable:** Translating a different message (like the service reply back into Pirate English) forces you to copy-paste or rebuild the string.
- **No role separation:** System instructions and untrusted user input are concatenated into a single string (higher **prompt injection** risk).
- **Not composable:** Cannot plug directly into LCEL pipelines, prompt registries, or evaluation suites.

---

## 2. Classic LangChain (2023 Course Example — Both Translations)
The course solves reusability with `ChatPromptTemplate.from_template()` and reuses the **same template** for both the customer email *and* the rude service reply:

```python
# CLASSIC LANGCHAIN (Course Notebook)
from langchain.prompts import ChatPromptTemplate

template_string = """Translate the text \
that is delimited by triple backticks \
into a style that is {style}. \
text: ```{text}```
"""

prompt_template = ChatPromptTemplate.from_template(template_string)
print(prompt_template.messages[0].prompt.input_variables)  # ['style', 'text']

# Use Case 1: Angry Pirate email -> Calm American English
customer_messages = prompt_template.format_messages(
    style="American English in a calm and respectful tone",
    text=customer_email,
)
customer_response = chat(customer_messages)
print(customer_response.content)

# Use Case 2: Reuse the SAME template for Rude service reply -> Polite Pirate
service_reply = """Hey there customer, the warranty does not cover cleaning expenses
for your kitchen because it's your fault that you misused your blender by forgetting
to put the lid on before starting the blender. Tough luck! See ya!"""

service_messages = prompt_template.format_messages(
    style="a polite tone that speaks in English Pirate",
    text=service_reply,
)
service_response = chat(service_messages)
print(service_response.content)
```

---

## 3. Modern Production LangChain (LCEL + Explicit System/Human Roles)

### A. Andrew Ng's Pirate Example — Modernized with LCEL
```python
# MODERN LANGCHAIN (LCEL + OpenAI or Vertex AI)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
# Or: from langchain_google_vertexai import ChatVertexAI

prompt = ChatPromptTemplate.from_messages([
    ("system", "Translate the user's text into a style that is {style}."),
    ("human", "{text}"),
])

chat = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
translator_chain = prompt | chat | StrOutputParser()

print(translator_chain.invoke({
    "style": "American English in a calm and respectful tone",
    "text": customer_email,
}))
print(translator_chain.invoke({
    "style": "a polite tone that speaks in English Pirate",
    "text": service_reply,
}))
```

### B. Our Custom Teaching Example: SQL Query Optimizer on GCP Vertex AI
Here is a real-world **Data Engineering** example showing why separating `system` rules from `human` inputs matters:

```python
# OUR CUSTOM EXAMPLE: Reusable SQL Optimizer (GCP Vertex AI Gemini)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_vertexai import ChatVertexAI

sql_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a senior {dialect} Data Engineer. Optimize the user's SQL query "
        "for performance and cost. Explain your changes in 2-3 bullet points. "
        "SAFETY RULE: Never output destructive DROP, TRUNCATE, or DELETE statements.",
    ),
    ("human", "Optimize this query:\n```sql\n{sql_query}\n```"),
])

llm = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0)
sql_optimizer = sql_prompt | llm | StrOutputParser()

# Reuse for BigQuery
print(sql_optimizer.invoke({
    "dialect": "Google BigQuery",
    "sql_query": "SELECT * FROM `my_proj.sales.orders` WHERE EXTRACT(YEAR FROM created_at) = 2026",
}))

# Reuse the EXACT same chain for PostgreSQL
print(sql_optimizer.invoke({
    "dialect": "PostgreSQL",
    "sql_query": "SELECT * FROM users WHERE LOWER(email) = 'test@example.com'",
}))
```

---

## Evolution Summary

| Aspect | Classic Course (2023) | Modern Production (Current) |
|---|---|---|
| **Import** | `from langchain.prompts import ChatPromptTemplate` | `from langchain_core.prompts import ChatPromptTemplate` |
| **Template style** | `from_template(...)` (single human message) | `from_messages([("system", ...), ("human", ...)])` |
| **Execution** | `msgs = tpl.format_messages(...)` → `chat(msgs)` | `(prompt \| chat \| StrOutputParser()).invoke({...})` |
| **Prompt Versioning** | Hardcoded in notebook | Versioned in **Vertex AI Studio**, **Langfuse**, or **LangSmith** |
