# Module 3: Prompts & Prompt Templates (Legacy → Course → Modern)

[← Previous: Models](./02-models.md) | [Index](./README.md) | [Next: Output Parsers →](./04-output-parsers.md)

---

## 1. The Legacy Issue: Raw Python f-strings (Course Example)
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

style = """American English \
in a calm and respectful tone
"""

prompt = f"""Translate the text \
that is delimited by triple backticks
into a style that is {style}.
text: ```{customer_email}```
"""

response = get_completion(prompt)
```

### Problems With Raw f-strings
- **Not reusable:** Every time you want to translate a different email (like the customer service reply back into Pirate English), you have to rewrite or copy-paste the f-string.
- **No role separation:** System instructions and untrusted user input are mashed into a single string (higher prompt-injection risk).
- **Hard to inspect & compose:** Cannot plug directly into LCEL pipelines, prompt registries, or evaluation harnesses.

---

## 2. Classic LangChain (2023 Course Example — Both Translations)
The course solves reusability with `ChatPromptTemplate.from_template()` and reuses the **same template** for both the customer email *and* the service reply:

```python
# CLASSIC LANGCHAIN (Course Notebook)
from langchain.prompts import ChatPromptTemplate

template_string = """Translate the text \
that is delimited by triple backticks \
into a style that is {style}. \
text: ```{text}```
"""

prompt_template = ChatPromptTemplate.from_template(template_string)

# Inspect template variables
print(prompt_template.messages[0].prompt.input_variables)
# -> ['style', 'text']

# Use Case 1: Translate angry Pirate email -> Calm American English
customer_style = "American English in a calm and respectful tone"
customer_email = """
Arrr, I be fuming that me blender lid flew off and splattered me kitchen walls
with smoothie! And to make matters worse, the warranty don't cover the cost of
cleaning up me kitchen. I need yer help right now, matey!
"""

customer_messages = prompt_template.format_messages(
    style=customer_style,
    text=customer_email
)
customer_response = chat(customer_messages)
print(customer_response.content)

# Use Case 2: Reuse the SAME template to translate rude service reply -> Polite Pirate
service_reply = """Hey there customer, the warranty does not cover cleaning expenses
for your kitchen because it's your fault that you misused your blender by forgetting
to put the lid on before starting the blender. Tough luck! See ya!"""

service_style_pirate = "a polite tone that speaks in English Pirate"

service_messages = prompt_template.format_messages(
    style=service_style_pirate,
    text=service_reply
)
service_response = chat(service_messages)
print(service_response.content)
```

---

## 3. Modern Production LangChain (Current Standard)
In modern LangChain:
1. Import from **`langchain_core.prompts`**.
2. Use **`from_messages()`** to explicitly separate `("system", ...)` instructions from `("human", ...)` user input.
3. Pipe the prompt directly into the model using **LCEL (`|`)** instead of manually calling `.format_messages()` and `chat(...)`:

```python
# MODERN LANGCHAIN (LCEL + Explicit System/Human Roles)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_messages([
    ("system", "Translate the user's text into a style that is {style}."),
    ("human", "{text}"),
])

chat = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

# Compose once, reuse everywhere!
translator_chain = prompt | chat | StrOutputParser()

# 1. Angry pirate -> Calm American English
print(translator_chain.invoke({
    "style": "American English in a calm and respectful tone",
    "text": customer_email,
}))

# 2. Rude service reply -> Polite English Pirate
print(translator_chain.invoke({
    "style": "a polite tone that speaks in English Pirate",
    "text": service_reply,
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
