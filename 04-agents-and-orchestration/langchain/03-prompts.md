# Module 3: Prompts (Prompt Templates)

[← Previous: Models](./02-models.md) | [Index](./README.md) | [Next: Output Parsers →](./04-output-parsers.md)

---

## The Legacy Issue: Hardcoded f-strings & Mixed Roles
Using raw Python f-strings works for a quick demo, but breaks down quickly in real applications:

```python
# Legacy / Raw f-string approach
style = "calm, polite American English"
review = "Arrr, I be fuming that me blender lid flew off!"

# Problems:
# 1. Prompt text is tightly coupled to variables right where it's executed
# 2. Hard to separate trusted system instructions from untrusted user input
# 3. Difficult to reuse, version, test, or compose into multi-step pipelines
prompt = f"""Translate the text delimited by triple backticks into a {style} style.
text: ```{review}```"""
```

---

## How LangChain Addresses It: `ChatPromptTemplate`
`ChatPromptTemplate` turns prompts into **reusable, structured blueprints** with explicit chat roles (`system`, `human`, `ai`):

```python
from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate.from_messages([
    ("system", "Translate the customer review into a {style} tone."),
    ("human", "{review}")
])

# Reuse the same template anywhere with different runtime inputs
messages = template.format_messages(
    style="calm, polite American English",
    review="Arrr, I be fuming that me blender lid flew off!"
)

response = chat.invoke(messages)
print(response.content)
```

---

## Key Takeaways
- **Separation of concerns:** Keep prompt instructions (`system`) separate from dynamic user input (`human`).
- **Security:** Explicit `system` vs. `human` roles help reduce prompt injection risks compared to concatenating everything into one raw string.
- **Composability:** `ChatPromptTemplate` plugs directly into LCEL chains (`template | chat`) and evaluation suites.
