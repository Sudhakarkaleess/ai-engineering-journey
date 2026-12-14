# Module 4: Output Parsers (Legacy → Course → Modern)

[← Previous: Prompts](./03-prompts.md) | [Index](./README.md) | [Next: Memory →](./05-memory.md)

---

## 1. The Legacy Issue: LLM Outputs Are Strings, Not Dictionaries (Course Example)
In the course notebook, Andrew Ng extracts structured fields (`gift`, `delivery_days`, `price_value`) from a leaf-blower customer review:

```python
customer_review = """\
This leaf blower is pretty amazing. It has four settings: \
candle blower, gentle breeze, windy city, and tornado. \
It arrived in two days, just in time for my wife's \
anniversary present. \
I think my wife liked it so much she was speechless. \
So far I've been the only one using it, and I've been \
using it every other morning to clear the leaves on our lawn. \
It's slightly more expensive than the other leaf blowers \
out there, but I think it's worth it for the extra features.
"""
```

Even when we ask the LLM to *"Format the output as JSON with keys gift, delivery_days, price_value"*, `response.content` is still a **plain Python `str`** (often wrapped in markdown ```` ```json ```` fences):

```python
type(response.content)        # <class 'str'> (NOT dict!)
response.content.get("gift")  # AttributeError: 'str' object has no attribute 'get'
```

**Sample Execution Output (Why Raw Text Fails):**
```text
# response.content looks like JSON, but it's just a string:
```json
{
  "gift": true,
  "delivery_days": 2,
  "price_value": ["It's slightly more expensive than the other leaf blowers out there, but I think it's worth it for the extra features."]
}
```

# Calling response.content.get("gift") crashes:
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
AttributeError: 'str' object has no attribute 'get'
```

**Why raw `json.loads()` also fails in production:**
- Extra commentary (`"Sure! Here is the JSON:"`) or markdown fences crash `json.loads()`.
- Wrong data types (`"two days"` string instead of `2` int; string instead of `list[str]`).

---

## 2. Classic LangChain (2023 Course Example: `ResponseSchema` + `StructuredOutputParser`)
The course defines `ResponseSchema` objects, generates `format_instructions`, injects them into the prompt, and parses the text back into a Python `dict`:

```python
# CLASSIC LANGCHAIN (Course Notebook — largely superseded today)
from langchain.output_parsers import ResponseSchema, StructuredOutputParser
from langchain.prompts import ChatPromptTemplate

gift_schema = ResponseSchema(
    name="gift",
    description="Was the item purchased as a gift for someone else? Answer True if yes, False if not or unknown."
)
delivery_days_schema = ResponseSchema(
    name="delivery_days",
    description="How many days did it take for the product to arrive? If this information is not found, output -1."
)
price_value_schema = ResponseSchema(
    name="price_value",
    description="Extract any sentences about the value or price, and output them as a comma separated Python list."
)

response_schemas = [gift_schema, delivery_days_schema, price_value_schema]
output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
format_instructions = output_parser.get_format_instructions()

review_template_2 = """\
For the following text, extract the following information:

gift: Was the item purchased as a gift for someone else? Answer True if yes, False if not or unknown.
delivery_days: How many days did it take for the product to arrive? If this information is not found, output -1.
price_value: Extract any sentences about the value or price, and output them as a comma separated Python list.

text: {text}

{format_instructions}
"""

prompt = ChatPromptTemplate.from_template(template=review_template_2)
messages = prompt.format_messages(text=customer_review, format_instructions=format_instructions)

response = chat(messages)
output_dict = output_parser.parse(response.content)

print(type(output_dict))                 # <class 'dict'>
print(output_dict.get("delivery_days"))  # '2' (often still a string, not validated as int!)
```

**Sample Execution Flow & Output:**
```text
Step 1 [get_format_instructions()] -> Generates JSON schema instructions injected into prompt
Step 2 [chat(messages)]            -> Returns markdown-fenced JSON string
Step 3 [output_parser.parse(...)]  -> Strips ```json fences and parses into Python dict

<class 'dict'>
{
  'gift': True,
  'delivery_days': '2',
  'price_value': "It's slightly more expensive than the other leaf blowers out there, but I think it's worth it for the extra features."
}
'2'   # Notice: parsed as str '2', not int 2!
```

---

## 3. Modern Production LangChain: Pydantic + `.with_structured_output()`

### A. Andrew Ng's Leaf-Blower Example — Modernized with Pydantic
```python
# MODERN LANGCHAIN (OpenAI or Vertex AI + Pydantic)
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

class ReviewExtraction(BaseModel):
    gift: bool = Field(description="Was the item purchased as a gift for someone else? True if yes, False if not or unknown.")
    delivery_days: int = Field(description="How many days did it take for the product to arrive? Output -1 if not found.")
    price_value: list[str] = Field(description="Extract any sentences about the value or price.")

prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract the requested product review details accurately."),
    ("human", "{text}"),
])

chat = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
chain = prompt | chat.with_structured_output(ReviewExtraction)

result = chain.invoke({"text": customer_review})
print("Result:", result)
print("Types:", type(result.gift), type(result.delivery_days), type(result.price_value))
```

**Sample Execution Flow & Output:**
```text
Step 1 [prompt]         -> Formats SystemMessage + HumanMessage(customer_review)
Step 2 [structured_llm] -> Enforces ReviewExtraction JSON schema natively on the model
Step 3 [Pydantic]       -> Validates & coerces into ReviewExtraction instance

Result: ReviewExtraction(
    gift=True,
    delivery_days=2,
    price_value=["It's slightly more expensive than the other leaf blowers out there, but I think it's worth it for the extra features."]
)
Types: <class 'bool'> <class 'int'> <class 'list'>
```

### B. Our Custom Teaching Example: Cloud Incident Triage Extractor (GCP Vertex AI → BigQuery/SQL Ready)
When inserting AI extractions into **BigQuery** or **PostgreSQL**, strict enums (`Literal`) and validated types prevent database write failures:

```python
# OUR CUSTOM EXAMPLE: Incident Triage Extractor on GCP Vertex AI (Gemini)
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_vertexai import ChatVertexAI

class IncidentTriage(BaseModel):
    severity: Literal["P1", "P2", "P3"] = Field(description="P1=outage, P2=degraded, P3=minor")
    gcp_service: Literal["cloud_run", "vertex_ai", "bigquery", "iam", "other"]
    needs_pagerduty: bool = Field(description="True only for P1 production outages")
    summary: str = Field(description="One-sentence engineering summary")

triage_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an SRE triage assistant. Extract structured incident metadata."),
    ("human", "Alert log:\n{alert_text}"),
])

gemini = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0)
triage_chain = triage_prompt | gemini.with_structured_output(IncidentTriage)

incident = triage_chain.invoke({
    "alert_text": "Cloud Run service 'rag-api' returning HTTP 503 for 100% of users in us-central1 since 09:15 UTC."
})

print(incident.model_dump())
```

**Sample Execution Flow & Output:**
```text
Step 1 [triage_prompt] -> Formats SRE system prompt + alert log
Step 2 [Vertex AI]     -> Gemini 2.5 Flash returns schema-constrained JSON matching IncidentTriage
Step 3 [model_dump()]  -> Converts validated Pydantic object to a clean dict for BigQuery/SQL insert

{
  'severity': 'P1',
  'gcp_service': 'cloud_run',
  'needs_pagerduty': True,
  'summary': "Cloud Run service 'rag-api' in us-central1 is experiencing a complete 503 outage since 09:15 UTC."
}
```

---

## Evolution Summary

| Aspect | Classic Course (2023) | Modern Production (Current) |
|---|---|---|
| **Mechanism** | Prompt-injected text rules (`format_instructions`) | Native model JSON Schema / Tool Calling |
| **Schema Definition** | `ResponseSchema` + `StructuredOutputParser` | **Pydantic `BaseModel`** + `.with_structured_output()` |
| **Type Safety** | Weak (`delivery_days` often parsed as `"2"` string) | **Strict** (`bool`, `int`, `list[str]`, `Literal` enums, nested models) |
| **Boilerplate** | Duplicate descriptions in prompt & schema | Single source of truth in Pydantic class |
