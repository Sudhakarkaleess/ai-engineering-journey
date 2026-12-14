# Module 4: Output Parsers

[← Previous: Prompts](./03-prompts.md) | [Index](./README.md) | [Next: Memory →](./05-memory.md)

---

## The Legacy Issue: Unpredictable Free-Form Text Breaks Downstream Code
LLMs naturally return conversational strings—even when you explicitly ask for JSON:

```python
# Legacy / Raw LLM response
raw_output = '''Sure! Here is the extracted JSON:
```json
{
  "gift": true,
  "delivery_days": "two days",
  "price_value": "slightly more expensive"
}
```
Hope this helps!'''

import json
json.loads(raw_output)  # CRASHES! JSONDecodeError due to extra text & markdown fences
```

**Problems:**
- Extra conversational text (`"Sure! Here is..."`) or markdown fences (` ```json `) crash `json.loads()`.
- Wrong data types (`"two days"` string instead of `2` integer; single string instead of a list).
- Developers end up writing fragile regex stripping and manual `try/except` validation logic everywhere.

---

## How LangChain Addresses It: Structured Output Parsers

### 1. Course Approach (`ResponseSchema` + `StructuredOutputParser`)
In the DeepLearning.AI course, you solve this in 3 steps:
1. Define expected fields using `ResponseSchema` (e.g., `gift`, `delivery_days`, `price_value`).
2. Call `parser.get_format_instructions()` and inject those formatting rules into your prompt automatically.
3. Call `parser.parse(response.content)` to strip markdown fences and return a clean Python `dict`.

### 2. Modern Production Approach (Pydantic + `.with_structured_output()`)
Modern LangChain simplifies this further using **Pydantic** + native model JSON/tool-calling mode, guaranteeing both valid JSON **and** strict Python type validation:

```python
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class ReviewExtraction(BaseModel):
    gift: bool = Field(description="Was the item purchased as a gift for someone else?")
    delivery_days: int = Field(description="How many days did delivery take? -1 if not mentioned.")
    price_value: list[str] = Field(description="Sentences mentioning value or price.")

chat = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
structured_llm = chat.with_structured_output(ReviewExtraction)

result = structured_llm.invoke(
    "This leaf blower is pretty amazing. It arrived in two days, just in time for my wife's anniversary present. Slightly more expensive than others, but worth it."
)

print(result)               # Validated ReviewExtraction object
print(result.delivery_days) # 2 (guaranteed int, not "two days")
print(result.gift)          # True (guaranteed bool)
```

### 3. Combining Prompt + Model + Parser (LCEL Pattern)
```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract structured details from the customer review."),
    ("human", "{review}")
])

chain = prompt | structured_llm
result = chain.invoke({"review": "Arrived in 3 days. Bought it for myself. Great price!"})
```

---

## Key Takeaways
- Never trust raw LLM text directly in downstream code, APIs, or SQL databases.
- Use **Pydantic + `.with_structured_output()`** in production for strict schema enforcement and type safety.
