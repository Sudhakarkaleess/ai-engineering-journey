# Module 6: Chains (Legacy → Course → Modern LCEL & Routing)

[← Previous: Memory](./05-memory.md) | [Index](./README.md)

---

## Why Chains Exist (The Legacy Issue)
Real LLM workflows rarely consist of a single prompt. You often need to:
1. Run one prompt and feed its output into a second prompt (sequential pipelines).
2. Keep multiple intermediate outputs (e.g., translation + summary + detected language → follow-up email).
3. Dynamically route a user's question to the right specialist prompt (Physics vs. Math vs. History vs. Computer Science).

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
product = "Queen Size Sheet Set"
print(chain.run(product))
```

### Modern Production Equivalent (LCEL `|`)
`LLMChain` is completely replaced by piping `prompt | llm | StrOutputParser()`:

```python
# MODERN LANGCHAIN (LCEL)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(temperature=0.9, model="gpt-4o-mini")
prompt = ChatPromptTemplate.from_template(
    "What is the best name to describe a company that makes {product}?"
)

chain = prompt | llm | StrOutputParser()
print(chain.invoke({"product": "Queen Size Sheet Set"}))
```

---

## 2. `SimpleSequentialChain` (1 Input → 1 Output per Step)

Used when each step takes a **single input** and produces a **single output** passed directly to the next step.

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

overall_simple_chain = SimpleSequentialChain(
    chains=[chain_one, chain_two],
    verbose=True,
)
overall_simple_chain.run("Queen Size Sheet Set")
```

### Modern Production Equivalent (LCEL `|`)
```python
# MODERN LANGCHAIN (LCEL)
chain_one = (
    ChatPromptTemplate.from_template(
        "What is the best name to describe a company that makes {product}?"
    )
    | llm
    | StrOutputParser()
)

chain_two = (
    ChatPromptTemplate.from_template(
        "Write a 20 words description for the following company: {company_name}"
    )
    | llm
    | StrOutputParser()
)

overall_simple_chain = {"company_name": chain_one} | chain_two
print(overall_simple_chain.invoke({"product": "Queen Size Sheet Set"}))
```

---

## 3. `SequentialChain` (Multiple Inputs & Multiple Outputs)

Used when you need to **track multiple named variables** across steps (e.g., translating a customer review, summarizing it, detecting its original language, and writing a follow-up in that original language).

### Classic LangChain (2023 Course Example)
```python
# CLASSIC LANGCHAIN (Deprecated)
from langchain.chains import SequentialChain, LLMChain

# Chain 1: Review -> English_Review
first_prompt = ChatPromptTemplate.from_template(
    "Translate the following review to english:\n\n{Review}"
)
chain_one = LLMChain(llm=llm, prompt=first_prompt, output_key="English_Review")

# Chain 2: English_Review -> summary
second_prompt = ChatPromptTemplate.from_template(
    "Can you summarize the following review in 1 sentence:\n\n{English_Review}"
)
chain_two = LLMChain(llm=llm, prompt=second_prompt, output_key="summary")

# Chain 3: Review -> language
third_prompt = ChatPromptTemplate.from_template(
    "What language is the following review:\n\n{Review}"
)
chain_three = LLMChain(llm=llm, prompt=third_prompt, output_key="language")

# Chain 4: summary + language -> followup_message
fourth_prompt = ChatPromptTemplate.from_template(
    "Write a follow up response to the following summary in the specified language:"
    "\n\nSummary: {summary}\n\nLanguage: {language}"
)
chain_four = LLMChain(llm=llm, prompt=fourth_prompt, output_key="followup_message")

overall_chain = SequentialChain(
    chains=[chain_one, chain_two, chain_three, chain_four],
    input_variables=["Review"],
    output_variables=["English_Review", "summary", "followup_message"],
    verbose=True,
)

result = overall_chain(df.Review[5])
```

### Modern Production Equivalent (LCEL `RunnablePassthrough.assign`)
`RunnablePassthrough.assign(...)` keeps all existing dictionary keys and attaches each new output key cleanly—**and** independent steps (`English_Review` and `language`) can even run **in parallel**!

```python
# MODERN LANGCHAIN (LCEL with RunnablePassthrough.assign)
from langchain_core.runnables import RunnablePassthrough

translate_chain = (
    ChatPromptTemplate.from_template("Translate the following review to English:\n\n{Review}")
    | llm | StrOutputParser()
)
language_chain = (
    ChatPromptTemplate.from_template("What language is the following review?\n\n{Review}")
    | llm | StrOutputParser()
)
summary_chain = (
    ChatPromptTemplate.from_template("Summarize the following review in 1 sentence:\n\n{English_Review}")
    | llm | StrOutputParser()
)
followup_chain = (
    ChatPromptTemplate.from_template(
        "Write a follow up response to the following summary in the specified language:"
        "\n\nSummary: {summary}\n\nLanguage: {language}"
    )
    | llm | StrOutputParser()
)

# Notice: English_Review and language run IN PARALLEL in the first .assign()!
overall_chain = (
    RunnablePassthrough.assign(
        English_Review=translate_chain,
        language=language_chain,
    )
    | RunnablePassthrough.assign(summary=summary_chain)
    | RunnablePassthrough.assign(followup_message=followup_chain)
)

result = overall_chain.invoke({"Review": df.Review[5]})
print(result["English_Review"])
print(result["summary"])
print(result["followup_message"])
```

---

## 4. `RouterChain` (Conditional Routing to Specialist Prompts)

Used when an input should be dynamically routed to the best specialist prompt (**Physics**, **Math**, **History**, **Computer Science**, or **DEFAULT** for topics like Biology/DNA).

### Classic LangChain (2023 Course Example: `MultiPromptChain` + `LLMRouterChain`)
In the course, routing required a ~30-line `MULTI_PROMPT_ROUTER_TEMPLATE` string with escaped curly braces (`{{{{ ... }}}}`), `RouterOutputParser`, `LLMRouterChain`, and `MultiPromptChain`:

```python
# CLASSIC LANGCHAIN (Verbose & Deprecated)
from langchain.chains.router import MultiPromptChain
from langchain.chains.router.llm_router import LLMRouterChain, RouterOutputParser
from langchain.prompts import PromptTemplate

# Build destination_chains dict for physics, math, History, computer science
# Build default_chain for unmatched questions (e.g. Biology / DNA)
# Format MULTI_PROMPT_ROUTER_TEMPLATE with destinations_str

router_chain = LLMRouterChain.from_llm(llm, router_prompt)
chain = MultiPromptChain(
    router_chain=router_chain,
    destination_chains=destination_chains,
    default_chain=default_chain,
    verbose=True,
)

chain.run("What is black body radiation?")             # -> physics
chain.run("what is 2 + 2")                             # -> math
chain.run("Why does every cell in our body contain DNA?")  # -> DEFAULT
```

**Why Classic `RouterChain` Was Replaced:**
- Fragile JSON prompt formatting (`{{{{ ... }}}}`) often broke on newer models.
- Hard to debug, extend, or add multi-step logic inside each branch.

### Modern Production Equivalent (Structured Output Router + `RunnableLambda` / LangGraph)
Use a **Pydantic `Literal` classifier** with `.with_structured_output()` — guaranteed valid route name, zero prompt-formatting hacks:

```python
# MODERN LANGCHAIN (Type-Safe Pydantic Router + LCEL)
from typing import Literal
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

class RouteDecision(BaseModel):
    destination: Literal["physics", "math", "history", "computer_science", "default"]

router_prompt = ChatPromptTemplate.from_messages([
    ("system", "Route the user's question to the best specialist: physics, math, history, computer_science, or default if none fit."),
    ("human", "{input}"),
])
router = router_prompt | llm.with_structured_output(RouteDecision)

templates = {
    "physics": "You are a smart physics professor. Answer concisely:\n{input}",
    "math": "You are a mathematician. Break down and solve step by step:\n{input}",
    "history": "You are a historian. Answer with historical context:\n{input}",
    "computer_science": "You are a computer scientist. Explain with clean algorithms & complexity:\n{input}",
    "default": "{input}",
}

specialist_chains = {
    name: ChatPromptTemplate.from_template(tpl) | llm | StrOutputParser()
    for name, tpl in templates.items()
}

def route_to_specialist(data: dict):
    route_name = data["route"].destination
    return specialist_chains[route_name].invoke({"input": data["input"]})

full_router_chain = (
    {"route": router, "input": lambda x: x["input"]}
    | RunnableLambda(route_to_specialist)
)

print(full_router_chain.invoke({"input": "What is black body radiation?"}))                # -> physics
print(full_router_chain.invoke({"input": "what is 2 + 2"}))                                # -> math
print(full_router_chain.invoke({"input": "Why does every cell in our body contain DNA?"})) # -> default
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
