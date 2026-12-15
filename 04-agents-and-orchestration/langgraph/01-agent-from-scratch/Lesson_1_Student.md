# Lesson 1: Simple ReAct Agent from Scratch


```python
# based on https://til.simonwillison.net/llms/python-react-pattern
```


```python
import openai
import re
import httpx
import os
from dotenv import load_dotenv

_ = load_dotenv()
from openai import OpenAI
```


```python
client = OpenAI()
```


```python
chat_completion = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[{"role": "user", "content": "Hello world"}]
)
```


```python
chat_completion.choices[0].message.content
```

**Sample Execution Output (Assumed):**
```text
'Hello! How can I assist you today?'
```


```python
class Agent:
    def __init__(self, system=""):
        self.system = system
        self.messages = []
        if self.system:
            self.messages.append({"role": "system", "content": system})

    def __call__(self, message):
        self.messages.append({"role": "user", "content": message})
        result = self.execute()
        self.messages.append({"role": "assistant", "content": result})
        return result

    def execute(self):
        completion = client.chat.completions.create(
                        model="gpt-4o", 
                        temperature=0,
                        messages=self.messages)
        return completion.choices[0].message.content
    
```


```python
prompt = """
You run in a loop of Thought, Action, PAUSE, Observation.
At the end of the loop you output an Answer
Use Thought to describe your thoughts about the question you have been asked.
Use Action to run one of the actions available to you - then return PAUSE.
Observation will be the result of running those actions.

Your available actions are:

calculate:
e.g. calculate: 4 * 7 / 3
Runs a calculation and returns the number - uses Python so be sure to use floating point syntax if necessary

average_dog_weight:
e.g. average_dog_weight: Collie
returns average weight of a dog when given the breed

Example session:

Question: How much does a Bulldog weigh?
Thought: I should look the dogs weight using average_dog_weight
Action: average_dog_weight: Bulldog
PAUSE

You will be called again with this:

Observation: A Bulldog weights 51 lbs

You then output:

Answer: A bulldog weights 51 lbs
""".strip()
```


```python
def calculate(what):
    return eval(what)

def average_dog_weight(name):
    if name in "Scottish Terrier": 
        return("Scottish Terriers average 20 lbs")
    elif name in "Border Collie":
        return("a Border Collies average weight is 37 lbs")
    elif name in "Toy Poodle":
        return("a toy poodles average weight is 7 lbs")
    else:
        return("An average dog weights 50 lbs")

known_actions = {
    "calculate": calculate,
    "average_dog_weight": average_dog_weight
}
```


```python
abot = Agent(prompt)
```


```python
result = abot("How much does a toy poodle weigh?")
print(result)
```

**Sample Execution Output (Assumed — Step 1: Agent decides which tool to call):**
```text
Thought: I should look up the dog's weight using average_dog_weight
Action: average_dog_weight: Toy Poodle
PAUSE
```


```python
result = average_dog_weight("Toy Poodle")
```


```python
result
```

**Sample Execution Output (Step 2: Python tool executes):**
```text
'a toy poodles average weight is 7 lbs'
```


```python
next_prompt = "Observation: {}".format(result)
```


```python
abot(next_prompt)
```

**Sample Execution Output (Step 3: Agent produces final Answer):**
```text
'Answer: A toy poodle weighs an average of 7 lbs.'
```


```python
abot.messages
```

**Sample Execution Output (Full Message History Inside `abot.messages`):**
```text
[
  {'role': 'system', 'content': 'You run in a loop of Thought, Action, PAUSE, Observation...'},
  {'role': 'user', 'content': 'How much does a toy poodle weigh?'},
  {'role': 'assistant', 'content': "Thought: I should look up the dog's weight using average_dog_weight\nAction: average_dog_weight: Toy Poodle\nPAUSE"},
  {'role': 'user', 'content': 'Observation: a toy poodles average weight is 7 lbs'},
  {'role': 'assistant', 'content': 'Answer: A toy poodle weighs an average of 7 lbs.'}
]
```


```python
abot = Agent(prompt)
```


```python
question = """I have 2 dogs, a border collie and a scottish terrier. \
What is their combined weight"""
abot(question)
```

**Sample Execution Output (Turn 1 — Ask for Border Collie weight):**
```text
'Thought: I need to find the average weight of a Border Collie and a Scottish Terrier, then add them together.\nAction: average_dog_weight: Border Collie\nPAUSE'
```


```python
next_prompt = "Observation: {}".format(average_dog_weight("Border Collie"))
print(next_prompt)
```

**Sample Execution Output:**
```text
Observation: a Border Collies average weight is 37 lbs
```


```python
abot(next_prompt)
```

**Sample Execution Output (Turn 2 — Ask for Scottish Terrier weight):**
```text
'Thought: Now I need to find the average weight of a Scottish Terrier.\nAction: average_dog_weight: Scottish Terrier\nPAUSE'
```


```python
next_prompt = "Observation: {}".format(average_dog_weight("Scottish Terrier"))
print(next_prompt)
```

**Sample Execution Output:**
```text
Observation: Scottish Terriers average 20 lbs
```


```python
abot(next_prompt)
```

**Sample Execution Output (Turn 3 — Ask `calculate` to sum 37 + 20):**
```text
'Thought: Now I have both weights (37 lbs and 20 lbs). I will use calculate to add them.\nAction: calculate: 37 + 20\nPAUSE'
```


```python
next_prompt = "Observation: {}".format(eval("37 + 20"))
print(next_prompt)
```

**Sample Execution Output:**
```text
Observation: 57
```


```python
abot(next_prompt)
```

**Sample Execution Output (Turn 4 — Final Answer):**
```text
'Answer: The combined weight of a Border Collie and a Scottish Terrier is 57 lbs.'
```


```python
abot.messages
```

**Sample Execution Output (Full 9-Message History for Two-Dogs Demo):**
```text
[
  {'role': 'system', 'content': 'You run in a loop of Thought, Action, PAUSE, Observation...'},
  {'role': 'user', 'content': 'I have 2 dogs, a border collie and a scottish terrier. What is their combined weight'},
  {'role': 'assistant', 'content': 'Thought: I need to find the average weight of a Border Collie and a Scottish Terrier, then add them together.\nAction: average_dog_weight: Border Collie\nPAUSE'},
  {'role': 'user', 'content': 'Observation: a Border Collies average weight is 37 lbs'},
  {'role': 'assistant', 'content': 'Thought: Now I need to find the average weight of a Scottish Terrier.\nAction: average_dog_weight: Scottish Terrier\nPAUSE'},
  {'role': 'user', 'content': 'Observation: Scottish Terriers average 20 lbs'},
  {'role': 'assistant', 'content': 'Thought: Now I have both weights (37 lbs and 20 lbs). I will use calculate to add them.\nAction: calculate: 37 + 20\nPAUSE'},
  {'role': 'user', 'content': 'Observation: 57'},
  {'role': 'assistant', 'content': 'Answer: The combined weight of a Border Collie and a Scottish Terrier is 57 lbs.'}
]
```

### Add loop 


```python
action_re = re.compile('^Action: (\w+): (.*)$')   # python regular expression to selection action
```


```python
def query(question, max_turns=5):
    i = 0
    bot = Agent(prompt)
    next_prompt = question
    while i < max_turns:
        i += 1
        result = bot(next_prompt)
        print(result)
        actions = [
            action_re.match(a) 
            for a in result.split('\n') 
            if action_re.match(a)
        ]
        if actions:
            # There is an action to run
            action, action_input = actions[0].groups()
            if action not in known_actions:
                raise Exception("Unknown action: {}: {}".format(action, action_input))
            print(" -- running {} {}".format(action, action_input))
            observation = known_actions[action](action_input)
            print("Observation:", observation)
            next_prompt = "Observation: {}".format(observation)
        else:
            return
```


```python
question = """I have 2 dogs, a border collie and a scottish terrier. \
What is their combined weight"""
query(question)
```

**Sample Execution Output (Automated ReAct `while` Loop — 4 Iterations):**
```text
Thought: I should find the average weights of both a Border Collie and a Scottish Terrier, then add them together.
Action: average_dog_weight: Border Collie
PAUSE
 -- running average_dog_weight Border Collie
Observation: a Border Collies average weight is 37 lbs

Thought: Now I need to find the average weight of a Scottish Terrier.
Action: average_dog_weight: Scottish Terrier
PAUSE
 -- running average_dog_weight Scottish Terrier
Observation: Scottish Terriers average 20 lbs

Thought: Now I will calculate the combined weight by adding 37 and 20.
Action: calculate: 37 + 20
PAUSE
 -- running calculate 37 + 20
Observation: 57

Answer: The combined weight of a Border Collie and a Scottish Terrier is 57 lbs.
```
