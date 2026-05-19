import mlflow
from dotenv import load_dotenv
from openai import OpenAI
import os
from mlflow.genai import scorer
load_dotenv()

prompt_v3 = """
                You are a helpful assistant who answers the provided question concisely and precisely.
                Question: {{question}} and {{user_name}}
            """

#mlflow.genai.register_prompt(name="FAQ-BOT", template=prompt_v3, commit_message="Version 3 Prompt")

prompt_model1 = mlflow.genai.load_prompt("prompts:/FAQ-BOT/2")
#print(prompt_model1.format(question="How's the weather like?", allow_partial=True))

api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=api_key)

message = prompt_model1.format(question = "What is the commercial city of Myanmar?")

response = client.chat.completions.create(
    model = "gpt-5.2",
    messages=[{"role":"user","content":message}]
)

print(response.choices[0].message.content)

mlflow.set_experiment("Prompt Evaluation")

def predict_function(question):
    prompt_model1 = mlflow.genai.load_prompt("prompts:/FAQ-BOT/2")
    message = prompt_model1.format(question = question)
    response = client.chat.completions.create(
        model = "gpt-5.2",
        messages=[{"role":"user","content":message}]
    )
    output = response.choices[0].message.content
    return output


data = [
    {
        "inputs":{"question":"Who was the noble prize winner in Myanmar"},
        "expectations":{"expected_response":"Daw Aung San Suu Kyi"},
        
    },
    {
        "inputs":{"question":"What is the famous food in Myanmar"},
        "expectations":{"expected_response":"Lat-Phat"},
    },
    {
        "inputs":{"question":"What is Myanmar majority religion?"},
        "expectations":{"expected_response":"Buddhism"},
        
    }
]
@scorer
def exact_match(inputs,outputs,expectations):
    match = outputs == expectations['expected_response']
    return match

scorers = [
    mlflow.genai.scorers.Correctness(),
    mlflow.genai.scorers.Guidelines(name="is_professional",guidelines="The answer should be professional"),
    exact_match
]

mlflow.genai.evaluate(
    data=data,
    scorers=scorers,
    predict_fn=predict_function
)

