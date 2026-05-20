import mlflow
from dotenv import load_dotenv
from openai import OpenAI
import os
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

