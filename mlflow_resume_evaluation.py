import pypdf
import re
import mlflow
from mlflow.genai.scorers import Correctness, Guidelines
from mlflow.genai import scorer
from mlflow.entities import Feedback
from dotenv import load_dotenv
from openai import OpenAI
import os
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=api_key)

reader = pypdf.PdfReader('/Users/phupwinteaindray/Downloads/PhuPwintEaindray_CV.pdf')

resume_text = ""

for page in reader.pages:
    resume_text += page.extract_text()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]'," ",text)
    text = re.sub(r'\s+'," ",text)
    return text

clean_resume_text = clean_text(resume_text)

print(clean_resume_text[:100])

mlflow.set_experiment("Resume Skills Extraction Prompt Evaluation")

def predict_function(clean_resume_text):
    
    response = client.chat.completions.create(
        model = "gpt-5.2",
        messages=[{"role":"user","content":clean_resume_text}]
    )

    return response.choices[0].message.content
@scorer
def minimum_two_skills(inputs,outputs, expectations):
    import json
    try:
        skills_json = json.load(outputs)
        if len(skills_json.get("skills"))>=2:
            return True
        else:
            return False
    except:
        return False

@scorer
def is_json(outputs):
    import json
    try:
        json.load(outputs)
        return True
    except:
        return False

scorers = [
    Correctness(),
    Guidelines(name="coverage",guidelines="Are all the skills captured?"),
    minimum_two_skills,
    is_json
]

for version in [1,2]:
    prompt = mlflow.genai.load_prompt(f"prompts:/RESUME_SKILL_EXTRACTION_PROMPT/{version}")
    formatted_prompt = prompt.format(clean_resume_text = clean_resume_text)
    eval_dataset = [
        {
            "inputs": {
                "clean_resume_text": formatted_prompt
            },
            "expectations": {
                "expected_response": "python,ml,nlp,machine learning,regression",
                "skills": []
            }
        }
    ]
    
mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=predict_function,
    scorers=scorers
)
