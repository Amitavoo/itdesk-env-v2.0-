import os
import json
import time
import requests
from openai import OpenAI
from itdesk_env.graders import Grader
from itdesk_env.models import State

# --- Configuration ---
ENV_URL = "http://127.0.0.1:8000"
API_BASE_URL = "https://api.x.ai/v1"
# Grok-beta or grok-2-1212 are common models. Using grok-beta for broad compatibility.
MODEL_NAME = "grok-beta" 
XAI_API_KEY = os.environ.get("XAI_API_KEY", "")

os.environ["OPENAI_API_KEY"] = XAI_API_KEY # Setting for environment variable if needed by other components

grader = Grader()
TASKS = ["easy", "medium", "hard"]

client = OpenAI(
    api_key=XAI_API_KEY,
    base_url=API_BASE_URL
)

def call_reset() -> dict:
    """Call the reset endpoint to spin up a new ticket."""
    response = requests.post(f"{ENV_URL}/reset", json={})
    response.raise_for_status()
    return response.json()

def call_step(action_dict: dict) -> dict:
    """Call the step endpoint with the formatted action."""
    response = requests.post(f"{ENV_URL}/step", json=action_dict)
    response.raise_for_status()
    return response.json()

def call_state() -> dict:
    """Retrieve full internal state for grading."""
    response = requests.get(f"{ENV_URL}/state")
    response.raise_for_status()
    return response.json()

def format_prompt(observation: dict) -> tuple[str, str]:
    """Format the observation securely into a prompt for the LLM."""
    sys_prompt = (
        "You are an IT Helpdesk Triage Agent. You must output exactly one JSON object representing your action.\n"
        "Valid action_types:\n"
        " - classify_issue (requires 'category' inside parameters)\n"
        " - set_priority (requires 'severity' inside parameters)\n"
        " - assign_team (requires 'team' inside parameters)\n"
        " - escalate_incident\n"
        " - flag_duplicate_cluster\n"
        " - resolve_ticket\n"
        " - noop\n\n"
        "Example output:\n"
        "{\n"
        '  "action_type": "assign_team",\n'
        '  "parameters": {"team": "network_team"}\n'
        "}\n\n"
        "Analyze the provided observation and generate the best next action to correctly route and resolve this IT ticket.\n"
        "Only output pure JSON. Do not write markdown or explanations."
    )
    
    user_prompt = f"Current Observation:\n{json.dumps(observation, indent=2)}"
    return sys_prompt, user_prompt

def parse_llm_response(response_text: str) -> dict:
    """Safely parse the LLM action response. Throws exception if parsing fails."""
    text = response_text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())

def run_task(task_name: str) -> float:
    """Run an entire trajectory for a specific task and evaluate the final score."""
    print(f"\\n--- Starting Task: {task_name.upper()} with Grok ---")
    
    try:
        observation = None
        # Loop reset until the randomly selected scenario matches the requested task
        for _ in range(50):
            obs = call_reset()
            task_tag_map = {"easy": "-E", "medium": "-M", "hard": "-H"}
            if task_tag_map[task_name] in obs.get("ticket_id", ""):
                observation = obs
                break
                
        if not observation:
             print(f"Failed to cleanly initialize {task_name} task.")
             return 0.01
             
        done = False
        step_count = 0
        max_steps = observation.get("max_steps", 15)
        
        while not done and step_count < max_steps:
            sys_prompt, user_prompt = format_prompt(observation)
            action_dict = None
            
            try:
                completion = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.0,
                )
                response_text = completion.choices[0].message.content
                print(f"Grok Raw Response: {response_text}") # Debug log
                action_dict = parse_llm_response(response_text)
            except Exception as e:
                print(f"Grok API Call Failed: {e}.")
                return 0.01
                
            print(f"Step {step_count+1} | Action Taken: {action_dict.get('action_type')} | Parameters: {action_dict.get('parameters')}")
            
            step_res = call_step(action_dict)
            if step_res:
                observation = step_res.get("observation", {})
                done = step_res.get("done", True)
            else:
                done = True
            step_count += 1
            time.sleep(0.5) # Slight delay for Grok if rate-limited
            
        full_state = call_state()
        internal_state_dict = full_state.get("internal_state", {})
        final_state = State(**internal_state_dict)
        
        score = grader.evaluate(final_state, task_name)
        # Clamp strictly within (0, 1) — validator rejects 0.0 and 1.0
        score = max(0.01, min(0.99, score))
        print(f"Task {task_name.upper()} Final Score: {score}")
        return score
        
    except Exception as e:
        print(f"Error during execution of {task_name}: {e}")
        return 0.01

def main():
    print("========================================")
    print(" Running Grok Inference for ITDesk-Env")
    print("========================================")
    print(f"API Base URL: {API_BASE_URL}")
    print(f"Target Model: {MODEL_NAME}")
    print("========================================\n")
    
    total_score = 0.0
    scores = {}
    
    for task in TASKS:
        score = run_task(task)
        scores[task] = score
        total_score += score
        
    print("\n====================")
    print("EVALUATION COMPLETE")
    print("====================")
    for task, score in scores.items():
        print(f" - {task.capitalize()}: {score:.2f} / 1.00")
        
    print(f"Total Cumulative Score: {total_score:.2f} / {len(TASKS)}.00")

if __name__ == "__main__":
    main()
