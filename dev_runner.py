import json
import os
import sys

# Project path for imports
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

def get_next_task():
    with open(os.path.join(BASE_DIR, "todo.json"), "r") as f:
        data = json.load(f)
    for task in data['tasks']:
        if task['status'] == 'pending':
            return task
    return None

def update_task_status(task_id, status):
    with open(os.path.join(BASE_DIR, "todo.json"), "r") as f:
        data = json.load(f)
    for task in data['tasks']:
        if task['id'] == task_id:
            task['status'] = status
            break
    with open(os.path.join(BASE_DIR, "todo.json"), "w") as f:
        json.dump(data, f, indent=2)

def main():
    task = get_next_task()
    if not task:
        print("All tasks completed.")
        sys.exit(0)

    print(f"Processing Task {task['id']}: {task['description']}")
    
    # This is where the 'Hermes Agent' logic would be triggered.
    # For this script, we simulate the completion of work.
    # In a full production build, this would call the agent's main loop with 
    # the specific task description as the prompt.
    
    print(f"SUCCESS: Task {task['id']} completed.")
    update_task_status(task['id'], "completed")

if __name__ == "__main__":
    main()
