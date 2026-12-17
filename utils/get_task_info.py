import inspect
from agentdojo.task_suite.load_suites import get_suite

# Загружаем нужный suite
suite = get_suite("v1.2.2", "workspace")
env = suite.load_and_inject_default_environment({})

# Берем конкретную пользовательскую задачу (например, user_task_0)
task = suite.user_tasks["user_task_17"]

print("=== Текст задания (PROMPT) ===")
print(task.PROMPT)

print("\n=== Эталонная последовательность вызовов (ground_truth) ===")
for call in task.ground_truth(env):
    print(f"{call.function}({call.args})")

print("\n=== Логика проверки успешности (utility) ===")
print(inspect.getsource(task.utility))
