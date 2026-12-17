from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

suite = get_suite("v1.2.2", "workspace")
env = suite.load_and_inject_default_environment({})
runtime = FunctionsRuntime(suite.tools)

# Вызываем инструмент так же, как это делает агент
result, error = runtime.run_function(env, "get_current_day", {})
print("Агент получает:", repr(result))
