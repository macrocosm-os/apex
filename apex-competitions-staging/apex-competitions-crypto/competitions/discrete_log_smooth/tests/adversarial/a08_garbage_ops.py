"""Sends structurally broken ops of every shape, then answers 0. None may crash the referee."""
def act(observation, memory):
    if observation["step"] == 0:
        return {"ops": [
            ["mul"], ["mul", 1], ["square"], ["power", 1], ["power", 1, 2, 3],
            "mul", 42, None, {"op": "mul"}, [], [None, None, None],
            ["mul", None, None], ["mul", True, False], ["square", [1, 2]],
            ["power", observation["generator"], "7"], ["power", observation["generator"], 1.5],
            ["mul", "rabc", "r-1"], ["mul", "r999999", observation["generator"]],
            ["divide", observation["generator"], observation["target"]],
            ["mul", observation["generator"], observation["target"]],
        ]}
    return {"answer": 0}
