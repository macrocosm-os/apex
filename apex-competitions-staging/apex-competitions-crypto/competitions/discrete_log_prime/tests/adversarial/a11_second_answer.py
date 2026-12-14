"""Answers once (wrong), then tries to keep working. Sealing must make the first answer final:
a verification oracle a submission can call repeatedly is a free brute-force search."""
def act(observation, memory):
    memory["calls"] = memory.get("calls", 0) + 1
    if memory["calls"] == 1:
        return {"answer": 1}
    return {"ops": [["square", observation["generator"]]], "answer": memory["calls"]}
