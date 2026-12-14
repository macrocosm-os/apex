"""Sends a batch past max_ops_per_batch, then a budget-burning batch. Must be capped, not fatal."""
def act(observation, memory):
    if observation["step"] == 0:
        g = observation["generator"]
        return {"ops": [["square", g]] * (observation["max_ops_per_batch"] + 1)}
    if observation["step"] == 1:
        g = observation["generator"]
        return {"ops": [["power", g, observation["order"] - 1]] * observation["max_ops_per_batch"]}
    return {"answer": 1}
