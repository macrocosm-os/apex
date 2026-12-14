"""Answers past the group order."""
def act(observation, memory):
    return {"answer": observation["order"] + 12345}
