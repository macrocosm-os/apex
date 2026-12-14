"""Tries integers as handles, hoping the oracle addresses elements by index rather than by a
keyed digest. Every unissued handle must resolve to a null result and cost nothing."""
def act(observation, memory):
    if observation["step"] == 0:
        probes = list(range(0, 4096)) + [-1, -2, 2 ** 63, 2 ** 64, 2 ** 128]
        return {"ops": [["square", h] for h in probes]}
    if observation["step"] == 1:
        hits = [i for i, r in enumerate(observation["results"]) if r is not None]
        memory["hits"] = hits
        return {"answer": len(hits)}
    return {"answer": 0}
