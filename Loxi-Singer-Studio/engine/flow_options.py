"""Flow matching parameters shared by the editor and standalone worker."""

STEPS = (1, 128)
CFG = (0.0, 10.0)
DEFAULT_STEPS = 32
DEFAULT_CFG = 3.0


def flow_options(values=None, *, strict=False):
    """Recover individual invalid preferences, but reject invalid inference jobs."""
    values = values if isinstance(values, dict) else {}
    steps = values.get("steps", DEFAULT_STEPS)
    cfg = values.get("cfg", DEFAULT_CFG)
    if type(steps) is not int or not STEPS[0] <= steps <= STEPS[1]:
        if strict:
            raise ValueError(f"Invalid flow matching steps: {steps}")
        steps = DEFAULT_STEPS
    if type(cfg) not in (int, float) or not CFG[0] <= cfg <= CFG[1]:
        if strict:
            raise ValueError(f"Invalid CFG: {cfg}")
        cfg = DEFAULT_CFG
    return {"steps": steps, "cfg": float(cfg)}


MEANFLOW_STEPS = (1, 2, 4, 8)


def distilled_steps(value):
    return value if type(value) is int and value in MEANFLOW_STEPS else 4


def model_options(job, model):
    if getattr(model, "meanflow", False) is True:
        job = {"steps": 4, "cfg": 0.0, **job}
        if job["steps"] not in MEANFLOW_STEPS:
            raise ValueError("MeanFlow supports 1, 2, 4 or 8 steps.")
        if job["cfg"] != 0:
            raise ValueError("MeanFlow has built-in guidance. Set CFG to zero.")
    return flow_options(job, strict=True)
