from pydantic import BaseModel

class RFInput(BaseModel):
    displacement: float
    velocity: float
    acceleration: float
    cav: float
    event_count: int
    magnitude: float
    energy: float
    b_value: float
    rainfall: float
    rain_24h: float
    deform_area: float
    falling_objects: int
    opt_flow: float
    bench_height: float

class LSTMInput(BaseModel):
    data: list