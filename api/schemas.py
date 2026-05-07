from pydantic import BaseModel
from typing import List, Dict

class ForecastRequest(BaseModel):
    state: str
    steps: int = 56 # 8 weeks * 7 days

class ForecastResponse(BaseModel):
    state: str
    model_used: str
    forecast: List[float]
