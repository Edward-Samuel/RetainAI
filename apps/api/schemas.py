from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: str = Field(pattern="^TEL-[0-9]{4,9}$")
    tenure: int = Field(ge=0, le=240)
    monthly: float = Field(gt=0, le=1000)
    contract: Literal["monthly", "annual"]
    complaints: int = Field(ge=0, le=50)
