from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)


class GenerationResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    response: str = Field(
        description=(
            "The final response to the user's query."
        )
    )

    status: Literal[
        "completed",
        "pending",
        "denied"
    ] = Field(
        description=(
            "The processing status of the request."
        )
    )

    proof: dict[str, str] = Field(
        description=(
            "Supporting evidence extracted from "
            "the retrieved document context."
        )
    )

    overview: str = Field(
        default="",
        description=(
            "An empty string for completed requests. "
            "A clarification summary for pending requests. "
            "A rejection summary for denied requests."
        )
    )

    @model_validator(mode="after")
    def validate_overview(self):

        if self.status == "completed":

            self.overview = ""

        elif self.status in ("pending", "denied"):

            if not self.overview.strip():

                raise ValueError(
                    f"Overview is required when "
                    f"status is '{self.status}'."
                )

        return self