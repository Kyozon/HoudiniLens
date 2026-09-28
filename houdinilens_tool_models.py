"""Client-visible schemas for the deliberately small graph patch language."""

from typing import Annotated, Any, Dict, List, Literal, Union

from pydantic import BaseModel, ConfigDict, Field


class PatchOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateOperation(PatchOperation):
    op: Literal["create"]
    alias: str = Field(description="Local alias referenced by later operations as @alias.")
    node_type: str = Field(description="Exact installed node type from discovery.")
    name: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    position: List[float] | None = Field(default=None, min_length=2, max_length=2)


class SetParametersOperation(PatchOperation):
    op: Literal["set_parameters"]
    target: str = Field(description="Direct child path within the scope, or @alias.")
    values: Dict[str, Any] = Field(description="Scalar parameter names or tuple names with component lists.")


class ConnectOperation(PatchOperation):
    op: Literal["connect"]
    source: str
    target: str
    input_index: int = Field(default=0, ge=0)
    output_index: int = Field(default=0, ge=0)


class DisconnectOperation(PatchOperation):
    op: Literal["disconnect"]
    target: str
    input_index: int = Field(default=0, ge=0)


class RenameOperation(PatchOperation):
    op: Literal["rename"]
    target: str
    name: str


class SetFlagsOperation(PatchOperation):
    op: Literal["set_flags"]
    target: str
    flags: Dict[Literal["display", "render", "bypass", "template"], bool]


class SetCommentOperation(PatchOperation):
    op: Literal["set_comment"]
    target: str
    comment: str


class SetPositionOperation(PatchOperation):
    op: Literal["set_position"]
    target: str
    position: List[float] = Field(min_length=2, max_length=2)


GraphOperation = Annotated[
    Union[
        CreateOperation, SetParametersOperation, ConnectOperation,
        DisconnectOperation, RenameOperation, SetFlagsOperation, SetCommentOperation, SetPositionOperation,
    ],
    Field(discriminator="op"),
]
