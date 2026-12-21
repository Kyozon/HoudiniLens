"""Client-visible Pydantic schemas for the HoudiniLens v2.0 graph patch language."""

from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class PatchOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateOperation(PatchOperation):
    op: Literal["create"]
    alias: str = Field(description="Local alias referenced by later operations as @alias.")
    node_type: str = Field(description="Exact installed node type from discovery.")
    name: str
    parent: Optional[str] = Field(
        default=None,
        description="Optional parent @alias created earlier in this patch, or nested child path when allow_nested=True.",
    )
    parameters: Dict[str, Any] = Field(default_factory=dict)
    position: Optional[List[float]] = Field(default=None, min_length=2, max_length=2)
    color: Optional[List[float]] = Field(default=None, min_length=3, max_length=3)


class SetParametersOperation(PatchOperation):
    op: Literal["set_parameters"]
    target: str = Field(description="Child path within scope, or @alias.")
    values: Dict[str, Any] = Field(description="Scalar parameter names or tuple names with component lists.")


class SetExpressionOperation(PatchOperation):
    op: Literal["set_expression"]
    target: str
    parameter: str
    expression: str
    language: Literal["hscript", "python"] = "hscript"


class SetRampOperation(PatchOperation):
    op: Literal["set_ramp"]
    target: str
    parameter: str
    is_color: bool = False
    keys: List[float] = Field(min_length=1)
    values: List[Any] = Field(min_length=1)
    basis: str = "Linear"


class SetMultiparmOperation(PatchOperation):
    op: Literal["set_multiparm"]
    target: str
    parameter: str
    instances: List[Dict[str, Any]] = Field(
        description="List of dicts mapping instance parm templates (use '#' for 1-based index) to values."
    )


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


class ConnectNamedOperation(PatchOperation):
    op: Literal["connect_named"]
    source: str
    target: str
    input_name: str
    output_name: Optional[str] = None
    output_index: int = Field(default=0, ge=0)


class DisconnectNamedOperation(PatchOperation):
    op: Literal["disconnect_named"]
    target: str
    input_name: str


class RenameOperation(PatchOperation):
    op: Literal["rename"]
    target: str
    name: str


class DeleteOperation(PatchOperation):
    op: Literal["delete"]
    target: str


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


class SetColorOperation(PatchOperation):
    op: Literal["set_color"]
    target: str
    color: List[float] = Field(min_length=3, max_length=3)


class CreateNetworkBoxOperation(PatchOperation):
    op: Literal["create_network_box"]
    name: Optional[str] = None
    comment: str = ""
    nodes: List[str] = Field(default_factory=list)
    color: Optional[List[float]] = Field(default=None, min_length=3, max_length=3)


class CreateStickyNoteOperation(PatchOperation):
    op: Literal["create_sticky_note"]
    name: Optional[str] = None
    text: str
    position: Optional[List[float]] = Field(default=None, min_length=2, max_length=2)
    size: Optional[List[float]] = Field(default=None, min_length=2, max_length=2)
    color: Optional[List[float]] = Field(default=None, min_length=3, max_length=3)


GraphOperation = Annotated[
    Union[
        CreateOperation,
        SetParametersOperation,
        SetExpressionOperation,
        SetRampOperation,
        SetMultiparmOperation,
        ConnectOperation,
        DisconnectOperation,
        ConnectNamedOperation,
        DisconnectNamedOperation,
        RenameOperation,
        DeleteOperation,
        SetFlagsOperation,
        SetCommentOperation,
        SetPositionOperation,
        SetColorOperation,
        CreateNetworkBoxOperation,
        CreateStickyNoteOperation,
    ],
    Field(discriminator="op"),
]
