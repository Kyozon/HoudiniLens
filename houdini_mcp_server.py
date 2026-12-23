#!/usr/bin/env python
"""
houdini_mcp_server.py

This is the bridge or driver script that an MCP client runs via ``uv run``.
It uses FastMCP over stdio and relays commands to the local HoudiniLens
plugin on port 9877 by default.
"""
import sys
import os
import site

# Get the directory where the script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Add the virtual environment's site-packages to Python's path
venv_site_packages = os.path.join(script_dir, '.venv', 'Lib', 'site-packages')
if os.path.exists(venv_site_packages):
    sys.path.insert(0, venv_site_packages)
    print(f"Added {venv_site_packages} to sys.path", file=sys.stderr)
else:
    print(f"Warning: Virtual environment site-packages not found at {venv_site_packages}", file=sys.stderr)


import inspect
import json
import socket
import logging
import base64
import binascii
import time
import threading
import uuid
from dataclasses import dataclass
from typing import Dict, Any, List, Optional
from contextlib import asynccontextmanager
from mcp.server.fastmcp import FastMCP, Context
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.fastmcp.utilities.types import Image
from mcp.types import TextContent
import asyncio
from houdinilens_contracts import failure, normalize_response, success
from houdinilens_tool_models import GraphOperation
from houdinilens_transport import JsonStreamDecoder, encode_frame
from houdinilens_hardware import detect_hardware_profile
from houdinilens_sessions import SessionRegistry, _probe_tcp, pid_is_alive
from houdinilens_workers import send_framed_rpc
from houdinilens_docs import list_doc_topics, search_houdini_docs as _local_search_docs
from houdinilens_vision import (
    compare_images as _local_compare_images,
    compose_contact_sheet as _local_contact_sheet,
)
from houdinilens_cv_worker import (
    CVWorkerBridge as _CVWorkerBridge,
    extract_video_frames as _local_extract_video_frames,
    inventory_reference_images as _local_inventory_refs,
)
from houdinilens_recipes import (
    BUILTIN_RECIPES as _BUILTIN_RECIPES,
    search_recipes_and_hdas_local as _local_search_recipes,
)

# --- OPUS Imports and Setup ---
import requests
from dotenv import load_dotenv
from urllib.parse import urljoin, urlparse # To construct RapidAPI URLs
try:
    from langchain.output_parsers import ResponseSchema, StructuredOutputParser
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    print("Warning: Langchain not found. opus_get_model_params_schema tool will be limited.", file=sys.stderr)

# Load environment variables from urls.env located in the script's directory
dotenv_path = os.path.join(script_dir, 'urls.env')
if os.path.exists(dotenv_path):
    load_dotenv(dotenv_path=dotenv_path)
    print(f"Loaded environment variables from {dotenv_path}", file=sys.stderr)
else:
    print(f"Warning: urls.env not found at {dotenv_path}", file=sys.stderr)

# --- Use RapidAPI variables ---
RAPIDAPI_HOST_URL = os.getenv("RAPIDAPI_HOST_URL") # e.g., https://opus5.p.rapidapi.com/
RAPIDAPI_HOST = os.getenv("RAPIDAPI_HOST") # e.g., opus5.p.rapidapi.com
RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY")

# Set paths for OPUS API endpoints relative to the RapidAPI host URL
GET_ATTRIBUTES_PATH = "/get_attributes_with_name"
CREATE_BATCH_PATH = "/create_opus_batch_component" # Use batch endpoint
CREATE_COMPONENT_PATH = "/create_opus_component" # Keep old path if needed elsewhere, or remove
VARIATE_PATH = "/variate_opus_result"
GET_JOB_RESULT_PATH = "/get_opus_job_result"

TIMEOUT = 15 # seconds

if not RAPIDAPI_HOST_URL or not RAPIDAPI_HOST or not RAPIDAPI_KEY:
    print("Warning: OPUS tools are disabled because RapidAPI settings are incomplete.", file=sys.stderr)
else:
    # Construct full URLs
    GET_ATTRIBUTES_URL = urljoin(RAPIDAPI_HOST_URL, GET_ATTRIBUTES_PATH)
#    CREATE_BATCH_URL = urljoin(RAPIDAPI_HOST_URL, CREATE_BATCH_PATH)
    CREATE_COMPONENT_URL = urljoin(RAPIDAPI_HOST_URL, CREATE_COMPONENT_PATH)
    VARIATE_URL = urljoin(RAPIDAPI_HOST_URL, VARIATE_PATH)
    GET_JOB_RESULT_URL = urljoin(RAPIDAPI_HOST_URL, GET_JOB_RESULT_PATH)
    # Optionally warn if old OPUS_API is still set

# --- End OPUS Setup ---


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("HoudiniLens_StdioServer")


def _log_safe(value):
    if isinstance(value, dict):
        return {
            key: (
                f"<{len(child)} base64 characters>"
                if key == "image_base64" and isinstance(child, str)
                else _log_safe(child)
            )
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_log_safe(item) for item in value]
    return value

# --- Minimal api.utils.fix_rgb replication ---
# Assume it takes a list/tuple and returns [r, g, b] if valid, else None
def fix_rgb(color_val):
    if isinstance(color_val, (list, tuple)) and len(color_val) == 3:
        try:
            # Ensure they are numbers (int or float) and within typical 0-255 or 0-1 range
            # For simplicity, just check if they are numbers. API might expect 0-255 ints.
            rgb = [float(c) for c in color_val]
            # Basic check - could add range validation 0-255 or 0-1 if needed
            return rgb # Returning as floats for now
        except (ValueError, TypeError):
            return None
    return None
# --- End utils replication ---


# --- OPUS Helper Functions (Updated for RapidAPI) ---
def get_all_component_names() -> List[str]:
    # result = ["Sofa", "Chair", "Table", "CoffeeTable"] # Original subset
    result = [
        "Sofa", "Chair", "Table", "CoffeeTable",
         "Library", "StreetBench", "StreetLamp", "MailboxStandalone",
         "AntennaStandalone", "ParkingMeterStandalone", "AirConditionerStandalone",
         "BasketballHoop", "BusStop", "FloorLamp", "Bed", "TvUnit",
         "Sewer", "GarageDoorStandalone",
    ] # User provided list
    return result

def get_struct_params(struct: str) -> tuple[bool, dict]:
    if not RAPIDAPI_HOST_URL: return False, {"error": "RAPIDAPI_HOST_URL not configured"}
    url = GET_ATTRIBUTES_URL
    payload = {} # GET request, params in URL
    params = { "name": struct }
    headers = {
        'x-rapidapi-host': RAPIDAPI_HOST,
        'x-rapidapi-key': RAPIDAPI_KEY
    }
    try:
        response = requests.request("GET", url, headers=headers, params=params, data=payload, timeout=TIMEOUT)
        if str(response.status_code).startswith("2"):
            r = response.json()
            struct_result = r.get(struct) # Check if response structure changed
            if struct_result:
                return True, struct_result
            elif isinstance(r, dict) and not struct_result: # Maybe the top-level key is gone?
                 if struct in r.get("result", {}): # Check common patterns
                     return True, r["result"]
                 else:
                     # Fallback: return the whole response if structure unclear but success
                     logger.warning(f"Structure '{struct}' key not found directly in RapidAPI response, returning full JSON: {r}")
                     return True, r
            else:
                return False, {"error": f"Structure '{struct}' not found in RapidAPI response: {r}"}
        else:
            return False, {"error": f"RapidAPI Error {response.status_code}: {response.text}"}
    except requests.exceptions.RequestException as e:
        return False, {"error": f"RapidAPI request failed: {str(e)}"}

def format_params(opus_response: dict) -> dict:
    formatted = {}
    # Adjust based on actual RapidAPI response structure if needed
    # Assuming original structure: { "StructureName": { "assets": [...] } }
    # Or maybe it's now just { "assets": [...] } or similar?
    # This needs verification against actual RapidAPI output.

    # Attempt 1: Original structure
    for asset_key, asset_data in opus_response.items():
        if isinstance(asset_data, dict) and "assets" in asset_data:
             for element in asset_data.get("assets", []):
                name = element.get("name")
                params = element.get("parameters", [])
                if not name: continue
                for p in params:
                    pname = p.get("name")
                    prange = p.get("range")
                    ptype = p.get("type")
                    if pname and prange is not None and ptype is not None:
                         formatted[f"{name}/{pname}"] = (prange, ptype)

    # Attempt 2: If assets are directly under top level (heuristic)
    if not formatted and "assets" in opus_response and isinstance(opus_response["assets"], list):
        logger.warning("format_params: Using fallback structure parsing (assets at top level).")
        for element in opus_response.get("assets", []):
            name = element.get("name")
            params = element.get("parameters", [])
            if not name: continue
            for p in params:
                pname = p.get("name")
                prange = p.get("range")
                ptype = p.get("type")
                if pname and prange is not None and ptype is not None:
                        formatted[f"{name}/{pname}"] = (prange, ptype)

    # Attempt 3: If params are directly under top level (another heuristic)
    elif not formatted and "parameters" in opus_response and isinstance(opus_response["parameters"], list):
        logger.warning("format_params: Using fallback structure parsing (parameters at top level).")
        # How to get the asset name here? Assume it's part of the param name?
        # This path is less likely or needs more info.
        pass # Add logic if this structure is encountered

    if not formatted:
         logger.warning(f"format_params: Could not extract parameters from response: {opus_response}")

    return formatted

def get_color_params(component_name: str, opus_asset_keys: List[str]) -> dict:
    result = {}
    # Component level color
    result.setdefault(
        f"{component_name}/color_rgb",
        (
            "List[float]", # Assuming List[float] based on fix_rgb output
            f"Valid RGB color [R, G, B] (values likely 0-1 or 0-255, check API docs). Use if the user sets the entire color of the {component_name} or provided a single color without specifying a part."
        ),
    )
    # Asset level colors
    for asset in opus_asset_keys:
        result.setdefault(
            f"{asset}/color_rgb",
            (
                "List[float]", # Assuming List[float]
                f"Valid RGB color [R, G, B] for the {asset} part. Use if user set the color of this specific part of the {component_name}."
            ),
        )
    return result

def get_param_json(param_json: dict, color_params: dict) -> str:
    if not LANGCHAIN_AVAILABLE:
        # Fallback: simple JSON representation if Langchain is missing
        combined = {}
        for key, value in param_json.items():
            combined[key] = {"range": value[0], "type": value[1], "description": f"Allowed range: {value[0]}"}
        for key, value in color_params.items():
            combined[key] = {"type": value[0], "description": value[1]}
        return json.dumps(combined, indent=2)

    # Langchain way
    response_schemas = []
    for key, value in param_json.items():
        response_schemas.append(
            ResponseSchema(name=key, description=f"Allowed range: {value[0]}", type=str(value[1])) # Ensure type is string
        )
    for key, value in color_params.items():
        response_schemas.append(
            ResponseSchema(name=key, description=str(value[1]), type=str(value[0])) # Ensure type is string
        )
    try:
        output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
        prompt_var = output_parser.get_format_instructions(only_json=True)
        return prompt_var
    except Exception as e:
        logger.error(f"Langchain StructuredOutputParser failed: {e}")
        # Fallback if Langchain parsing fails
        combined = {key: {"range": value[0], "type": value[1]} for key, value in param_json.items()}
        combined.update({key: {"type": value[0], "description": value[1]} for key, value in color_params.items()})
        return json.dumps(combined, indent=2)


def get_formatted_opus_params(structure: str) -> dict:
    # this is the main function to be called, copy of lambda function
    f, structure_json = get_struct_params(structure)
    if f:
        formatted_params = format_params(structure_json)
        # Extract keys carefully, might need adjustment based on format_params heuristics
        asset_keys = list(structure_json.keys()) if isinstance(structure_json, dict) else []
        if not asset_keys and "assets" in structure_json and isinstance(structure_json["assets"], list):
             asset_keys = [a.get("name") for a in structure_json["assets"] if a.get("name")]

        color_params = get_color_params(structure, asset_keys)
        schema_str = get_param_json(formatted_params, color_params)
        # Try to parse back to JSON for consistent return type
        try:
            schema_json = json.loads(schema_str)
            return {"statusCode": 200, "result": schema_json}
        except json.JSONDecodeError:
             # If get_param_json returned non-JSON string (e.g. Langchain format instructions)
             return {"statusCode": 200, "result_format_instructions": schema_str}
    else:
        # structure_json should contain the error from get_struct_params
        status_code = 500 # Default error code
        if isinstance(structure_json, dict) and "error" in structure_json:
             if "RapidAPI Error 4" in structure_json["error"]: #粗略检查 4xx 错误
                  status_code = 400 # Or map specific codes if needed
             elif "RapidAPI Error 5" in structure_json["error"]:
                  status_code = 503 # Service unavailable or internal error

        return {"statusCode": status_code, "error": structure_json.get("error", "Unknown error retrieving parameters")}

def check_rgbs(structure: str, params: dict) -> dict:
    clean_params = {}
    if not isinstance(params, dict): return {} # Guard against non-dict input
    for k, v in params.items():
        if "color_rgb" in k:
            # Handle simplified key case from get_color_params
            if k == f"{structure}/color_rgb":
                valid_rgb = fix_rgb(v)
                if valid_rgb is not None:
                    clean_params[k] = valid_rgb # Use the potentially simplified key
            elif "/" in k: # Assume format like "asset/color_rgb"
                 valid_rgb = fix_rgb(v)
                 if valid_rgb is not None:
                    clean_params[k] = valid_rgb
            # Optional: Add handling for _layout/color_rgb if needed? User code had it commented.
            # elif "_layout/color_rgb" in k:
            #     k_fixed = f"{structure}/color_rgb" # Map it?
            #     valid_rgb = fix_rgb(v)
            #     if valid_rgb is not None:
            #         clean_params[k_fixed] = valid_rgb
        else:
            clean_params[k] = v
    return clean_params

def create_opus_batch(component_type: str, params: dict, count: int = 1) -> tuple[bool, dict]:
    if not RAPIDAPI_HOST_URL: return False, {"error": "RAPIDAPI_HOST_URL not configured"}
    url = CREATE_COMPONENT_URL # Use the correct RapidAPI URL
    p = {
        "name": component_type,
        "parameters": params,
        "extensions": ["gltf"], # Hardcoded GLTF for now
    #    "count": count, # Add count parameter
        # Add texture_resolution? Required by user example?
        # "texture_resolution": "1024", # Assuming default, adjust if needed
    }
    payload = json.dumps(p)
    headers = {
        'Content-Type': 'application/json',
        'x-rapidapi-host': RAPIDAPI_HOST,
        'x-rapidapi-key': RAPIDAPI_KEY
    }
    try:
        response = requests.request("POST", url, headers=headers, data=payload, timeout=TIMEOUT)
        response.raise_for_status() # Raise HTTPError for bad responses (4xx or 5xx)
        r = response.json()
        # Check response structure for batch_id (might be different from old API)
        batch_id = r.get("batch_job_id") or r.get("batch_id") or r.get("job_id") # Check common keys
        if batch_id:
            return True, r # Return the full response which contains the ID
        else:
             logger.error(f"RapidAPI batch creation success but no batch_id found in response: {r}")
             return False, {"error": "API succeeded but batch_id missing in response."}
    except requests.exceptions.HTTPError as e:
        logger.error(f"RapidAPI Error {e.response.status_code} creating batch: {e.response.text}")
        try:
             # Try to return the JSON error body if possible
             error_json = e.response.json()
             error_json["status_code"] = e.response.status_code # Add status code for later use
             return False, error_json
        except json.JSONDecodeError:
             return False, {"error": f"RapidAPI Error {e.response.status_code}: {e.response.text}", "status_code": e.response.status_code}
    except requests.exceptions.RequestException as e:
        logger.error(f"RapidAPI request failed creating batch: {str(e)}")
        return False, {"error": f"RapidAPI request failed: {str(e)}"}
    except json.JSONDecodeError as e:
        logger.error(f"Failed to decode RapidAPI response: {str(e)}")
        return False, {"error": "Failed to decode RapidAPI response."}


def create_opus_component(structure: str, params: dict, count: int = 1) -> dict:
    # Ensure params is a dict
    if not isinstance(params, dict):
         return {"statusCode": 400, "error": "Parameters must be a valid JSON object (dict)."}

    clean_params = check_rgbs(structure, params)
    status, result_json = create_opus_batch(structure, clean_params, count)
    if status:
        # Extract batch ID (key might vary)
        batch_id = result_json.get("batch_job_id") or result_json.get("batch_id") or result_json.get("job_id")
        if batch_id:
             logger.info(f"OPUS (RapidAPI) batch job created: {batch_id}")
             # Return a consistent success structure
             return {"statusCode": 200, "batch_id": batch_id, "raw_response": result_json}
        else:
             # This case should be handled inside create_opus_batch now
             logger.error(f"API success but no batch_job_id found in response: {result_json}")
             return {"statusCode": 500, "error": "API succeeded but batch_id missing."}
    else:
        # result_json already contains the error from create_opus_batch
        return {"statusCode": result_json.pop("status_code", 500), **result_json} # Use status_code if available


def variate_opus_result(result_id: str, count: int = 12) -> dict:
    if not RAPIDAPI_HOST_URL: return {"statusCode": 500, "error": "RAPIDAPI_HOST_URL not configured"}
    url = VARIATE_URL # Use RapidAPI URL
    p = {
         "base_job_uid": result_id, # Parameter name might change, check RapidAPI docs
         "count": count
         # Any other params needed for variation?
    }
    payload = json.dumps(p)
    headers = {
        'Content-Type': 'application/json',
        'x-rapidapi-host': RAPIDAPI_HOST,
        'x-rapidapi-key': RAPIDAPI_KEY
    }
    try:
        response = requests.request("POST", url, headers=headers, data=payload, timeout=TIMEOUT)
        response.raise_for_status()
        result_json = response.json()
        # Extract batch_id (key might vary)
        batch_id = result_json.get("batch_job_id") or result_json.get("batch_id") or result_json.get("job_id")
        if batch_id:
            logger.info(f"OPUS (RapidAPI) variation batch job created: {batch_id}")
            return {"statusCode": 200, "batch_id": batch_id, "raw_response": result_json}
        else:
            logger.error(f"RapidAPI variation success but no batch_id found: {result_json}")
            return {"statusCode": 500, "error": "API variation succeeded but batch_id missing."}
    except requests.exceptions.HTTPError as e:
        logger.error(f"RapidAPI Error {e.response.status_code} creating variation: {e.response.text}")
        try:
             error_json = e.response.json()
             return {"statusCode": e.response.status_code, "error": error_json}
        except json.JSONDecodeError:
             return {"statusCode": e.response.status_code, "error": e.response.text}
    except requests.exceptions.RequestException as e:
        logger.error(f"RapidAPI request failed creating variation: {str(e)}")
        return {"statusCode": 500, "error": f"Request failed: {str(e)}"}
    except json.JSONDecodeError as e:
        logger.error(f"Failed to decode variation RapidAPI response: {str(e)}")
        return {"statusCode": 500, "error": "Failed to decode variation RapidAPI response."}

# --- End OPUS Helper Functions ---


@dataclass
class HoudiniConnection:
    host: str
    port: int
    sock: socket.socket = None
    _lock: Any = None

    def __post_init__(self):
        self._lock = threading.RLock()

    MUTATING_COMMANDS = frozenset({
        "create_node", "modify_node", "delete_node", "set_parameters",
        "set_material_parameters", "connect_nodes", "connect_vop_named",
        "layout_children", "layout_graph", "set_flags",
        "execute_code", "set_material", "import_opus_url",
        "render_single_view", "render_quad_view", "render_specific_camera",
        "render_solaris_preview", "render_turntable", "capture_viewport_screenshot",
        "start_job", "cancel_job",
        "apply_graph_patch", "create_hda_from_subnet", "export_hda_definition",
        "author_node_code", "configure_hda_interface", "update_hda_definition",
        "navigate_ui", "manage_scene",
        "merge_subgraph_delta", "protect_scene_prims", "validate_revision",
        "author_usd_overlay_layer", "patch_apex_graph", "execute_top_network",
        "import_walk_trajectory_camera", "render_temporal_strip",
        "render_inspection_passes", "save_subgraph_recipe",
        "apply_subgraph_recipe", "solve_reference_camera",
    })

    def connect(self) -> bool:
        """Connect to the Houdini plugin (which is listening on self.host:self.port)."""
        with self._lock:
            if self.sock is not None:
                return True
            candidate = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            candidate.settimeout(TIMEOUT)
            try:
                candidate.connect((self.host, self.port))
                self.sock = candidate
                logger.info(f"Connected to Houdini at {self.host}:{self.port}")
                return True
            except Exception as e:
                candidate.close()
                logger.error(f"Failed to connect to Houdini: {str(e)}")
                return False

    def disconnect(self):
        """Close socket if open."""
        if self.sock:
            try:
                self.sock.close()
            except Exception as e:
                logger.error(f"Error disconnecting from Houdini: {str(e)}")
            self.sock = None

    def send_command(
        self,
        cmd_type: str,
        params: Dict[str, Any] = None,
        *,
        request_id: str = None,
        timeout: float = None,
    ) -> Dict[str, Any]:
        """
        Send a JSON command to Houdini's server and wait for the JSON response.
        Returns the parsed Python dict (e.g. {"status": "success", "result": {...}})
        """
        request_id = request_id or str(uuid.uuid4())
        effective_timeout = float(timeout) if timeout is not None else float(TIMEOUT)
        if not self.connect():
            error_msg = f"Could not connect to Houdini on port {self.port}."
            logger.error(error_msg)
            return failure(
                "connection_failed",
                error_msg,
                origin="mcp.bridge.connection",
                retryable=True,
                suggestion="Start HoudiniLens in the interactive Houdini session and retry.",
            )

        command = {"type": cmd_type, "params": params or {}, "request_id": request_id}
        try:
            with self._lock:
                if not self.connect():
                    return failure("connection_failed", "Could not connect to Houdini.",
                                   origin="mcp.bridge.connection", retryable=True)
                payload = encode_frame(command)
                try:
                    self.sock.sendall(payload)
                    decoder = JsonStreamDecoder()
                    deadline = time.monotonic() + effective_timeout
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise socket.timeout("Timeout waiting for Houdini response")
                        self.sock.settimeout(remaining)
                        chunk = self.sock.recv(65536)
                        if not chunk:
                            raise ConnectionAbortedError("Connection closed before a complete response arrived")
                        messages = decoder.feed(chunk)
                        if messages:
                            parsed = messages[0]
                            if isinstance(parsed, dict) and parsed.get("request_id") not in (None, request_id):
                                raise ValueError("Houdini response request ID did not match")
                            logger.info("Received response from Houdini: %s", _log_safe(parsed))
                            return parsed
                except (socket.timeout, ConnectionError, OSError, ValueError, UnicodeError) as exc:
                    self.disconnect()
                    message = f"No confirmed response for request {request_id}: {exc}"
                    logger.error(message)
                    is_mutation = cmd_type in self.MUTATING_COMMANDS
                    return failure(
                        "outcome_unknown" if is_mutation else "transport_failed",
                        message,
                        origin="mcp.bridge.transport",
                        retryable=not is_mutation,
                        details={"request_id": request_id, "outcome_unknown": is_mutation},
                        suggestion=("Call get_operation_status with this request ID before deciding whether to repeat the mutation."
                                    if is_mutation else "Verify Houdini is responsive, then retry the read operation."),
                    )
        except Exception as exc:
            self.disconnect()
            return failure(
                "transport_failed",
                f"Could not send request {request_id} to Houdini: {exc}",
                origin="mcp.bridge.transport",
                retryable=False,
                details={"request_id": request_id, "outcome_unknown": True},
            )


# Global Houdini live-GUI connection and session routing singletons.
_houdini_connection: HoudiniConnection = None
_job_status_connection: HoudiniConnection = None
_session_registry: SessionRegistry = SessionRegistry()
_selected_session: Optional[Dict[str, Any]] = None


def _reset_connections() -> None:
    global _houdini_connection, _job_status_connection
    if _houdini_connection is not None:
        _houdini_connection.disconnect()
        _houdini_connection = None
    if _job_status_connection is not None:
        _job_status_connection.disconnect()
        _job_status_connection = None


def _normalize_loopback_host(host: Any) -> str:
    h = str(host or "localhost").strip().lower()
    if h in {"localhost", "127.0.0.1", "0.0.0.0", ""}:
        return "127.0.0.1"
    return h


def _probe_unregistered_gui_ports(ports: tuple[int, ...] = (9877, 9879, 9881, 9883)) -> List[Dict[str, Any]]:
    """Probe default loopback HoudiniLens ports and register any live GUI instances missing from the registry."""
    discovered: List[Dict[str, Any]] = []
    for port in ports:
        if not _probe_tcp("127.0.0.1", port, timeout=0.05):
            continue
        try:
            resp = send_framed_rpc("127.0.0.1", port, "get_session_capabilities", {}, timeout=0.35)
        except Exception:
            continue
        if resp.get("status") != "success":
            continue
        caps = resp.get("result") or {}
        if caps.get("session_kind") != "gui":
            continue
        sid = str(caps.get("session_id") or f"discovered-{port}")
        raw_pid = caps.get("pid")
        pid = int(raw_pid) if isinstance(raw_pid, int) and raw_pid > 0 else os.getpid()
        hv = caps.get("houdini_version")
        hv_str = ".".join(str(x) for x in hv) if isinstance(hv, (list, tuple)) else (str(hv) if hv else None)
        proto = int(caps.get("protocol_version") or 6)
        record = _session_registry.register_session(
            host="127.0.0.1",
            port=int(port),
            status_port=int(port) + 1,
            kind="gui",
            session_id=sid,
            pid=pid,
            hip_file=str(caps.get("hip_file") or ""),
            houdini_version=hv_str,
            protocol_version=proto,
            metadata={"extension_version": caps.get("extension_version"), "discovered_via": "port_scan"},
        )
        record["alive"] = True
        record["reachable"] = True
        discovered.append(record)
    return discovered


def _active_target() -> tuple[str, int, int]:
    global _selected_session
    if _selected_session is not None:
        pid = int(_selected_session.get("pid") or 0)
        if pid > 0 and not pid_is_alive(pid):
            logger.info(
                "Pinned Houdini GUI session %s (pid=%s) exited; falling back to auto-latch.",
                _selected_session.get("session_id"),
                pid,
            )
            _selected_session = None
            _reset_connections()
        else:
            host = str(_selected_session.get("host") or "localhost")
            port = int(_selected_session.get("port") or 9877)
            status_port = int(_selected_session.get("status_port") or (port + 1))
            return host, port, status_port

    env_port_raw = os.getenv("HOUDINILENS_PORT")
    env_host = os.getenv("HOUDINILENS_HOST", "localhost")
    strict_port = os.getenv("HOUDINILENS_STRICT_PORT", "").strip().lower() in {"1", "true", "yes"}
    if strict_port and env_port_raw:
        port = int(env_port_raw)
        return env_host, port, port + 1

    try:
        sessions = _session_registry.list_sessions(prune_dead=True, probe_live=True)
        reachable = [s for s in sessions if s.get("reachable") is not False]
        if not reachable and not env_port_raw and os.getenv("HOUDINILENS_DISABLE_PORT_SCAN") != "1":
            reachable = _probe_unregistered_gui_ports()
        if reachable:
            chosen = None
            if env_port_raw:
                preferred_port = int(env_port_raw)
                chosen = next((s for s in reachable if int(s.get("port") or 0) == preferred_port), None)
            if chosen is None:
                chosen = reachable[0]
            host = str(chosen.get("host") or env_host)
            port = int(chosen.get("port") or 9877)
            status_port = int(chosen.get("status_port") or (port + 1))
            return host, port, status_port
    except Exception as exc:
        logger.debug("SessionRegistry lookup failed during _active_target(): %s", exc)

    port = int(env_port_raw) if env_port_raw else 9877
    return env_host, port, port + 1


def poll_and_latch_live_sessions(
    prev_signature: Optional[tuple] = None,
) -> tuple[Optional[tuple], Dict[str, Any]]:
    """Refresh live GUI sessions, clear stale sockets, and log latch transitions."""
    global _selected_session
    sessions = _session_registry.list_sessions(prune_dead=True, probe_live=True)
    reachable = [s for s in sessions if s.get("reachable") is not False]
    if not reachable and os.getenv("HOUDINILENS_DISABLE_PORT_SCAN") != "1":
        reachable = _probe_unregistered_gui_ports()

    reachable_endpoints = {
        (_normalize_loopback_host(s.get("host")), int(s.get("port") or 0))
        for s in reachable
    }

    if _selected_session is not None:
        sel_ep = (_normalize_loopback_host(_selected_session.get("host")), int(_selected_session.get("port") or 0))
        sel_pid = int(_selected_session.get("pid") or 0)
        if (sel_pid > 0 and not pid_is_alive(sel_pid)) or (sel_ep not in reachable_endpoints):
            _selected_session = None
            _reset_connections()

    if _houdini_connection is not None:
        conn_ep = (_normalize_loopback_host(_houdini_connection.host), int(_houdini_connection.port))
        if conn_ep not in reachable_endpoints:
            _reset_connections()

    latched = None
    if _selected_session is not None:
        latched = _selected_session
    elif reachable:
        latched = reachable[0]

    sig: tuple = (
        (latched.get("session_id"), int(latched.get("port") or 0), latched.get("hip_file") or "")
        if latched is not None
        else ("none",)
    )
    if sig != prev_signature:
        if latched is None:
            logger.info("HoudiniLens v3.2.1 waiting for a live Houdini GUI session...")
        else:
            logger.info(
                "HoudiniLens latched onto Houdini GUI session=%s pid=%s (%s:%s) hip=%s",
                latched.get("session_id"),
                latched.get("pid"),
                latched.get("host"),
                latched.get("port"),
                latched.get("hip_file") or "(untitled)",
            )
    return sig, {
        "live_gui_session_count": len(reachable),
        "latched_session": latched,
        "sessions": reachable,
    }


def get_houdini_connection() -> HoudiniConnection:
    """Get or create a persistent HoudiniConnection object."""
    global _houdini_connection
    host, port, _ = _active_target()
    if _houdini_connection is not None and (_houdini_connection.host != host or _houdini_connection.port != port):
        _houdini_connection.disconnect()
        _houdini_connection = None
    if _houdini_connection is None:
        logger.info("Creating new HoudiniConnection to %s:%s.", host, port)
        _houdini_connection = HoudiniConnection(host=host, port=port)

    if not _houdini_connection.connect():
        target_port = _houdini_connection.port
        _houdini_connection = None
        raise ConnectionError(
            f"Could not connect to a live SideFX Houdini GUI session on {host}:{target_port}. "
            "Open SideFX Houdini with HoudiniLens active (headless hython sessions are disabled in v3.2+)."
        )

    return _houdini_connection


def get_job_status_connection() -> HoudiniConnection:
    """Use the side-channel listener so job polling works while Houdini's UI thread is busy."""
    global _job_status_connection
    host, _, status_port = _active_target()
    if _job_status_connection is not None and (_job_status_connection.host != host or _job_status_connection.port != status_port):
        _job_status_connection.disconnect()
        _job_status_connection = None
    if _job_status_connection is None:
        _job_status_connection = HoudiniConnection(
            host=host,
            port=status_port,
        )
    if not _job_status_connection.connect():
        port = _job_status_connection.port
        _job_status_connection = None
        raise ConnectionError(
            f"Could not connect to the HoudiniLens job status channel on {host}:{port}."
        )
    return _job_status_connection


# Toolset Registry (UE 5.9 MCP pattern: categorized discovery + access hints).
TOOLSET_DESCRIPTIONS: Dict[str, str] = {
    "session": "Session capabilities, hardware profile, and live Houdini GUI session discovery/routing.",
    "inspect": "Token-efficient tiered inspection, dependency tracing, scene audits, and local docs search.",
    "graph": "Transactional graph patch kernel v2, legacy node edits, layout, flags, and undoable recovery.",
    "coedit": "Live human-agent event tracking, graph diffing, undo-fused merging, and subgraph fork/benchmark.",
    "code": "First-class VEX, OpenCL GPU, Python SOP, and APEX code authoring with line diagnostics.",
    "hda": "Digital Asset inspection, packaging, parameter promotion, versioning, and portability audits.",
    "solaris": "Solaris LOP USD stage inspection, composition debugging, overlay sublayers, MaterialX, and Karma XPU.",
    "metrology": "Reality-to-USD calibration, multi-AOV EXR passes, raycast picking, volumetric locks, route/section checks, and causal reports.",
    "copernicus": "Copernicus 2D/3D GPU COP network inspection and PBR layer validation.",
    "apex": "Packed APEX rig graph inspection, type-safe patching, and pose deformation testing.",
    "tops": "PDG / TOPs network inspection and cooperative work-item execution.",
    "temporal": "4D time-sampled walk cameras, strided simulation blowup guardrails, and motion strips.",
    "recipes": "Local HDA and reusable procedural subgraph recipe catalog indexing, search, save, and apply.",
    "vision": "Viewport capture, single/quad/turntable renders, diff heatmaps, and labeled contact sheets.",
    "validation": "Cook diagnostics, vectorized geometry integrity checks, assertions, and performance profiling.",
    "jobs": "Async job queue status, cancellation (including OS subprocess termination), and operation ledger.",
    "scene_ui": "HIP save/incremental versioning, output allocation, and Houdini UI navigation.",
    "escape": "Arbitrary Python execution inside Houdini (use typed tools first).",
    "opus": "Optional external RapidAPI OPUS generative asset integration.",
}


class ToolsetRegistry:
    """Catalog of registered HoudiniLens tools with toolset grouping and safety hints."""

    def __init__(self):
        self._entries: Dict[str, Dict[str, Any]] = {}

    def register(
        self,
        name: str,
        toolset: str,
        access_mode: str = "read",
        *,
        destructive: bool = False,
        idempotent: bool = False,
    ) -> None:
        self._entries[name] = {
            "name": name,
            "toolset": toolset,
            "access_mode": access_mode,
            "read_only_hint": access_mode == "read",
            "destructive_hint": bool(destructive),
            "idempotent_hint": bool(idempotent or access_mode == "read"),
        }

    def list_toolsets(self) -> List[Dict[str, Any]]:
        grouped: Dict[str, List[str]] = {}
        for name, entry in sorted(self._entries.items()):
            grouped.setdefault(entry["toolset"], []).append(name)
        return [
            {
                "toolset": ts,
                "description": TOOLSET_DESCRIPTIONS.get(ts, ""),
                "tool_count": len(names),
                "tools": names,
            }
            for ts, names in sorted(grouped.items())
        ]

    def get_entry(self, name: str) -> Optional[Dict[str, Any]]:
        return self._entries.get(name)


TOOLSET_REGISTRY = ToolsetRegistry()
_TOOL_MODE = (os.getenv("HOUDINILENS_TOOL_MODE") or "full").strip().lower()
_ENABLE_OPUS = bool(
    os.getenv("HOUDINILENS_ENABLE_OPUS") == "1"
    or (RAPIDAPI_HOST_URL and RAPIDAPI_HOST and RAPIDAPI_KEY)
)


# Now define the MCP server that Claude/Codex/Cursor/Gemini talk to over stdio
mcp = FastMCP(
    "HoudiniLens",
    instructions=(
        "HoudiniLens v3.2.1 Live-GUI-Only MCP for SideFX Houdini. "
        "Always latch passively onto the artist's running interactive SideFX Houdini GUI session — never spawn headless hython daemons "
        "and never take control of the user's desktop, mouse, keyboard, or Python Shell. "
        "Read get_session_capabilities, list_sessions, and get_hardware_profile first, then inspect_network(detail='summary'|'standard', output_format='compact_text') "
        "or trace_dependencies before editing. Discover node types/docs with list_node_types, get_node_type_schema, and search_houdini_docs. "
        "Use apply_graph_patch (supports nested subnets, expressions, ramps, multiparms, named ports, delete, colors, boxes, notes) "
        "with expected_revision and idempotency_key. Use author_node_code for VEX/OpenCL/Python/APEX. "
        "Use sweep_variants to run sequential in-process parameter sweeps on the live GUI (parameters are restored afterwards; hip_file reloads are refused). "
        "Queue validate_node or render_solaris_preview(engine='auto') for async verification; compare_renders and render_contact_sheet "
        "reduce vision tokens. Prefer typed tools over execute_houdini_code."
    ),
)

_RAW_MCP_CALL_TOOL = mcp.call_tool


async def _wire_error_aware_call_tool(name: str, arguments: dict[str, Any]):
    """Convert structured error dicts into MCP wire isError=True while preserving JSON verbatim."""
    result = await _RAW_MCP_CALL_TOOL(name, arguments)
    if len(result) == 1 and isinstance(result[0], TextContent):
        try:
            parsed = json.loads(result[0].text)
            if isinstance(parsed, dict) and parsed.get("status") == "error":
                raise ToolError(result[0].text)
        except json.JSONDecodeError:
            pass
    return result


mcp.call_tool = _wire_error_aware_call_tool
if hasattr(mcp, "_setup_handlers"):
    mcp._setup_handlers()


@asynccontextmanager
async def server_lifespan(app: FastMCP):
    """Startup/shutdown logic. Called automatically by fastmcp."""
    logger.info("HoudiniLens v3.2.1 MCP bridge starting up (stdio, mode=%s, live_gui_only).", _TOOL_MODE)
    yield {}
    logger.info("HoudiniLens MCP bridge shutting down.")
    _reset_connections()
    logger.info("Connection to Houdini closed.")


mcp.lifespan = server_lifespan

def _send_houdini(
    cmd_type: str,
    params: Dict[str, Any] = None,
    *,
    status_channel: bool = False,
    timeout: float = None,
) -> dict:
    """Forward a typed command and transparently re-latch once on non-mutating stale-socket failures."""
    is_mutation = cmd_type in HoudiniConnection.MUTATING_COMMANDS
    max_attempts = 1 if is_mutation else 2
    for attempt in range(max_attempts):
        try:
            conn = get_job_status_connection() if status_channel else get_houdini_connection()
            if timeout is not None:
                response = conn.send_command(cmd_type, params or {}, timeout=timeout)
            else:
                response = conn.send_command(cmd_type, params or {})
            if (
                not is_mutation
                and attempt + 1 < max_attempts
                and isinstance(response, dict)
                and response.get("status") == "error"
                and (response.get("error") or {}).get("code") in {"transport_failed", "connection_failed"}
            ):
                logger.info("Transient connection drop on read '%s'; re-latching and retrying once.", cmd_type)
                _reset_connections()
                continue
            return normalize_response(response, origin=f"houdini.{cmd_type}")
        except ConnectionError as e:
            if not is_mutation and attempt + 1 < max_attempts:
                logger.info("Connection error on read '%s'; re-latching and retrying once.", cmd_type)
                _reset_connections()
                continue
            return failure(
                "connection_failed",
                str(e),
                origin="mcp.bridge.connection",
                retryable=True,
                suggestion=(
                    "Open SideFX Houdini GUI with HoudiniLens running (uiready.py autostart), or run "
                    "list_sessions(probe_live=True) and select_session(hip_file=...) to latch onto the active window."
                ),
            )
        except Exception as e:
            logger.error(f"Unexpected error forwarding {cmd_type}: {str(e)}", exc_info=True)
            return failure(
                "bridge_error",
                str(e),
                origin=f"mcp.bridge.{cmd_type}",
                details={"exception_type": type(e).__name__},
            )


def _image_tool_result(envelope: dict):
    """Convert every base64 image in a successful envelope into native MCP image content."""
    if envelope.get("status") != "success":
        return envelope

    images = []
    decode_error = None

    def extract(value):
        nonlocal decode_error
        if isinstance(value, list):
            return [extract(item) for item in value]
        if not isinstance(value, dict):
            return value

        cleaned = {}
        encoded = value.get("image_base64")
        if encoded:
            try:
                image_data = base64.b64decode(encoded, validate=True)
                image_format = value.get("format", "png").lower()
                if image_format == "jpg":
                    image_format = "jpeg"
                images.append(Image(
                    data=image_data,
                    format=image_format,
                ))
            except (ValueError, binascii.Error) as exc:
                decode_error = exc
        for key, child in value.items():
            if key != "image_base64":
                cleaned[key] = extract(child)
        return cleaned

    metadata = extract(envelope)
    if decode_error is not None:
        return failure(
            "invalid_image_data",
            f"Houdini returned invalid base64 image data: {decode_error}",
            origin="mcp.bridge.image",
        )
    if not images:
        return failure(
            "image_missing",
            "The Houdini operation completed without image data.",
            origin="mcp.bridge.image",
            details={"result": envelope.get("result")},
            suggestion="Check the Houdini render or viewport capture diagnostics and retry.",
        )
    return [TextContent(type="text", text=json.dumps(metadata))] + images


# -------------------------------------------------------------------
# Original Houdini Tools (Get/Create Node, Execute Code)
# -------------------------------------------------------------------
@mcp.tool()
def get_scene_info(ctx: Context, include_node_count: bool = False) -> dict:
    """Return compact HIP metadata. Whole-scene counting is opt-in and can be expensive."""
    return _send_houdini("get_scene_info", {"include_node_count": include_node_count})


@mcp.tool()
def get_session_capabilities(ctx: Context) -> dict:
    """Discover this Houdini build, bridge version, available operators, and supported workflows."""
    return _send_houdini("get_session_capabilities")


@mcp.tool()
def get_graph_revision(ctx: Context, path: str, depth: str = "direct_children") -> dict:
    """Fingerprint a network's direct children (or recursive subtree) before a patch."""
    return _send_houdini("get_graph_revision", {"path": path, "depth": depth})


@mcp.tool()
def apply_graph_patch(
    ctx: Context,
    scope_path: str,
    operations: List[GraphOperation],
    expected_revision: str,
    idempotency_key: str,
    dry_run: bool = False,
    allow_nested: bool = False,
) -> dict:
    """Apply a scoped, recoverable v2.0 graph change without intermediate explicit cooks.

    Supports create (with optional parent @alias/nested path and color), set_parameters,
    set_expression, set_ramp, set_multiparm, connect/disconnect, connect_named/disconnect_named,
    rename, delete (journaled restore on rollback), set_flags, set_comment, set_position,
    set_color, create_network_box, and create_sticky_note.
    """
    return _send_houdini("apply_graph_patch", {
        "scope_path": scope_path,
        "operations": [operation.model_dump() for operation in operations],
        "expected_revision": expected_revision,
        "idempotency_key": idempotency_key,
        "dry_run": dry_run,
        "allow_nested": allow_nested,
    })


@mcp.tool()
def get_patch_status(ctx: Context, operation_id: str) -> dict:
    """Reconcile a graph patch by its operation ID; never retry a different patch blindly."""
    return _send_houdini("get_patch_status", {"operation_id": operation_id})


@mcp.tool()
def get_operation_status(ctx: Context, request_id: str) -> dict:
    """Read the session's recorded request outcome after a transport timeout or lost reply."""
    return _send_houdini("get_operation_status", {"request_id": request_id}, status_channel=True)


@mcp.tool()
def inspect_hda(ctx: Context, path: str) -> dict:
    """Inspect an HDA instance's definition, parameter interface, library, and file references."""
    return _send_houdini("inspect_hda", {"path": path})


@mcp.tool()
def create_hda_from_subnet(
    ctx: Context,
    path: str,
    library_path: str,
    type_name: str,
    label: str = None,
    min_inputs: int = 0,
    max_inputs: int = 1,
) -> dict:
    """Package a temporary copy of a subnet as a new HDA library and install it.

    Requires an explicit absolute new .hda/.otl path and namespaced/versioned
    type_name (e.g. studio::masonry::1.0). Refuses overwrites and existing type
    collisions. Preserves the original subnet. This writes a new external file;
    it does not promote parameters or update existing asset definitions.
    """
    return _send_houdini("create_hda_from_subnet", {
        "path": path, "library_path": library_path, "type_name": type_name,
        "label": label, "min_inputs": min_inputs, "max_inputs": max_inputs,
    })

@mcp.tool()
def get_current_context(ctx: Context) -> dict:
    """
    Return live Houdini editor context: current network path, selected nodes, frame, and hip file.
    """
    return _send_houdini("get_current_context")

@mcp.tool()
def get_selection(
    ctx: Context,
    include_parms: bool = False,
    parm_offset: int = 0,
    parm_limit: int = 40,
) -> dict:
    """
    Return the nodes currently selected in the open Houdini session.
    """
    return _send_houdini("get_selection", {
        "include_parms": include_parms,
        "parm_offset": parm_offset,
        "parm_limit": parm_limit,
    })

@mcp.tool()
def get_node(ctx: Context, path: str) -> dict:
    """
    Return detailed information about one Houdini node by path.
    """
    return _send_houdini("get_node_info", {"path": path})

@mcp.tool()
def get_network(ctx: Context,
                path: str = None,
                include_parms: bool = False,
                child_offset: int = 0,
                child_limit: int = 100,
                parm_offset: int = 0,
                parm_limit: int = 20) -> dict:
    """
    Return a compact snapshot of one network's direct children and internal connections.
    If path is omitted, HoudiniLens uses the current network editor path or selected node parent.
    """
    params = {
        "include_parms": include_parms,
        "child_offset": child_offset,
        "child_limit": child_limit,
        "parm_offset": parm_offset,
        "parm_limit": parm_limit,
    }
    if path:
        params["path"] = path
    return _send_houdini("get_network", params)

@mcp.tool()
def create_node(ctx: Context,
                node_type: str,
                parent_path: str = "/obj",
                name: str = None,
                position: List[float] = None,
                parameters: Dict[str, Any] = None) -> dict:
    """
    Create a new node in Houdini.
    """
    params = {"node_type": node_type, "parent_path": parent_path}
    if name:
        params["name"] = name
    if position is not None:
        params["position"] = position
    if parameters is not None:
        params["parameters"] = parameters
    return _send_houdini("create_node", params)

@mcp.tool()
def set_parameters(ctx: Context, path: str, parameters: Dict[str, Any]) -> dict:
    """
    Set parameters on a Houdini node. Prefer this over execute_houdini_code for routine parm edits.
    """
    return _send_houdini("set_parameters", {
        "path": path,
        "parameters": parameters,
    })

@mcp.tool()
def set_material_parameters(
    ctx: Context,
    material_path: str,
    edits: Dict[str, Dict[str, Any]],
    recook_lop: str = None,
    force_cook: bool = True,
) -> dict:
    """Atomically batch-edit multiple child MaterialX/VOP shader parameters in one undo group
    and optionally force-cook only the owning Solaris LOP (preserves Manual update mode).
    """
    payload = {
        "material_path": material_path,
        "edits": edits,
        "force_cook": force_cook,
    }
    if recook_lop:
        payload["recook_lop"] = recook_lop
    return _send_houdini("set_material_parameters", payload, timeout=60.0)


@mcp.tool()
def connect_nodes(ctx: Context,
                  src_path: str,
                  dst_path: str,
                  input_index: int = 0,
                  output_index: int = 0) -> dict:
    """
    Connect a source node output to a destination node input.
    """
    return _send_houdini("connect_nodes", {
        "src_path": src_path,
        "dst_path": dst_path,
        "input_index": input_index,
        "output_index": output_index,
    })


@mcp.tool()
def connect_vop_named(
    ctx: Context,
    src_path: str,
    dst_path: str,
    input_name: str,
    output_name: str = None,
    output_index: int = 0,
) -> dict:
    """Connect MaterialX or VOP shader nodes using explicit named input/output ports."""
    payload = {
        "src_path": src_path,
        "dst_path": dst_path,
        "input_name": input_name,
        "output_index": output_index,
    }
    if output_name is not None:
        payload["output_name"] = output_name
    return _send_houdini("connect_vop_named", payload)

@mcp.tool()
def layout_children(ctx: Context, path: str = None) -> dict:
    """
    Auto-layout direct children in the specified network, or the current network if omitted.
    """
    params = {}
    if path:
        params["path"] = path
    return _send_houdini("layout_children", params)

@mcp.tool()
def layout_graph(ctx: Context,
                 path: str = None,
                 node_paths: List[str] = None,
                 x_spacing: float = 4.0,
                 y_spacing: float = 2.5) -> dict:
    """Lay out a complete network or selected child paths by dependency layer."""
    params = {
        "x_spacing": x_spacing,
        "y_spacing": y_spacing,
    }
    if path:
        params["path"] = path
    if node_paths is not None:
        params["node_paths"] = node_paths
    return _send_houdini("layout_graph", params)

@mcp.tool()
def set_flags(ctx: Context,
              path: str,
              display: bool = None,
              render: bool = None,
              bypass: bool = None,
              template: bool = None) -> dict:
    """
    Set common Houdini node flags when the target node supports them.
    """
    return _send_houdini("set_flags", {
        "path": path,
        "display": display,
        "render": render,
        "bypass": bypass,
        "template": template,
    })


@mcp.tool()
def modify_node(
    ctx: Context,
    path: str,
    parameters: Dict[str, Any] = None,
    position: List[float] = None,
    name: str = None,
) -> dict:
    """Rename, move, or edit a node in one Houdini undo group."""
    return _send_houdini("modify_node", {
        "path": path,
        "parameters": parameters,
        "position": position,
        "name": name,
    })


@mcp.tool()
def delete_node(ctx: Context, path: str) -> dict:
    """Delete one node by exact path. The edit is available through Houdini Undo."""
    return _send_houdini("delete_node", {"path": path})


@mcp.tool()
def set_material(
    ctx: Context,
    node_path: str,
    material_type: str = "principledshader",
    name: str = None,
    parameters: Dict[str, Any] = None,
) -> dict:
    """Create and assign a material with optional shader parameters."""
    return _send_houdini("set_material", {
        "node_path": node_path,
        "material_type": material_type,
        "name": name,
        "parameters": parameters,
    })

@mcp.tool()
def execute_houdini_code(ctx: Context, code: str) -> dict:
    """
    Execute arbitrary Python code in Houdini's environment.
    Returns status and any stdout/stderr generated by the code.
    """
    return _send_houdini("execute_code", {"code": code})

# -------------------------------------------------------------------
# NEW rendering Tools
# -------------------------------------------------------------------
@mcp.tool()
def render_single_view(ctx: Context,
                       orthographic: bool = False,
                       rotation: List[float] = None,
                       render_path: str = None,
                       render_engine: str = "opengl",
                       karma_engine: str = "cpu",
                       target_paths: List[str] = None) -> dict:
    """Queue a single-view render and return a job ID without blocking MCP."""
    return _send_houdini("start_job", {
        "operation": "render_single_view",
        "parameters": {
            "orthographic": orthographic,
            "rotation": rotation or [0, 90, 0],
            "render_path": render_path,
            "render_engine": render_engine,
            "karma_engine": karma_engine,
            "target_paths": target_paths,
        },
    })

@mcp.tool()
def render_quad_views(ctx: Context,
                      render_path: str = None,
                      render_engine: str = "opengl",
                      karma_engine: str = "cpu",
                      target_paths: List[str] = None) -> dict:
    """Queue four canonical renders and return a job ID without blocking MCP."""
    return _send_houdini("start_job", {
        "operation": "render_quad_view",
        "parameters": {
            "render_path": render_path,
            "render_engine": render_engine,
            "karma_engine": karma_engine,
            "target_paths": target_paths,
        },
    })

@mcp.tool()
def render_specific_camera(ctx: Context,
                           camera_path: str,
                           render_path: str = None,
                           render_engine: str = "opengl",
                           karma_engine: str = "cpu") -> dict:
    """Queue a camera render and return a job ID without blocking MCP."""
    return _send_houdini("start_job", {
        "operation": "render_specific_camera",
        "parameters": {
            "camera_path": camera_path,
            "render_path": render_path,
            "render_engine": render_engine,
            "karma_engine": karma_engine,
        },
    })


@mcp.tool()
def inspect_solaris_stage(
    ctx: Context,
    lop_path: str,
    prim_prefix: str = "/",
    prim_types: List[str] = None,
    force_cook: bool = False,
    offset: int = 0,
    limit: int = 100,
) -> dict:
    """Inspect a Solaris LOP USD stage: cameras, lights, materials, RenderSettings, RenderVars/AOVs, and paginated prims."""
    payload = {
        "lop_path": lop_path,
        "prim_prefix": prim_prefix,
        "force_cook": force_cook,
        "offset": offset,
        "limit": limit,
    }
    if prim_types is not None:
        payload["prim_types"] = prim_types
    return _send_houdini("inspect_solaris_stage", payload, timeout=60.0)


@mcp.tool()
def render_solaris_preview(
    ctx: Context,
    lop_path: str,
    camera_path: str = None,
    width: int = 768,
    height: int = None,
    samples: int = 20,
    engine: str = "cpu",
    render_var: str = None,
    recook_lops: List[str] = None,
    output_path: str = None,
    keep_file: bool = False,
    timeout_s: float = 180.0,
    queued: bool = False,
) -> Any:
    """Render a Karma preview directly from any Solaris LOP (preserving Manual update mode)
    and return native MCP image content.
    """
    payload = {
        "lop_path": lop_path,
        "width": width,
        "samples": samples,
        "engine": engine,
        "keep_file": keep_file,
        "timeout_s": timeout_s,
    }
    if camera_path:
        payload["camera_path"] = camera_path
    if height is not None:
        payload["height"] = height
    if render_var:
        payload["render_var"] = render_var
    if recook_lops:
        payload["recook_lops"] = recook_lops
    if output_path:
        payload["output_path"] = output_path

    if queued:
        return _send_houdini("start_job", {
            "operation": "render_solaris_preview",
            "parameters": payload,
        })

    envelope = _send_houdini(
        "render_solaris_preview",
        payload,
        timeout=max(30.0, float(timeout_s) + 15.0),
    )
    return _image_tool_result(envelope)

@mcp.tool()
def capture_viewport_screenshot(
    ctx: Context,
    width: int = 960,
    height: int = 540,
    beauty_pass: bool = False,
    queued: bool = True,
) -> Any:
    """Queue a viewport PNG checkpoint; retrieve native image content with get_job_result.

    By default this keeps selection and viewport overlays, which is useful for
    reviewing groups, masks, and visual regressions after an edit. Set
    beauty_pass for an overlay-free image. queued=False uses synchronous capture
    and may time out on a cold or costly scene.
    """
    parameters = {
        "width": width,
        "height": height,
        "beauty_pass": beauty_pass,
    }
    if queued:
        return _send_houdini("start_job", {
            "operation": "capture_viewport_screenshot", "parameters": parameters,
        })
    envelope = _send_houdini("capture_viewport_screenshot", parameters)
    return _image_tool_result(envelope)


# -------------------------------------------------------------------
# Jobs, Discovery, and Validation
# -------------------------------------------------------------------

@mcp.tool()
def start_houdini_job(
    ctx: Context,
    operation: str,
    parameters: Dict[str, Any] = None,
) -> dict:
    """Queue a supported long-running operation. Use get_job_status until it completes."""
    return _send_houdini("start_job", {
        "operation": operation,
        "parameters": parameters or {},
    })


@mcp.tool()
def get_job_status(ctx: Context, job_id: str) -> dict:
    """Return state, progress, errors, and result availability for one Houdini job."""
    return _send_houdini(
        "get_job_status",
        {"job_id": job_id},
        status_channel=True,
    )


@mcp.tool()
def get_job_result(ctx: Context, job_id: str) -> Any:
    """Return a completed job result, including native MCP image content when present."""
    envelope = _send_houdini(
        "get_job_result",
        {"job_id": job_id},
        status_channel=True,
    )
    if envelope.get("status") != "success":
        return envelope

    serialized = json.dumps(envelope.get("result", {}))
    if '"image_base64"' in serialized:
        return _image_tool_result(envelope)
    return envelope


@mcp.tool()
def cancel_job(ctx: Context, job_id: str) -> dict:
    """Cancel a queued job. Running main-thread Houdini operations cannot be interrupted safely."""
    return _send_houdini(
        "cancel_job",
        {"job_id": job_id},
        status_channel=True,
    )


@mcp.tool()
def list_jobs(
    ctx: Context,
    state: str = None,
    offset: int = 0,
    limit: int = 50,
) -> dict:
    """List recent Houdini jobs with optional state filtering and pagination."""
    return _send_houdini(
        "list_jobs",
        {
            "state": state,
            "offset": offset,
            "limit": limit,
        },
        status_channel=True,
    )


@mcp.tool()
def list_node_types(
    ctx: Context,
    category: str = None,
    search: str = None,
    offset: int = 0,
    limit: int = 100,
) -> dict:
    """Discover installed Houdini node types by category or text with stable pagination."""
    return _send_houdini("list_node_types", {
        "category": category,
        "search": search,
        "offset": offset,
        "limit": limit,
    })


@mcp.tool()
def get_node_type_schema(
    ctx: Context,
    node_type: str,
    category: str = None,
) -> dict:
    """Return reflected inputs and complete parameter metadata for one node type."""
    return _send_houdini("get_node_type_schema", {
        "node_type": node_type,
        "category": category,
    })


@mcp.tool()
def list_parameters(
    ctx: Context,
    path: str = None,
    node_type: str = None,
    category: str = None,
    search: str = None,
    offset: int = 0,
    limit: int = 100,
) -> dict:
    """List parameters and constraints for a live node or installed node type."""
    return _send_houdini("list_parameters", {
        "path": path,
        "node_type": node_type,
        "category": category,
        "search": search,
        "offset": offset,
        "limit": limit,
    })


@mcp.tool()
def list_hdas(
    ctx: Context,
    search: str = None,
    offset: int = 0,
    limit: int = 100,
) -> dict:
    """Discover installed Houdini digital assets and their source libraries."""
    return _send_houdini("list_hdas", {
        "search": search,
        "offset": offset,
        "limit": limit,
    })


@mcp.tool()
def get_cook_diagnostics(
    ctx: Context,
    path: str,
    force: bool = False,
    cook: bool = False,
) -> dict:
    """Read cached diagnostics by default. For costly cooking queue this operation with cook=True."""
    return _send_houdini("get_cook_diagnostics", {
        "path": path,
        "force": force,
        "cook": cook,
    })


@mcp.tool()
def get_geometry_summary(
    ctx: Context,
    path: str,
    force_cook: bool = False,
    include_numeric_check: bool = True,
    max_elements: int = 10000,
) -> dict:
    """Return topology, bounds, attributes, groups, and NaN/Inf diagnostics."""
    return _send_houdini("get_geometry_summary", {
        "path": path,
        "force_cook": force_cook,
        "include_numeric_check": include_numeric_check,
        "max_elements": max_elements,
    })


@mcp.tool()
def validate_node(
    ctx: Context,
    path: str,
    expectations: Dict[str, Any] = None,
    force_cook: bool = False,
    max_elements: int = 10000,
) -> dict:
    """Evaluate explicit postconditions for cook health, topology, bounds, attributes, and groups."""
    return _send_houdini("validate_node", {
        "path": path,
        "expectations": expectations,
        "force_cook": force_cook,
        "max_elements": max_elements,
    })

# -------------------------------------------------------------------
# NEW OPUS API Tools
# -------------------------------------------------------------------

@mcp.tool()
def opus_get_model_names(ctx: Context) -> List[str]:
    """
    Returns a list of available OPUS component/structure names.
    """
    # Currently uses the hardcoded list from helpers
    return get_all_component_names()

@mcp.tool()
def opus_get_model_params_schema(ctx: Context, structure: str) -> dict:
    """
    Retrieves the parameter schema or format instructions for a given OPUS model structure.
    Returns a dictionary, which might contain 'result' (JSON schema) or 'result_format_instructions' (string).
    Check 'statusCode' for success (200) or failure (e.g., 500).
    """
    if not structure:
        return {"statusCode": 400, "error": "Structure name cannot be empty."}
    # This function now returns a dict with statusCode and result/error
    return get_formatted_opus_params(structure)

@mcp.tool()
def opus_create_model(ctx: Context, structure: str, parameters: Dict[str, Any], count: int = 1) -> dict:
    """
    Starts a batch job to create one or more 3D models using the OPUS API.
    Requires the model structure name and a dictionary of parameters.
    Returns a dictionary containing the 'batch_id' on success (statusCode 200) or an error message.
    """
    if not structure:
        return {"statusCode": 400, "error": "Structure name cannot be empty."}
    if not isinstance(parameters, dict):
         return {"statusCode": 400, "error": "Parameters must be a valid JSON object (dict)."}
    if not isinstance(count, int) or count < 1:
         return {"statusCode": 400, "error": "Count must be a positive integer."}

    # This function handles API call and returns dict with statusCode and batch_id/error
    return create_opus_component(structure, parameters, count)

@mcp.tool()
def opus_variate_model(ctx: Context, result_id: str, count: int = 12) -> dict:
    """
    Starts a batch job to create variations of an existing OPUS model result.
    Requires the result_id of the base model.
    Returns a dictionary containing the 'batch_id' on success (statusCode 200) or an error message.
    """
    if not result_id:
        return {"statusCode": 400, "error": "Result ID cannot be empty."}
    if not isinstance(count, int) or count < 1:
         return {"statusCode": 400, "error": "Count must be a positive integer."}

    # This function handles API call and returns dict with statusCode and batch_id/error
    return variate_opus_result(result_id, count)

# -------------------------------------------------------------------
# NEW Tools Forwarding to Houdini for OPUS Job Handling
# -------------------------------------------------------------------

@mcp.tool()
def opus_check_job_status(ctx: Context, batch_id: str) -> dict:
    """
    Checks the status of an OPUS batch job directly via the API.
    Requires the batch_id returned by opus_create_model or opus_variate_model.
    Returns the JSON response from the OPUS API, including status and potential download URLs, or an error dictionary.
    """
    if not batch_id:
        return {"error": "Batch ID cannot be empty."}

    # Call the helper function directly
    result = get_opus_job_result(batch_job_id=batch_id)
    return result # Return the dictionary (contains result or error)

@mcp.tool()
def opus_import_model_url(ctx: Context, download_url: str, node_name: str = None) -> dict:
    """Queue download and import of an OPUS model into Houdini."""
    if not download_url:
        return failure(
            "invalid_argument",
            "download_url cannot be empty.",
            origin="mcp.opus_import_model_url",
        )
    parsed_name = os.path.splitext(os.path.basename(urlparse(download_url).path))[0]
    return _send_houdini("start_job", {
        "operation": "import_opus_url",
        "parameters": {
            "url": download_url,
            "node_name": node_name or parsed_name or "opus_import",
        },
    })

# --- Add get_opus_job_result helper (Updated for RapidAPI) ---
def get_opus_job_result(batch_job_id: str) -> dict:
    """
    Query OPUS API via RapidAPI for latest job info (including download URLs).
    Uses GET_JOB_RESULT_URL constructed from RapidAPI env vars.
    Returns the JSON response as a dictionary.
    On error, returns a dictionary with an 'error' key.
    """
    if not RAPIDAPI_HOST_URL: # Check RapidAPI config
        return {"error": "RAPIDAPI_HOST_URL not configured."}
    if not batch_job_id:
        return {"error": "batch_job_id cannot be empty."}

    url = GET_JOB_RESULT_URL # Use RapidAPI URL
    params = { "result_uid": batch_job_id } # Parameter name from user example, check RapidAPI docs
    headers = {
        "accept": "application/json",
        'x-rapidapi-host': RAPIDAPI_HOST,
        'x-rapidapi-key': RAPIDAPI_KEY
    }
    try:
        logger.info(f"Querying job status (RapidAPI): URL={url}, Params={params}")
        resp = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
        resp.raise_for_status() # Raise HTTPError for bad responses (4xx or 5xx)
        return resp.json()
    except requests.exceptions.HTTPError as e:
        logger.error(f"RapidAPI Error {e.response.status_code} getting job result: {e.response.text}")
        try:
             # Return the error structure from the API if possible
             return {"error": e.response.json(), "status_code": e.response.status_code}
        except json.JSONDecodeError:
             return {"error": f"RapidAPI Error {e.response.status_code}: {e.response.text}", "status_code": e.response.status_code}
    except requests.exceptions.RequestException as e:
        logger.error(f"RapidAPI request failed getting job result: {str(e)}")
        return {"error": f"RapidAPI request failed: {str(e)}"}
    except json.JSONDecodeError as e:
        logger.error(f"Failed to decode job status RapidAPI response: {str(e)}")
        return {"error": "Failed to decode job status RapidAPI response."}
# --- End get_opus_job_result helper ---


# -------------------------------------------------------------------
# HoudiniLens v3.2 Tools: Hardware, Live-GUI Sessions & In-Process Sweeps
# -------------------------------------------------------------------

@mcp.tool()
def get_hardware_profile(ctx: Context, refresh: bool = False) -> dict:
    """Detect host CPU, RAM, GPUs, Houdini binaries, and recommended background render/Karma XPU budgets."""
    try:
        profile = detect_hardware_profile(refresh=refresh)
        return success(profile)
    except Exception as exc:
        return failure("hardware_probe_failed", str(exc), origin="mcp.hardware")


@mcp.tool()
def list_sessions(
    ctx: Context,
    prune_dead: bool = True,
    probe_live: bool = False,
    kind: str = None,
) -> dict:
    """List active interactive Houdini GUI sessions ordered by liveness, reachability, and activity."""
    try:
        sessions = _session_registry.list_sessions(
            prune_dead=prune_dead, probe_live=probe_live, kind=kind
        )
        host, port, status_port = _active_target()
        return success({
            "active_target": {"host": host, "port": port, "status_port": status_port},
            "selected_session_id": _selected_session.get("session_id") if _selected_session else None,
            "session_count": len(sessions),
            "sessions": sessions,
        })
    except Exception as exc:
        return failure("session_list_failed", str(exc), origin="mcp.sessions")


@mcp.tool()
def select_session(
    ctx: Context,
    session_id: str = None,
    hip_file: str = None,
) -> dict:
    """Pin subsequent MCP calls to a live Houdini GUI session by session_id or open hip_file (omit both to auto-latch)."""
    global _selected_session
    try:
        if not session_id and not hip_file:
            _selected_session = None
            _reset_connections()
            host, port, status_port = _active_target()
            return success({
                "mode": "auto_latch_gui",
                "host": host,
                "port": port,
                "status_port": status_port,
            })
        resolved = _session_registry.resolve_session(
            session_id=session_id,
            hip_file=hip_file,
            probe_live=True,
        )
        _selected_session = resolved
        _reset_connections()
        return success({"mode": "pinned", "session": resolved})
    except Exception as exc:
        return failure("session_select_failed", str(exc), origin="mcp.sessions")


@mcp.tool()
def sweep_variants(
    ctx: Context,
    base_setup: Dict[str, Any],
    variants: List[Dict[str, Any]],
    max_concurrency: int = None,
    timeout_s: float = 180.0,
    build_contact_sheet: bool = False,
    columns: int = 2,
    tile_width: int = 320,
    tile_height: int = 320,
) -> Any:
    """Run parameter/seed variants sequentially in-process on the latched live Houdini GUI session (restoring parameters afterwards)."""
    _ = max_concurrency  # Retained for caller compatibility; live GUI sweeps always run at concurrency=1.
    try:
        if not isinstance(variants, list) or not variants:
            return failure("invalid_argument", "variants must be a non-empty list.", origin="mcp.sweep_variants")
        setup = dict(base_setup or {})
        if setup.get("hip_file") or any(isinstance(v, dict) and v.get("hip_file") for v in variants):
            return failure(
                "hip_reload_disallowed_in_live_gui",
                "sweep_variants runs in-process on the live Houdini GUI session and refuses hip_file reloads to protect open work.",
                origin="mcp.sweep_variants",
                suggestion="Remove 'hip_file' from base_setup/variants; open the target HIP file in Houdini GUI first.",
            )

        t0 = time.perf_counter()
        timeout = float(timeout_s)
        touched_parms: Dict[str, set[str]] = {}
        for variant in variants:
            if not isinstance(variant, dict):
                continue
            target_node = variant.get("target_node") or setup.get("target_node")
            parm_edits = variant.get("parameters")
            if target_node and isinstance(parm_edits, dict) and parm_edits:
                touched_parms.setdefault(str(target_node), set()).update(str(k) for k in parm_edits.keys())

        # Pre-snapshot touched node parameters before applying any variant.
        pre_snapshots: Dict[str, Dict[str, Any]] = {}
        if touched_parms:
            touched_nodes = list(touched_parms.keys())
            for chunk_start in range(0, len(touched_nodes), 50):
                chunk = touched_nodes[chunk_start:chunk_start + 50]
                snap_resp = _send_houdini(
                    "inspect_nodes",
                    {"paths": chunk, "detail": "full", "evaluate": True},
                    timeout=timeout,
                )
                if snap_resp.get("status") == "success":
                    for rec in (snap_resp.get("result") or {}).get("nodes") or []:
                        if not isinstance(rec, dict) or rec.get("found") is False:
                            continue
                        npath = rec.get("path")
                        if not npath or npath not in touched_parms:
                            continue
                        parms_obj = rec.get("parameters")
                        if isinstance(parms_obj, dict):
                            node_snap = pre_snapshots.setdefault(npath, {})
                            for pname in touched_parms[npath]:
                                if pname in parms_obj:
                                    entry = parms_obj[pname]
                                    node_snap[pname] = entry.get("value") if isinstance(entry, dict) else entry
                else:
                    for npath in chunk:
                        info_resp = _send_houdini("get_node_info", {"path": npath}, timeout=timeout)
                        if info_resp.get("status") != "success":
                            continue
                        parms_list = (info_resp.get("result") or {}).get("parameters")
                        if isinstance(parms_list, list):
                            node_snap = pre_snapshots.setdefault(npath, {})
                            for pitem in parms_list:
                                if isinstance(pitem, dict) and pitem.get("name") in touched_parms[npath]:
                                    node_snap[pitem["name"]] = pitem.get("value")

        restore_values: Dict[str, Dict[str, Any]] = {}
        results: List[Dict[str, Any]] = []
        restore_errors: List[Dict[str, Any]] = []
        restored_count = 0

        try:
            for index, variant in enumerate(variants):
                if not isinstance(variant, dict):
                    results.append({
                        "index": index,
                        "label": f"variant_{index:02d}",
                        "verdict": "error",
                        "error": {"code": "invalid_argument", "message": "Each variant must be a dict."},
                    })
                    continue
                label = str(variant.get("label") or f"variant_{index:02d}")
                vt0 = time.perf_counter()
                target_node = variant.get("target_node") or setup.get("target_node")
                expectations = variant.get("expectations", setup.get("expectations"))
                include_geo = bool(setup.get("include_geometry_summary", True))
                result_entry: Dict[str, Any] = {
                    "index": index,
                    "label": label,
                    "parameters": variant.get("parameters") or {},
                    "verdict": "pass",
                    "validation": None,
                    "geometry_summary": None,
                    "preview": None,
                    "error": None,
                }

                ops = variant.get("operations") or setup.get("operations_template")
                scope_path = variant.get("scope_path") or setup.get("scope_path")
                if ops and scope_path:
                    rev_resp = _send_houdini("get_graph_revision", {"path": scope_path}, timeout=timeout)
                    rev = (rev_resp.get("result") or {}).get("revision") if rev_resp.get("status") == "success" else None
                    patch_resp = _send_houdini(
                        "apply_graph_patch",
                        {
                            "scope_path": scope_path,
                            "operations": ops,
                            "expected_revision": rev,
                            "idempotency_key": f"sweep-{uuid.uuid4().hex[:12]}-{index}",
                        },
                        timeout=timeout,
                    )
                    if patch_resp.get("status") == "error":
                        result_entry["verdict"] = "fail"
                        result_entry["error"] = patch_resp.get("error")
                        result_entry["elapsed_ms"] = round((time.perf_counter() - vt0) * 1000.0, 2)
                        results.append(result_entry)
                        continue

                parm_edits = variant.get("parameters")
                if parm_edits and target_node:
                    node_key = str(target_node)
                    # Record pre-edit values before mutating so finally can restore exact initial state.
                    node_restore = restore_values.setdefault(node_key, {})
                    node_pre = pre_snapshots.get(node_key) or {}
                    for pname in parm_edits.keys():
                        if pname not in node_restore and pname in node_pre:
                            node_restore[pname] = node_pre[pname]
                    edit_resp = _send_houdini(
                        "set_parameters",
                        {"path": node_key, "parameters": parm_edits},
                        timeout=timeout,
                    )
                    if edit_resp.get("status") == "error":
                        result_entry["verdict"] = "fail"
                        result_entry["error"] = edit_resp.get("error")
                        result_entry["elapsed_ms"] = round((time.perf_counter() - vt0) * 1000.0, 2)
                        results.append(result_entry)
                        continue
                    for ch_item in (edit_resp.get("result") or {}).get("changed") or []:
                        if isinstance(ch_item, dict):
                            cname = ch_item.get("name")
                            if cname and cname not in node_restore and ch_item.get("old") is not None:
                                node_restore[cname] = ch_item["old"]

                if target_node:
                    val_resp = _send_houdini(
                        "validate_node",
                        {
                            "path": target_node,
                            "expectations": expectations or {"no_errors": True, "require_geometry": True},
                            "force_cook": True,
                        },
                        timeout=timeout,
                    )
                    if val_resp.get("status") == "error":
                        result_entry["verdict"] = "fail"
                        result_entry["error"] = val_resp.get("error")
                    else:
                        val_data = val_resp.get("result") or {}
                        result_entry["validation"] = val_data
                        result_entry["verdict"] = val_data.get("verdict") or (
                            "pass" if val_data.get("passed") is True else (
                                "fail" if val_data.get("passed") is False else "inconclusive"
                            )
                        )
                        if include_geo and val_data.get("geometry"):
                            geo = val_data["geometry"]
                            result_entry["geometry_summary"] = {
                                "topology": geo.get("topology"),
                                "bounds": geo.get("bounds"),
                            }

                capture_cmd = variant.get("capture_command") or setup.get("capture_command")
                if capture_cmd:
                    cap_params = dict(setup.get("capture_params") or {})
                    cap_params.update(variant.get("capture_params") or {})
                    cap_resp = _send_houdini(capture_cmd, cap_params, timeout=timeout)
                    if cap_resp.get("status") == "success":
                        result_entry["preview"] = cap_resp.get("result")
                    else:
                        result_entry["preview_error"] = cap_resp.get("error")

                result_entry["elapsed_ms"] = round((time.perf_counter() - vt0) * 1000.0, 2)
                results.append(result_entry)
        finally:
            for node_path, saved_parms in restore_values.items():
                if not saved_parms:
                    continue
                restore_resp = _send_houdini(
                    "set_parameters",
                    {"path": node_path, "parameters": saved_parms},
                    timeout=timeout,
                )
                if restore_resp.get("status") == "success":
                    restored_count += len(saved_parms)
                else:
                    restore_errors.append({
                        "path": node_path,
                        "parameters": list(saved_parms.keys()),
                        "error": restore_resp.get("error"),
                    })

        counts = {
            "pass": sum(1 for r in results if r.get("verdict") == "pass"),
            "fail": sum(1 for r in results if r.get("verdict") == "fail"),
            "inconclusive": sum(1 for r in results if r.get("verdict") == "inconclusive"),
            "error": sum(1 for r in results if r.get("verdict") == "error"),
        }
        sweep_res: Dict[str, Any] = {
            "variant_count": len(results),
            "concurrency_used": 1,
            "execution_mode": "live_gui_in_process",
            "restored_parameters": restored_count,
            "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "summary": counts,
            "variants": results,
        }
        if restore_errors:
            sweep_res["restore_errors"] = restore_errors

        if build_contact_sheet:
            entries = []
            for item in sweep_res.get("variants") or []:
                preview = item.get("preview") or {}
                b64 = preview.get("image_base64")
                fp = preview.get("filepath_on_server")
                if b64 or fp:
                    entries.append({
                        "label": item.get("label"),
                        "verdict": item.get("verdict"),
                        "image_base64": b64,
                        "path": fp,
                    })
            if entries:
                sheet = _local_contact_sheet(
                    entries,
                    columns=columns,
                    tile_width=tile_width,
                    tile_height=tile_height,
                    include_base64=True,
                )
                sweep_res["contact_sheet"] = {
                    k: v for k, v in sheet.items() if k != "image_base64"
                }
                return _image_tool_result(success({
                    "sweep": sweep_res,
                    "format": "png",
                    "image_base64": sheet["image_base64"],
                }))
        return success(sweep_res)
    except Exception as exc:
        return failure("sweep_failed", str(exc), origin="mcp.sweep_variants")


# -------------------------------------------------------------------
# HoudiniLens v2.0 Tools: Tiered Inspection, Indexing & Docs Search
# -------------------------------------------------------------------

@mcp.tool()
def inspect_network(
    ctx: Context,
    path: str = None,
    detail: str = "standard",
    output_format: str = "json",
    limit: int = 200,
    offset: int = 0,
    evaluate: bool = False,
) -> dict:
    """Token-efficient tiered network inspection (summary/standard/full, json or compact_text). Never cooks unless evaluate=True."""
    payload = {
        "detail": detail,
        "output_format": output_format,
        "limit": limit,
        "offset": offset,
        "evaluate": evaluate,
    }
    if path:
        payload["path"] = path
    return _send_houdini("inspect_network", payload)


@mcp.tool()
def inspect_nodes(
    ctx: Context,
    paths: List[str],
    detail: str = "standard",
    evaluate: bool = False,
) -> dict:
    """Batch-inspect up to 50 Houdini nodes in one call with fuzzy suggestions for missing paths."""
    return _send_houdini("inspect_nodes", {
        "paths": paths,
        "detail": detail,
        "evaluate": evaluate,
    })


@mcp.tool()
def trace_dependencies(
    ctx: Context,
    path: str,
    direction: str = "both",
    max_depth: int = 6,
    include_references: bool = True,
) -> dict:
    """Trace wire edges AND cross-network channel/object_merge/stage/material references without cooking."""
    return _send_houdini("trace_dependencies", {
        "path": path,
        "direction": direction,
        "max_depth": max_depth,
        "include_references": include_references,
    })


@mcp.tool()
def audit_scene(
    ctx: Context,
    scope_path: str = "/",
    check_files: bool = True,
    max_nodes: int = 25000,
) -> dict:
    """Audit scene for missing files, cook errors, warnings, unlocked HDAs, and unconnected SOP nodes."""
    return _send_houdini("audit_scene", {
        "scope_path": scope_path,
        "check_files": check_files,
        "max_nodes": max_nodes,
    }, timeout=60.0)


@mcp.tool()
def search_houdini_docs(
    ctx: Context,
    query: str,
    domain: str = "all",
    limit: int = 8,
) -> dict:
    """Search curated H21/H22 idioms, live hou API docstrings, and local $HFS help ZIPs."""
    resp = _send_houdini("search_houdini_docs", {
        "query": query,
        "domain": domain,
        "limit": limit,
    })
    if resp.get("status") == "success":
        return resp
    # Fall back seamlessly to local offline curated cards + HFS help when Houdini isn't connected.
    try:
        return success(_local_search_docs(query, domain=domain, limit=limit))
    except Exception as exc:
        return failure("docs_search_failed", str(exc), origin="mcp.docs")


# -------------------------------------------------------------------
# HoudiniLens v2.0 Tools: Code Authoring (VEX, OpenCL GPU, Python, APEX)
# -------------------------------------------------------------------

@mcp.tool()
def author_node_code(
    ctx: Context,
    path: str = None,
    parent_path: str = None,
    node_type: str = "attribwrangle",
    name: str = None,
    code: str = None,
    search_replace: List[Dict[str, str]] = None,
    run_over: str = None,
    spare_parameters: List[Dict[str, Any]] = None,
    auto_create_ch_parms: bool = False,
    code_parm: str = None,
    verify: bool = True,
) -> dict:
    """Create or patch VEX/OpenCL/Python/APEX node code with ch*() extraction, line diagnostics, and attribute diff."""
    payload: Dict[str, Any] = {
        "node_type": node_type,
        "auto_create_ch_parms": auto_create_ch_parms,
        "verify": verify,
    }
    if path is not None:
        payload["path"] = path
    if parent_path is not None:
        payload["parent_path"] = parent_path
    if name is not None:
        payload["name"] = name
    if code is not None:
        payload["code"] = code
    if search_replace is not None:
        payload["search_replace"] = search_replace
    if run_over is not None:
        payload["run_over"] = run_over
    if spare_parameters is not None:
        payload["spare_parameters"] = spare_parameters
    if code_parm is not None:
        payload["code_parm"] = code_parm
    return _send_houdini("author_node_code", payload, timeout=60.0)


# -------------------------------------------------------------------
# HoudiniLens v2.0 Tools: Full HDA Engineering Lifecycle
# -------------------------------------------------------------------

@mcp.tool()
def configure_hda_interface(
    ctx: Context,
    path: str,
    parameters: List[Dict[str, Any]],
    clear_existing_spare: bool = False,
    bind_children: bool = True,
) -> dict:
    """Declaratively build HDA/subnet parameter interfaces and bind internal child parameters."""
    return _send_houdini("configure_hda_interface", {
        "path": path,
        "parameters": parameters,
        "clear_existing_spare": clear_existing_spare,
        "bind_children": bind_children,
    })


@mcp.tool()
def update_hda_definition(
    ctx: Context,
    path: str,
    new_version: str = None,
    python_module: str = None,
    help_text: str = None,
    extra_sections: Dict[str, str] = None,
    allow_in_place_overwrite: bool = False,
) -> dict:
    """Bump an HDA version or update HDA sections (PythonModule, Help) with atomic backup/rollback."""
    payload: Dict[str, Any] = {
        "path": path,
        "allow_in_place_overwrite": allow_in_place_overwrite,
    }
    if new_version is not None:
        payload["new_version"] = new_version
    if python_module is not None:
        payload["python_module"] = python_module
    if help_text is not None:
        payload["help_text"] = help_text
    if extra_sections is not None:
        payload["extra_sections"] = extra_sections
    return _send_houdini("update_hda_definition", payload, timeout=60.0)


@mcp.tool()
def verify_hda_portability(ctx: Context, path: str) -> dict:
    """Audit an HDA on the live Houdini GUI session for external path leaks, missing files, lock state, and cook errors."""
    return _send_houdini("audit_hda_portability", {"path": path})


# -------------------------------------------------------------------
# HoudiniLens v2.0 Tools: Visual Diffing, Contact Sheets, Profiling, UI & Scene
# -------------------------------------------------------------------

@mcp.tool()
def compare_renders(
    ctx: Context,
    image_a_path: str,
    image_b_path: str,
    diff_output_path: str = None,
    threshold: float = 0.05,
) -> Any:
    """Compare two renders (MAE, RMSE, PSNR, SSIM, silhouette IoU) and return a native diff heatmap image."""
    try:
        res = _local_compare_images(
            image_a_path,
            image_b_path,
            diff_output_path=diff_output_path,
            threshold=threshold,
            include_base64=True,
        )
        return _image_tool_result(success(res))
    except Exception as exc:
        return failure("compare_renders_failed", str(exc), origin="mcp.vision")


@mcp.tool()
def render_contact_sheet(
    ctx: Context,
    image_entries: List[Dict[str, Any]],
    columns: int = 2,
    tile_width: int = 384,
    tile_height: int = 384,
    output_path: str = None,
) -> Any:
    """Composite multiple renders or variant thumbnails into one labeled contact-sheet PNG."""
    try:
        res = _local_contact_sheet(
            image_entries,
            columns=columns,
            tile_width=tile_width,
            tile_height=tile_height,
            output_path=output_path,
            include_base64=True,
        )
        return _image_tool_result(success(res))
    except Exception as exc:
        return failure("contact_sheet_failed", str(exc), origin="mcp.vision")


@mcp.tool()
def render_turntable(
    ctx: Context,
    views: int = 6,
    elevation: float = -20.0,
    render_engine: str = "opengl",
    karma_engine: str = "auto",
    target_paths: List[str] = None,
    resolution: List[int] = None,
) -> dict:
    """Queue a multi-angle turntable capture around the target asset."""
    return _send_houdini("start_job", {
        "operation": "render_turntable",
        "parameters": {
            "views": views,
            "elevation": elevation,
            "render_engine": render_engine,
            "karma_engine": karma_engine,
            "target_paths": target_paths,
            "resolution": resolution,
        },
    })


@mcp.tool()
def profile_network(
    ctx: Context,
    path: str,
    frames: List[float] = None,
    top_n: int = 15,
    force_cook: bool = True,
) -> dict:
    """Profile cook times, cook counts, memory usage, and receive optimization hints (OpenCL, compile blocks)."""
    return _send_houdini("profile_network", {
        "path": path,
        "frames": frames,
        "top_n": top_n,
        "force_cook": force_cook,
    }, timeout=120.0)


@mcp.tool()
def navigate_ui(
    ctx: Context,
    network_path: str = None,
    select_paths: List[str] = None,
    frame_target: bool = None,
    shading_mode: str = None,
) -> dict:
    """Jump Houdini's Network Editor, selection, Scene Viewer framing, or shading mode."""
    payload: Dict[str, Any] = {}
    if network_path is not None:
        payload["network_path"] = network_path
    if select_paths is not None:
        payload["select_paths"] = select_paths
    if frame_target is not None:
        payload["frame_target"] = frame_target
    if shading_mode is not None:
        payload["shading_mode"] = shading_mode
    return _send_houdini("navigate_ui", payload)


@mcp.tool()
def manage_scene(
    ctx: Context,
    action: str = "info",
    filepath: str = None,
    ignore_unsaved: bool = False,
    output_subdir: str = None,
    force_reload: bool = False,
) -> dict:
    """Inspect HIP info, save, save incremental _v### versions, load safely (latches without clobbering if already open), or allocate versioned output dirs."""
    payload: Dict[str, Any] = {
        "action": action,
        "ignore_unsaved": ignore_unsaved,
        "force_reload": force_reload,
    }
    if filepath is not None:
        payload["filepath"] = filepath
    if output_subdir is not None:
        payload["output_subdir"] = output_subdir
    return _send_houdini("manage_scene", payload)


# -------------------------------------------------------------------
# UE 5.9-Style Tool Search Meta-Tools (keeps tools/list lean in tool_search mode)
# -------------------------------------------------------------------

@mcp.tool()
def list_toolsets(ctx: Context) -> dict:
    """List available HoudiniLens toolsets with descriptions and tool names."""
    return success({"tool_mode": _TOOL_MODE, "toolsets": TOOLSET_REGISTRY.list_toolsets()})


@mcp.tool()
def describe_tools(ctx: Context, tool_names: List[str]) -> dict:
    """Return full parameter schemas, descriptions, and access hints for named tools."""
    found = []
    missing = []
    all_tools = _ALL_TOOL_OBJECTS
    for name in tool_names:
        tool_obj = all_tools.get(name)
        if tool_obj is None:
            missing.append(name)
            continue
        meta = TOOLSET_REGISTRY.get_entry(name) or {}
        found.append({
            "name": tool_obj.name,
            "description": tool_obj.description,
            "parameters": tool_obj.parameters,
            **meta,
        })
    return success({"tools": found, "missing": missing})


@mcp.tool()
async def call_toolset_tool(ctx: Context, tool_name: str, arguments: Dict[str, Any] = None) -> Any:
    """Invoke any registered HoudiniLens tool dynamically (used in tool_search mode)."""
    tool_obj = _ALL_TOOL_OBJECTS.get(tool_name)
    if tool_obj is None:
        return failure("unknown_tool", f"Tool not found: {tool_name}", origin="mcp.tool_search")
    fn = tool_obj.fn
    args = dict(arguments or {})
    sig = inspect.signature(fn)
    if "ctx" in sig.parameters and "ctx" not in args:
        args["ctx"] = ctx
    result = fn(**args)
    if inspect.isawaitable(result):
        result = await result
    return result


# -------------------------------------------------------------------
# HoudiniLens v3.0 Tools (Co-Edit, CV, Metrology, Modern H22, Temporal, Recipes)
# -------------------------------------------------------------------

_cv_worker_bridge = _CVWorkerBridge()


@mcp.tool()
def subscribe_live_events(
    ctx: Context,
    scope_path: str = "/obj",
    track_selection: bool = True,
    track_hip: bool = True,
    track_node_changes: bool = True,
) -> dict:
    """Subscribe to live human UI edits, selection changes, and HIP events under scope_path."""
    return _send_houdini("subscribe_live_events", {
        "scope_path": scope_path,
        "track_selection": track_selection,
        "track_hip": track_hip,
        "track_node_changes": track_node_changes,
    })


@mcp.tool()
def poll_live_events(
    ctx: Context,
    since_cursor: int = 0,
    include_graph_diff: bool = True,
    scope_path: str = None,
    advance_baseline: bool = True,
) -> dict:
    """Poll human edits, selection changes, and structured graph diffs since the last cursor."""
    return _send_houdini("poll_live_events", {
        "since_cursor": since_cursor,
        "include_graph_diff": include_graph_diff,
        "scope_path": scope_path,
        "advance_baseline": advance_baseline,
    })


@mcp.tool()
def export_subgraph_delta(
    ctx: Context,
    scope_path: str,
    node_paths: list[str] = None,
    output_dir: str = None,
    capture_boundary_geo: bool = True,
) -> dict:
    """Export a portable subgraph delta JSON (plus .cpio and boundary .bgeo.sc when available)."""
    return _send_houdini("export_subgraph_delta", {
        "scope_path": scope_path,
        "node_paths": node_paths,
        "output_dir": output_dir,
        "capture_boundary_geo": capture_boundary_geo,
    })


@mcp.tool()
def fork_and_benchmark_subgraph(
    ctx: Context,
    scope_path: str,
    branches: list[dict],
    node_paths: list[str] = None,
    validate_node_name: str = None,
    expectations: dict = None,
) -> dict:
    """Fork a subgraph into isolated temporary subnets, benchmark branches, and rank winners without touching the live graph."""
    return _send_houdini("fork_and_benchmark_subgraph", {
        "scope_path": scope_path,
        "branches": branches,
        "node_paths": node_paths,
        "validate_node_name": validate_node_name,
        "expectations": expectations,
    }, timeout=300.0)


@mcp.tool()
def merge_subgraph_delta(
    ctx: Context,
    scope_path: str,
    delta: dict,
    expected_revision: str,
    clear_existing_targets: bool = True,
    undo_label: str = "HoudiniLens: Merge Subgraph",
    authorization: dict = None,
) -> dict:
    """Atomically merge a chosen subgraph delta into scope_path inside one Ctrl+Z undo group."""
    return _send_houdini("merge_subgraph_delta", {
        "scope_path": scope_path,
        "delta": delta,
        "expected_revision": expected_revision,
        "clear_existing_targets": clear_existing_targets,
        "undo_label": undo_label,
        "authorization": authorization,
    })


@mcp.tool()
def inventory_reference_images(
    ctx: Context,
    photo_root: str,
    sources_csv: str = None,
    sidecar_json: str = None,
    parent_capture_date: str = None,
    study_date: str = None,
    max_age_days: int = 730,
) -> dict:
    """Recursively inventory reference photos/walk frames with SHA-256 hashes, EXIF/PNG/sidecar provenance, and temporal quarantine policy."""
    try:
        return success(_local_inventory_refs(
            photo_root,
            sources_csv=sources_csv,
            sidecar_json=sidecar_json,
            parent_capture_date=parent_capture_date,
            study_date=study_date,
            max_age_days=max_age_days,
        ))
    except Exception as exc:
        return failure("inventory_failed", str(exc), origin="mcp.cv.inventory")


@mcp.tool()
def extract_video_frames(
    ctx: Context,
    video_path_or_dir: str,
    output_dir: str,
    fps: float = None,
    every_n: int = 1,
    provenance: str = None,
    capture_date: str = None,
    valid_from: str = None,
    construction_state: str = "built",
) -> dict:
    """Exhaustively extract or index video frames with monotonic timestamps, dimensions, SHA-256, and verified capture_date manifest."""
    try:
        res = _local_extract_video_frames(
            video_path_or_dir,
            output_dir,
            fps=fps,
            every_n=every_n,
            provenance=provenance,
            capture_date=capture_date,
            valid_from=valid_from,
            construction_state=construction_state,
        )
        return res if isinstance(res, dict) and res.get("status") == "error" else success(res)
    except Exception as exc:
        return failure("extract_frames_failed", str(exc), origin="mcp.cv.extract_video_frames")


@mcp.tool()
def segment_reference_images(
    ctx: Context,
    image_paths: list[str],
    vocabulary: list[str] = None,
    worker_mode: str = "auto",
    cached_replies: dict = None,
) -> dict:
    """Segment reference images via persistent CV worker with strict completeness and SHA-256 receipt checking."""
    try:
        return success(_cv_worker_bridge.segment_reference_images(
            image_paths, vocabulary=vocabulary, worker_mode=worker_mode, cached_replies=cached_replies,
        ))
    except Exception as exc:
        return failure("segmentation_failed", str(exc), origin="mcp.cv.segment")


@mcp.tool()
def recognize_architectural_text(
    ctx: Context,
    image_paths: list[str],
    languages: list[str] = None,
    worker_mode: str = "auto",
    cached_replies: dict = None,
) -> dict:
    """Run bilingual OCR through the persistent CV worker with Unicode normalization and receipt checking."""
    try:
        return success(_cv_worker_bridge.recognize_architectural_text(
            image_paths, languages=languages or ["zh-Hans", "en"], worker_mode=worker_mode, cached_replies=cached_replies,
        ))
    except Exception as exc:
        return failure("ocr_failed", str(exc), origin="mcp.cv.ocr")


@mcp.tool()
def extract_composed_stage(
    ctx: Context,
    lop_path: str,
    prim_patterns: list[str] = None,
    collections: list[str] = None,
    purposes: list[str] = None,
    bounds: dict = None,
    include_instances: bool = True,
    time_code: float = None,
) -> dict:
    """Extract composed USD meshes and cameras with configurable prim patterns and empty-coverage protection."""
    return _send_houdini("extract_composed_stage", {
        "lop_path": lop_path,
        "prim_patterns": prim_patterns,
        "collections": collections,
        "purposes": purposes,
        "bounds": bounds,
        "include_instances": include_instances,
        "time_code": time_code,
    })


@mcp.tool()
def index_scene_cameras(ctx: Context, lop_path: str, prim_patterns: list[str] = None) -> dict:
    """List Solaris cameras with calibration fingerprints distinct from render digests."""
    return _send_houdini("index_scene_cameras", {"lop_path": lop_path, "prim_patterns": prim_patterns})


@mcp.tool()
def match_reference_cameras(
    ctx: Context,
    lop_path: str,
    references: list[dict],
    min_edge_score: float = 0.70,
    min_margin: float = 0.04,
) -> dict:
    """Batch-independent 1-to-1 reference-to-camera matching verified by 3D projected depth edges."""
    return _send_houdini("match_reference_cameras", {
        "lop_path": lop_path,
        "references": references,
        "min_edge_score": min_edge_score,
        "min_margin": min_margin,
    })


@mcp.tool()
def generate_camera_candidates(
    ctx: Context,
    lop_path: str,
    target_center: list[float],
    radius: float = 15.0,
    eye_height: float = 1.65,
    azimuth_count: int = 8,
    focal_length: float = 35.0,
) -> dict:
    """Generate occlusion-tested candidate camera poses around a target world center."""
    return _send_houdini("generate_camera_candidates", {
        "lop_path": lop_path,
        "target_center": target_center,
        "radius": radius,
        "eye_height": eye_height,
        "azimuth_count": azimuth_count,
        "focal_length": focal_length,
    })


@mcp.tool()
def solve_reference_camera(
    ctx: Context,
    correspondences_3d_2d: list[dict],
    width: int,
    height: int,
    seed_camera: dict = None,
    refine_focal: bool = True,
    max_rms_px: float = 4.0,
    min_inliers: int = 6,
) -> dict:
    """Solve 3D-2D PnP camera pose and focal length with held-out reprojection RMS validation."""
    return _send_houdini("solve_reference_camera", {
        "correspondences_3d_2d": correspondences_3d_2d,
        "width": width,
        "height": height,
        "seed_camera": seed_camera,
        "refine_focal": refine_focal,
        "max_rms_px": max_rms_px,
        "min_inliers": min_inliers,
    })


@mcp.tool()
def render_inspection_passes(
    ctx: Context,
    lop_path: str,
    camera_path: str,
    width: int = 128,
    height: int = 72,
    output_dir: str = None,
    prim_patterns: list[str] = None,
    renderer: str = "auto",
    samples: int = 16,
    karma_engine: str = "auto",
) -> dict:
    """Render synchronized linear multi-channel EXR AOVs (Karma or GGX PBR diagnostic + Beauty/Clay/Albedo/Specular/Roughness/Metallic/Depth/P/N/PrimID/InstanceID/MaterialID/SubsetID/FaceID) and lookup table."""
    return _send_houdini("render_inspection_passes", {
        "lop_path": lop_path,
        "camera_path": camera_path,
        "width": width,
        "height": height,
        "output_dir": output_dir,
        "prim_patterns": prim_patterns,
        "renderer": renderer,
        "samples": samples,
        "karma_engine": karma_engine,
    }, timeout=180.0)


@mcp.tool()
def pick_viewport_pixel(
    ctx: Context,
    x: int,
    y: int,
    lop_path: str = None,
    camera_path: str = None,
    inspection_exr_path: str = None,
    id_lookup_table: dict = None,
    width: int = None,
    height: int = None,
) -> dict:
    """Map pixel (x, y) to world position, normal, USD prim, instance, subset-resolved material, material_source, PBR summary, and face_id."""
    return _send_houdini("pick_viewport_pixel", {
        "x": x,
        "y": y,
        "lop_path": lop_path,
        "camera_path": camera_path,
        "inspection_exr_path": inspection_exr_path,
        "id_lookup_table": id_lookup_table,
        "width": width,
        "height": height,
    })


@mcp.tool()
def reconstruct_reference_cloud(ctx: Context, observations: list[dict], registered_frame: bool = False) -> dict:
    """Fuse posed depth samples while tagging provenance and quarantining uncalibrated local reliefs."""
    return _send_houdini("reconstruct_reference_cloud", {
        "observations": observations,
        "registered_frame": registered_frame,
    })


@mcp.tool()
def register_point_cloud(
    ctx: Context,
    source_points: list[list[float]],
    target_anchors: list[list[float]],
    allow_scale: bool = True,
) -> dict:
    """Align a local point cloud to USD world anchors via Umeyama/Kabsch 3D similarity registration."""
    return _send_houdini("register_point_cloud", {
        "source_points": source_points,
        "target_anchors": target_anchors,
        "allow_scale": allow_scale,
    })


@mcp.tool()
def compare_scene_geometry(
    ctx: Context,
    lop_path: str,
    cloud_points: list[list[float]],
    tolerance_m: float = 0.25,
) -> dict:
    """Measure metric point-to-surface residuals attributed per USD prim."""
    return _send_houdini("compare_scene_geometry", {
        "lop_path": lop_path,
        "cloud_points": cloud_points,
        "tolerance_m": tolerance_m,
    })


@mcp.tool()
def protect_scene_prims(
    ctx: Context,
    lop_path: str,
    prim_paths: list[str],
    manifest_path: str = None,
    manifest_id: str = None,
    allow_material_edits: bool = True,
    clearance_margin_m: float = 0.05,
    replace_existing: bool = False,
    authorization: dict = None,
) -> dict:
    """Freeze geometry, topology, winding, volumetric envelope, and ray-visibility locks for protected USD prims."""
    return _send_houdini("protect_scene_prims", {
        "lop_path": lop_path,
        "prim_paths": prim_paths,
        "manifest_path": manifest_path,
        "manifest_id": manifest_id,
        "allow_material_edits": allow_material_edits,
        "clearance_margin_m": clearance_margin_m,
        "replace_existing": replace_existing,
        "authorization": authorization,
    })


@mcp.tool()
def verify_scene_invariants(
    ctx: Context,
    lop_path: str,
    manifest: dict = None,
    manifest_path: str = None,
    manifest_id: str = None,
) -> dict:
    """Verify protected prim fingerprints AND detect volumetric/raycast intrusions introduced under unrelated prim paths."""
    return _send_houdini("verify_scene_invariants", {
        "lop_path": lop_path,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "manifest_id": manifest_id,
    })


@mcp.tool()
def inspect_pedestrian_routes(
    ctx: Context,
    lop_path: str,
    waypoints: list[list[float]],
    route_width_m: float = 3.0,
    lateral_samples: int = 7,
    step_interval_m: float = 0.5,
    min_headroom_m: float = 2.4,
    max_step_riser_m: float = 0.22,
) -> dict:
    """Sample full pedestrian corridor widths for rails, curbs, elevation drops, and low headroom with prim attribution."""
    return _send_houdini("inspect_pedestrian_routes", {
        "lop_path": lop_path,
        "waypoints": waypoints,
        "route_width_m": route_width_m,
        "lateral_samples": lateral_samples,
        "step_interval_m": step_interval_m,
        "min_headroom_m": min_headroom_m,
        "max_step_riser_m": max_step_riser_m,
    })


@mcp.tool()
def extract_scene_section(
    ctx: Context,
    lop_path: str,
    plane_origin: list[float],
    plane_normal: list[float],
    output_png_path: str = None,
    width: int = 512,
    height: int = 384,
) -> dict:
    """Slice composed stage triangles along a plane and return 2D metric polylines plus optional annotated section PNG."""
    return _send_houdini("extract_scene_section", {
        "lop_path": lop_path,
        "plane_origin": plane_origin,
        "plane_normal": plane_normal,
        "output_png_path": output_png_path,
        "width": width,
        "height": height,
    })


@mcp.tool()
def compare_scene_appearance(
    ctx: Context,
    scene_revision: str,
    reference: dict,
    camera: dict,
    target: dict,
    measurements: dict,
    expected_camera_fingerprint: str = None,
    worker_complete: bool = True,
    protected: bool = False,
) -> dict:
    """Run causal appearance comparison (completeness -> temporal -> camera -> occlusion -> lettering/geometry -> albedo/lighting)."""
    return _send_houdini("compare_scene_appearance", {
        "scene_revision": scene_revision,
        "reference": reference,
        "camera": camera,
        "target": target,
        "measurements": measurements,
        "expected_camera_fingerprint": expected_camera_fingerprint,
        "worker_complete": worker_complete,
        "protected": protected,
    })


@mcp.tool()
def classify_discrepancies(
    ctx: Context,
    scene_revision: str,
    reference: dict,
    camera: dict,
    target: dict,
    measurements: dict,
    expected_camera_fingerprint: str = None,
    worker_complete: bool = True,
    protected: bool = False,
) -> dict:
    """Emit a Finding Schema v1.0 record with independent confidences and automatic_approval=false."""
    return _send_houdini("classify_discrepancies", {
        "scene_revision": scene_revision,
        "reference": reference,
        "camera": camera,
        "target": target,
        "measurements": measurements,
        "expected_camera_fingerprint": expected_camera_fingerprint,
        "worker_complete": worker_complete,
        "protected": protected,
    })


@mcp.tool()
def generate_inspection_report(
    ctx: Context,
    findings: list[dict],
    failed_jobs: int = 0,
    abstained_cameras: int = 0,
    total_references: int = None,
    invariant_result: dict = None,
) -> dict:
    """Aggregate findings into explicit epistemic buckets (never passes on empty/withheld reports)."""
    return _send_houdini("generate_inspection_report", {
        "findings": findings,
        "failed_jobs": failed_jobs,
        "abstained_cameras": abstained_cameras,
        "total_references": total_references,
        "invariant_result": invariant_result,
    })


@mcp.tool()
def validate_revision(
    ctx: Context,
    lop_path: str,
    expected_scene_revision: str,
    proposed_overlay_edits: list[dict],
    authorization: dict = None,
    manifest: dict = None,
    manifest_path: str = None,
    prior_findings: list[dict] = None,
) -> dict:
    """Validate explicitly authorized overlay edits, enforce protected locks, re-verify invariants, and invalidate stale findings."""
    return _send_houdini("validate_revision", {
        "lop_path": lop_path,
        "expected_scene_revision": expected_scene_revision,
        "proposed_overlay_edits": proposed_overlay_edits,
        "authorization": authorization,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "prior_findings": prior_findings,
    })


@mcp.tool()
def inspect_usd_composition(
    ctx: Context,
    lop_path: str,
    prim_path: str = "/",
    attribute_name: str = None,
    time_code: float = None,
) -> dict:
    """Inspect Solaris USD layer stack, composition arcs, winning opinions, variant sets, and collections."""
    return _send_houdini("inspect_usd_composition", {
        "lop_path": lop_path,
        "prim_path": prim_path,
        "attribute_name": attribute_name,
        "time_code": time_code,
    })


@mcp.tool()
def author_usd_overlay_layer(
    ctx: Context,
    lop_path: str,
    layer_save_path: str,
    edits: list[dict],
    attach_sublayer: bool = True,
    authorization: dict = None,
    undo_label: str = "HoudiniLens: USD Overlay",
) -> dict:
    """Write a validated reversible .usda overlay sublayer respecting protected-geometry locks."""
    return _send_houdini("author_usd_overlay_layer", {
        "lop_path": lop_path,
        "layer_save_path": layer_save_path,
        "edits": edits,
        "attach_sublayer": attach_sublayer,
        "authorization": authorization,
        "undo_label": undo_label,
    })


@mcp.tool()
def inspect_material_network(
    ctx: Context,
    lop_path: str,
    material_path: str = None,
    prim_path: str = None,
    face_id: int = None,
    time_code: float = None,
) -> dict:
    """Inspect a USD MaterialX / UsdPreviewSurface / Karma shader graph directly or resolved via (prim_path, face_id) GeomSubset binding."""
    return _send_houdini("inspect_material_network", {
        "lop_path": lop_path,
        "material_path": material_path,
        "prim_path": prim_path,
        "face_id": face_id,
        "time_code": time_code,
    })


@mcp.tool()
def inspect_copernicus_network(ctx: Context, cop_net_path: str) -> dict:
    """Inspect Copernicus 2D/3D GPU COP nodes, layers, resolutions, and OpenCL flags."""
    return _send_houdini("inspect_copernicus_network", {"cop_net_path": cop_net_path})


@mcp.tool()
def validate_copernicus_layer(
    ctx: Context,
    cop_node_path: str,
    layer_name: str = "C",
    channel_role: str = "auto",
    expectations: dict = None,
    preview_png_path: str = None,
) -> dict:
    """Validate PBR albedo energy, tangent-space normals, roughness/metallic range, and NaNs on a Copernicus layer."""
    return _send_houdini("validate_copernicus_layer", {
        "cop_node_path": cop_node_path,
        "layer_name": layer_name,
        "channel_role": channel_role,
        "expectations": expectations,
        "preview_png_path": preview_png_path,
    })


@mcp.tool()
def inspect_apex_graph(
    ctx: Context,
    node_path: str,
    packed_prim_name: str = None,
    detail: str = "standard",
) -> dict:
    """Inspect packed APEX rig graphs, ports, wires, promoted parameters, and type mismatches."""
    return _send_houdini("inspect_apex_graph", {
        "node_path": node_path,
        "packed_prim_name": packed_prim_name,
        "detail": detail,
    })


@mcp.tool()
def patch_apex_graph(
    ctx: Context,
    node_path: str,
    operations: list[dict],
    packed_prim_name: str = None,
    verify_cook: bool = True,
    undo_label: str = "HoudiniLens: Patch APEX Graph",
) -> dict:
    """Atomically patch a packed APEX graph with port type-compatibility checks and rollback."""
    return _send_houdini("patch_apex_graph", {
        "node_path": node_path,
        "operations": operations,
        "packed_prim_name": packed_prim_name,
        "verify_cook": verify_cook,
        "undo_label": undo_label,
    })


@mcp.tool()
def evaluate_apex_rig_poses(
    ctx: Context,
    node_path: str,
    test_poses: list[dict],
    rest_volume_tol: float = 0.35,
    max_edge_stretch_ratio: float = 3.0,
) -> dict:
    """Evaluate test poses on an APEX rig for NaN points, volume collapse, and extreme edge stretch."""
    return _send_houdini("evaluate_apex_rig_poses", {
        "node_path": node_path,
        "test_poses": test_poses,
        "rest_volume_tol": rest_volume_tol,
        "max_edge_stretch_ratio": max_edge_stretch_ratio,
    })


@mcp.tool()
def inspect_top_network(
    ctx: Context,
    top_net_path: str,
    include_work_items: bool = True,
    max_items_per_node: int = 50,
) -> dict:
    """Inspect PDG / TOPs node graph, work-item state tallies, outputs, and failed item logs."""
    return _send_houdini("inspect_top_network", {
        "top_net_path": top_net_path,
        "include_work_items": include_work_items,
        "max_items_per_node": max_items_per_node,
    })


@mcp.tool()
def execute_top_network(
    ctx: Context,
    top_node_path: str,
    generate_only: bool = False,
    dirty_first: bool = False,
    wait: bool = True,
    timeout_s: float = 300.0,
) -> dict:
    """Generate or cook a PDG / TOPs graph and return structured work-item diagnostics."""
    return _send_houdini("execute_top_network", {
        "top_node_path": top_node_path,
        "generate_only": generate_only,
        "dirty_first": dirty_first,
        "wait": wait,
        "timeout_s": timeout_s,
    }, timeout=max(float(timeout_s) + 15.0, 60.0))


@mcp.tool()
def import_walk_trajectory_camera(
    ctx: Context,
    target_parent_path: str,
    poses: list[dict],
    camera_name: str = "walk_cam",
    fps: float = 24.0,
    max_gap_s: float = 1.0,
    frame_transform_4x4: list[list[float]] = None,
    parent_has_frame_transform: bool = False,
) -> dict:
    """Import a 4D time-sampled walk trajectory camera with tracking-gap reporting and double-transform protection."""
    return _send_houdini("import_walk_trajectory_camera", {
        "target_parent_path": target_parent_path,
        "poses": poses,
        "camera_name": camera_name,
        "fps": fps,
        "max_gap_s": max_gap_s,
        "frame_transform_4x4": frame_transform_4x4,
        "parent_has_frame_transform": parent_has_frame_transform,
    })


@mcp.tool()
def validate_simulation(
    ctx: Context,
    node_path: str,
    frames: list[int] = None,
    start_frame: int = 1,
    end_frame: int = 48,
    stride: int = 8,
    max_velocity: float = 250.0,
    max_bbox_growth_ratio: float = 8.0,
    max_volume_drift_pct: float = 35.0,
    max_vdb_ram_mb: float = 4096.0,
    ground_y: float = None,
    abort_on_blowup: bool = True,
) -> dict:
    """Run strided temporal simulation checks catching NaN, velocity, bbox, volume drift, VDB RAM, and tunneling blowups."""
    return _send_houdini("validate_simulation", {
        "node_path": node_path,
        "frames": frames,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "stride": stride,
        "max_velocity": max_velocity,
        "max_bbox_growth_ratio": max_bbox_growth_ratio,
        "max_volume_drift_pct": max_volume_drift_pct,
        "max_vdb_ram_mb": max_vdb_ram_mb,
        "ground_y": ground_y,
        "abort_on_blowup": abort_on_blowup,
    }, timeout=300.0)


@mcp.tool()
def render_temporal_strip(
    ctx: Context,
    frames: list[int],
    camera_path: str = None,
    lop_path: str = None,
    columns: int = 4,
    tile_width: int = 320,
    tile_height: int = 240,
    output_path: str = None,
):
    """Render sampled frames into one labeled temporal motion-strip PNG and detect frozen simulations."""
    resp = _send_houdini("render_temporal_strip", {
        "frames": frames,
        "camera_path": camera_path,
        "lop_path": lop_path,
        "columns": columns,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "output_path": output_path,
    }, timeout=300.0)
    return _image_tool_result(resp)


@mcp.tool()
def index_hda_catalog(ctx: Context, extra_dirs: list[str] = None) -> dict:
    """Index loaded Houdini HDAs, $HOUDINI_PATH/otls libraries, and saved studio recipes."""
    return _send_houdini("index_hda_catalog", {"extra_dirs": extra_dirs})


@mcp.tool()
def search_recipes_and_hdas(
    ctx: Context,
    query: str,
    context: str = None,
    limit: int = 10,
) -> dict:
    """Search built-in H21/H22 procedural recipes, saved studio recipes, and indexed HDAs."""
    resp = _send_houdini("search_recipes_and_hdas", {"query": query, "context": context, "limit": limit})
    if resp.get("status") == "success":
        return resp
    return success(_local_search_recipes(query, context=context, limit=limit))


@mcp.tool()
def save_subgraph_recipe(
    ctx: Context,
    recipe_id: str,
    title: str,
    scope_path: str,
    node_paths: list[str] = None,
    description: str = "",
    tags: list[str] = None,
    context: str = "Sop",
) -> dict:
    """Save a validated live subgraph as a normalized portable JSON recipe."""
    return _send_houdini("save_subgraph_recipe", {
        "recipe_id": recipe_id,
        "title": title,
        "scope_path": scope_path,
        "node_paths": node_paths,
        "description": description,
        "tags": tags,
        "context": context,
    })


@mcp.tool()
def apply_subgraph_recipe(
    ctx: Context,
    recipe_id: str,
    target_scope_path: str,
    expected_revision: str,
    name_prefix: str = "",
    position_offset: list[float] = None,
    parameter_overrides: dict = None,
    undo_label: str = None,
) -> dict:
    """Instantiate a built-in or saved procedural recipe atomically inside one undo group."""
    return _send_houdini("apply_subgraph_recipe", {
        "recipe_id": recipe_id,
        "target_scope_path": target_scope_path,
        "expected_revision": expected_revision,
        "name_prefix": name_prefix,
        "position_offset": position_offset or [0.0, 0.0],
        "parameter_overrides": parameter_overrides,
        "undo_label": undo_label,
    })


# -------------------------------------------------------------------
# MCP Resources (UE 5.9 pattern: read-only live URIs)
# -------------------------------------------------------------------

@mcp.resource("houdini://session/capabilities", mime_type="application/json")
def resource_session_capabilities() -> str:
    return json.dumps(_send_houdini("get_session_capabilities"), indent=2)


@mcp.resource("houdini://hardware/profile", mime_type="application/json")
def resource_hardware_profile() -> str:
    return json.dumps(detect_hardware_profile(), indent=2)


@mcp.resource("houdini://sessions/list", mime_type="application/json")
def resource_sessions_list() -> str:
    return json.dumps(_session_registry.list_sessions(prune_dead=True), indent=2)


@mcp.resource("houdini://context/current", mime_type="application/json")
def resource_current_context() -> str:
    return json.dumps(_send_houdini("get_current_context"), indent=2)


@mcp.resource("houdini://docs/topics", mime_type="application/json")
def resource_doc_topics() -> str:
    return json.dumps(list_doc_topics(), indent=2)


@mcp.resource("houdini://skills/{skill_name}", mime_type="text/markdown")
def resource_skill(skill_name: str) -> str:
    safe_name = os.path.basename(skill_name)
    skill_path = os.path.join(script_dir, "skills", safe_name, "SKILL.md")
    if not os.path.isfile(skill_path):
        raise ValueError(f"Skill not found: {safe_name}")
    with open(skill_path, "r", encoding="utf-8") as handle:
        return handle.read()


@mcp.resource("houdini://events/recent", mime_type="application/json")
def resource_recent_events() -> str:
    return json.dumps(_send_houdini("get_recent_live_events", {"limit": 50}), indent=2)


@mcp.resource("houdini://protection/manifests", mime_type="application/json")
def resource_protection_manifests() -> str:
    resp = _send_houdini("get_session_capabilities")
    if resp.get("status") != "success":
        return json.dumps({"manifests": [], "error": resp.get("error")}, indent=2)
    return json.dumps({"session": resp["result"].get("extension_version"), "note": "Use verify_scene_invariants or protect_scene_prims for manifest inspection."}, indent=2)


@mcp.resource("houdini://recipes/catalog", mime_type="application/json")
def resource_recipes_catalog() -> str:
    return json.dumps(_local_search_recipes("", limit=50), indent=2)


# -------------------------------------------------------------------
# MCP Prompts (reusable production workflow templates)
# -------------------------------------------------------------------

@mcp.prompt(name="procedural_build", description="Plan, patch, validate, and visually review a Houdini SOP network.")
def prompt_procedural_build(goal: str, scope_path: str = "/obj/asset") -> str:
    return (
        f"Build in Houdini scope `{scope_path}`: {goal}\n"
        "1. Call `get_session_capabilities`, `get_hardware_profile`, and `inspect_network(path=scope_path, output_format='compact_text')`.\n"
        "2. Check reusable recipes first via `search_recipes_and_hdas`, then `list_node_types` and `search_houdini_docs`.\n"
        "3. Call `get_graph_revision` and submit a single `apply_graph_patch` (use `allow_nested=True` for subnets).\n"
        "4. Author VEX/OpenCL via `author_node_code(..., auto_create_ch_parms=True, verify=True)`.\n"
        "5. Queue `validate_node` and `capture_viewport_screenshot` via `start_houdini_job` / `get_job_result`.\n"
        "6. Inspect `profile_network` if heavy, then report revision, validation verdict, and image findings."
    )


@mcp.prompt(name="vex_opencl_kernel", description="Author and verify a high-performance VEX wrangle or OpenCL GPU SOP.")
def prompt_vex_opencl_kernel(spec: str, parent_path: str = "/obj/geo1", target: str = "vex") -> str:
    return (
        f"Author a `{target}` kernel in `{parent_path}`: {spec}\n"
        "1. Check `search_houdini_docs(query=..., domain='vex'|'opencl')`.\n"
        "2. Use `author_node_code` with `node_type='opencl'` or `'attribwrangle'` and `verify=True`.\n"
        "3. Review structured `diagnostics` and `attribute_diff`; iterate with `search_replace` until error_count=0.\n"
        "4. Benchmark with `profile_network` and validate with `validate_node(no_invalid_numbers=True)`."
    )


@mcp.prompt(name="solaris_lookdev", description="Inspect a Solaris stage, tune MaterialX shaders, and preview with Karma XPU.")
def prompt_solaris_lookdev(lop_path: str, look_goal: str) -> str:
    return (
        f"Lookdev `{lop_path}`: {look_goal}\n"
        "1. Call `inspect_solaris_stage(lop_path)`, `inspect_usd_composition(lop_path)`, and `get_hardware_profile`.\n"
        "2. Batch-edit shaders with `set_material_parameters` and named ports with `connect_vop_named`.\n"
        "3. Preview with `render_solaris_preview(lop_path=lop_path, engine='auto', queued=True)`.\n"
        "4. Diff before/after with `compare_renders` and report SSIM/PSNR alongside visual observations."
    )


@mcp.prompt(name="hda_release", description="Package, expose parameters, version, and verify an HDA.")
def prompt_hda_release(subnet_path: str, type_name: str, library_path: str) -> str:
    return (
        f"Release HDA `{type_name}` from `{subnet_path}` to `{library_path}`:\n"
        "1. Run `audit_scene(scope_path=subnet_path)` and `trace_dependencies(subnet_path)`.\n"
        "2. Call `create_hda_from_subnet` with the versioned `type_name` and new `.hda` path.\n"
        "3. Promote artist controls with `configure_hda_interface(..., bind_children=True)`.\n"
        "4. Run `verify_hda_portability(path=...)` on the live Houdini GUI session.\n"
        "5. Run `sweep_variants` with `build_contact_sheet=True` across boundary seeds (in-process, parameters restored afterwards)."
    )


@mcp.prompt(name="reality_metrology_audit", description="Audit a Solaris USD stage against calibrated photography without unauthorized edits.")
def prompt_reality_metrology_audit(lop_path: str, photo_root: str) -> str:
    return (
        f"Audit Solaris stage `{lop_path}` against `{photo_root}`:\n"
        "1. Inventory references with `inventory_reference_images` (preserve temporal quarantine/context_only gates).\n"
        "2. Extract stage coverage with `extract_composed_stage` and verify protected locks with `verify_scene_invariants`.\n"
        "3. Match/solve cameras via `match_reference_cameras` or `solve_reference_camera` (held-out RMS < 4px).\n"
        "4. Render synchronized EXR AOVs via `render_inspection_passes`, attribute defects with `pick_viewport_pixel`.\n"
        "5. Emit causal findings with `classify_discrepancies` and `generate_inspection_report` (keep automatic_approval=false)."
    )


@mcp.prompt(name="simulation_guardrail", description="Run strided temporal blowup checks and motion-strip visual verification on a simulation.")
def prompt_simulation_guardrail(node_path: str, start_frame: int = 1, end_frame: int = 48) -> str:
    return (
        f"Validate simulation `{node_path}` frames {start_frame}..{end_frame}:\n"
        "1. Run `validate_simulation(node_path=node_path, start_frame=start_frame, end_frame=end_frame, stride=8, abort_on_blowup=True)`.\n"
        "2. If it fails early, apply solver_hints before caching.\n"
        "3. Render a labeled `render_temporal_strip` and verify frozen_simulation_detected is false."
    )


@mcp.prompt(name="copernicus_pbr_lookdev", description="Inspect and PBR-validate Copernicus GPU texture layers.")
def prompt_copernicus_pbr_lookdev(cop_net_path: str) -> str:
    return (
        f"Audit Copernicus network `{cop_net_path}`:\n"
        "1. Call `inspect_copernicus_network(cop_net_path)`.\n"
        "2. Run `validate_copernicus_layer` on Albedo (`albedo`), Normal (`normal_tangent`), and Roughness (`roughness`).\n"
        "3. Fix any energy-range, negative-Z normal, NaN, or constant flat-buffer violations."
    )


# -------------------------------------------------------------------
# Toolset Registry Catalog & Tool Mode Management
# -------------------------------------------------------------------

_TOOLSET_ASSIGNMENTS: List[tuple[str, str, str, bool, bool]] = [
    # (tool_name, toolset, access_mode, destructive, idempotent)
    ("get_session_capabilities", "session", "read", False, True),
    ("get_hardware_profile", "session", "read", False, True),
    ("list_sessions", "session", "read", False, True),
    ("select_session", "session", "write", False, True),
    ("sweep_variants", "session", "execute", False, False),
    ("get_scene_info", "inspect", "read", False, True),
    ("get_current_context", "inspect", "read", False, True),
    ("get_selection", "inspect", "read", False, True),
    ("get_node", "inspect", "read", False, True),
    ("get_network", "inspect", "read", False, True),
    ("inspect_network", "inspect", "read", False, True),
    ("inspect_nodes", "inspect", "read", False, True),
    ("trace_dependencies", "inspect", "read", False, True),
    ("audit_scene", "inspect", "read", False, True),
    ("list_node_types", "inspect", "read", False, True),
    ("get_node_type_schema", "inspect", "read", False, True),
    ("list_parameters", "inspect", "read", False, True),
    ("list_hdas", "inspect", "read", False, True),
    ("search_houdini_docs", "inspect", "read", False, True),
    ("get_graph_revision", "graph", "read", False, True),
    ("apply_graph_patch", "graph", "write", False, True),
    ("get_patch_status", "graph", "read", False, True),
    ("create_node", "graph", "write", False, False),
    ("modify_node", "graph", "write", False, False),
    ("delete_node", "graph", "write", True, False),
    ("set_parameters", "graph", "write", False, False),
    ("connect_nodes", "graph", "write", False, True),
    ("layout_children", "graph", "write", False, True),
    ("layout_graph", "graph", "write", False, True),
    ("set_flags", "graph", "write", False, True),
    ("set_material", "graph", "write", False, False),
    # v3.0 Pillar 2: coedit
    ("subscribe_live_events", "coedit", "write", False, True),
    ("poll_live_events", "coedit", "read", False, True),
    ("export_subgraph_delta", "coedit", "read", False, True),
    ("fork_and_benchmark_subgraph", "coedit", "execute", False, True),
    ("merge_subgraph_delta", "coedit", "write", False, True),
    ("author_node_code", "code", "write", False, False),
    ("inspect_hda", "hda", "read", False, True),
    ("create_hda_from_subnet", "hda", "write", False, False),
    ("configure_hda_interface", "hda", "write", False, False),
    ("update_hda_definition", "hda", "write", False, False),
    ("verify_hda_portability", "hda", "read", False, True),
    ("inspect_solaris_stage", "solaris", "read", False, True),
    ("inspect_usd_composition", "solaris", "read", False, True),
    ("author_usd_overlay_layer", "solaris", "write", False, False),
    ("inspect_material_network", "solaris", "read", False, True),
    ("set_material_parameters", "solaris", "write", False, False),
    ("connect_vop_named", "solaris", "write", False, True),
    ("render_solaris_preview", "solaris", "execute", False, True),
    # v3.0 Pillar 3: metrology & CV
    ("inventory_reference_images", "metrology", "read", False, True),
    ("extract_video_frames", "metrology", "execute", False, False),
    ("segment_reference_images", "metrology", "read", False, True),
    ("recognize_architectural_text", "metrology", "read", False, True),
    ("extract_composed_stage", "metrology", "read", False, True),
    ("index_scene_cameras", "metrology", "read", False, True),
    ("match_reference_cameras", "metrology", "read", False, True),
    ("generate_camera_candidates", "metrology", "read", False, True),
    ("solve_reference_camera", "metrology", "execute", False, True),
    ("render_inspection_passes", "metrology", "execute", False, True),
    ("pick_viewport_pixel", "metrology", "read", False, True),
    ("reconstruct_reference_cloud", "metrology", "execute", False, True),
    ("register_point_cloud", "metrology", "execute", False, True),
    ("compare_scene_geometry", "metrology", "read", False, True),
    ("protect_scene_prims", "metrology", "write", False, False),
    ("verify_scene_invariants", "metrology", "read", False, True),
    ("inspect_pedestrian_routes", "metrology", "read", False, True),
    ("extract_scene_section", "metrology", "read", False, True),
    ("compare_scene_appearance", "metrology", "read", False, True),
    ("classify_discrepancies", "metrology", "read", False, True),
    ("generate_inspection_report", "metrology", "read", False, True),
    ("validate_revision", "metrology", "write", False, False),
    # v3.0 Pillar 4: copernicus, apex, tops
    ("inspect_copernicus_network", "copernicus", "read", False, True),
    ("validate_copernicus_layer", "copernicus", "read", False, True),
    ("inspect_apex_graph", "apex", "read", False, True),
    ("patch_apex_graph", "apex", "write", False, False),
    ("evaluate_apex_rig_poses", "apex", "execute", False, True),
    ("inspect_top_network", "tops", "read", False, True),
    ("execute_top_network", "tops", "execute", False, False),
    # v3.0 Pillar 5 & 6: temporal & recipes
    ("import_walk_trajectory_camera", "temporal", "write", False, False),
    ("validate_simulation", "temporal", "execute", False, True),
    ("render_temporal_strip", "temporal", "execute", False, True),
    ("index_hda_catalog", "recipes", "execute", False, True),
    ("search_recipes_and_hdas", "recipes", "read", False, True),
    ("save_subgraph_recipe", "recipes", "write", False, False),
    ("apply_subgraph_recipe", "recipes", "write", False, False),
    ("capture_viewport_screenshot", "vision", "execute", False, True),
    ("render_single_view", "vision", "execute", False, True),
    ("render_quad_views", "vision", "execute", False, True),
    ("render_specific_camera", "vision", "execute", False, True),
    ("render_turntable", "vision", "execute", False, True),
    ("compare_renders", "vision", "read", False, True),
    ("render_contact_sheet", "vision", "read", False, True),
    ("get_cook_diagnostics", "validation", "read", False, True),
    ("get_geometry_summary", "validation", "read", False, True),
    ("validate_node", "validation", "read", False, True),
    ("profile_network", "validation", "execute", False, True),
    ("start_houdini_job", "jobs", "execute", False, False),
    ("get_job_status", "jobs", "read", False, True),
    ("get_job_result", "jobs", "read", False, True),
    ("cancel_job", "jobs", "write", False, True),
    ("list_jobs", "jobs", "read", False, True),
    ("get_operation_status", "jobs", "read", False, True),
    ("navigate_ui", "scene_ui", "write", False, True),
    ("manage_scene", "scene_ui", "write", False, False),
    ("execute_houdini_code", "escape", "execute", True, False),
    ("opus_get_model_names", "opus", "read", False, True),
    ("opus_get_model_params_schema", "opus", "read", False, True),
    ("opus_create_model", "opus", "execute", False, False),
    ("opus_variate_model", "opus", "execute", False, False),
    ("opus_check_job_status", "opus", "read", False, True),
    ("opus_import_model_url", "opus", "execute", False, False),
    ("list_toolsets", "session", "read", False, True),
    ("describe_tools", "session", "read", False, True),
    ("call_toolset_tool", "session", "execute", False, False),
]

for _name, _ts, _mode, _destr, _idem in _TOOLSET_ASSIGNMENTS:
    TOOLSET_REGISTRY.register(_name, _ts, _mode, destructive=_destr, idempotent=_idem)

_OPUS_TOOL_NAMES = frozenset({
    "opus_get_model_names",
    "opus_get_model_params_schema",
    "opus_create_model",
    "opus_variate_model",
    "opus_check_job_status",
    "opus_import_model_url",
})

_COMPACT_TOOL_NAMES = frozenset({
    "get_session_capabilities",
    "get_hardware_profile",
    "list_sessions",
    "select_session",
    "inspect_network",
    "trace_dependencies",
    "search_houdini_docs",
    "search_recipes_and_hdas",
    "list_node_types",
    "get_node_type_schema",
    "apply_graph_patch",
    "get_graph_revision",
    "author_node_code",
    "validate_node",
    "profile_network",
    "capture_viewport_screenshot",
    "render_solaris_preview",
    "compare_renders",
    "sweep_variants",
    "start_houdini_job",
    "get_job_status",
    "get_job_result",
    "cancel_job",
    "execute_houdini_code",
    "list_toolsets",
    "describe_tools",
    "call_toolset_tool",
})

_TOOL_SEARCH_META_NAMES = frozenset({
    "list_toolsets",
    "describe_tools",
    "call_toolset_tool",
    "get_session_capabilities",
})

# Snapshot every registered tool object before applying mode filters so
# tool_search / call_toolset_tool can still dispatch to any tool.
_ALL_TOOL_OBJECTS: Dict[str, Any] = {
    t.name: t for t in mcp._tool_manager.list_tools()
}


def apply_tool_mode(mode: str = "full", *, enable_opus: Optional[bool] = None) -> List[str]:
    """Filter exposed FastMCP tools according to ``full``, ``compact``, or ``tool_search``."""
    global _TOOL_MODE
    chosen = (mode or "full").strip().lower()
    if chosen not in {"full", "compact", "tool_search"}:
        raise ValueError(f"Unsupported tool mode: {mode}. Use full, compact, or tool_search.")
    _TOOL_MODE = chosen
    use_opus = _ENABLE_OPUS if enable_opus is None else bool(enable_opus)

    exposed: Dict[str, Any] = {}
    for name, tool_obj in _ALL_TOOL_OBJECTS.items():
        if name in _OPUS_TOOL_NAMES and not use_opus:
            continue
        if chosen == "tool_search" and name not in _TOOL_SEARCH_META_NAMES:
            continue
        if chosen == "compact" and name not in _COMPACT_TOOL_NAMES:
            continue
        exposed[name] = tool_obj
    mcp._tool_manager._tools = exposed
    return sorted(exposed)


# Apply initial tool filtering based on env vars.
# OPUS tools stay gated off unless credentials or HOUDINILENS_ENABLE_OPUS=1 are set.
apply_tool_mode(_TOOL_MODE, enable_opus=_ENABLE_OPUS)


def build_http_asgi_app(poll_interval_s: float = 2.0):
    """Build a native Streamable HTTP + SSE ASGI router over Starlette with auto-latch watcher."""
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse, StreamingResponse
    from starlette.routing import Route

    @asynccontextmanager
    async def _http_lifespan(_app: Starlette):
        stop_event = asyncio.Event()

        async def _watch_loop():
            prev_sig = None
            while not stop_event.is_set():
                try:
                    prev_sig, _ = await asyncio.to_thread(poll_and_latch_live_sessions, prev_sig)
                except Exception as exc:
                    logger.debug("Live session watcher error: %s", exc)
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=max(0.25, float(poll_interval_s)))
                except asyncio.TimeoutError:
                    continue

        task = asyncio.create_task(_watch_loop())
        try:
            yield
        finally:
            stop_event.set()
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            _reset_connections()

    async def health(_request: Request):
        _, latch_status = await asyncio.to_thread(poll_and_latch_live_sessions)
        host, port, status_port = _active_target()
        return JSONResponse({
            "status": "ok",
            "name": "HoudiniLens",
            "version": "3.2.1",
            "protocol_version": 6,
            "tool_mode": _TOOL_MODE,
            "exposed_tool_count": len(mcp._tool_manager.list_tools()),
            "live_gui_session_count": latch_status["live_gui_session_count"],
            "latched_session": latch_status["latched_session"],
            "active_target": {"host": host, "port": port, "status_port": status_port},
        })

    async def events_sse(_request: Request):
        async def _gen():
            resp = _send_houdini("get_recent_live_events", {"limit": 20})
            yield f"event: live_events\ndata: {json.dumps(resp)}\n\n"
        return StreamingResponse(_gen(), media_type="text/event-stream")

    async def mcp_jsonrpc(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                status_code=400,
            )
        req_id = body.get("id")
        method = str(body.get("method") or "")
        params = dict(body.get("params") or {})

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                    "serverInfo": {"name": "HoudiniLens", "version": "3.2.1"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                tools = await mcp.list_tools()
                result = {"tools": [t.model_dump(mode="json", exclude_none=True) for t in tools]}
            elif method == "tools/call":
                tool_name = str(params.get("name") or "")
                arguments = dict(params.get("arguments") or {})
                try:
                    content = await mcp.call_tool(tool_name, arguments)
                    result = {
                        "content": [c.model_dump(mode="json", exclude_none=True) for c in content],
                        "isError": False,
                    }
                except ToolError as exc:
                    result = {
                        "content": [{"type": "text", "text": str(exc)}],
                        "isError": True,
                    }
            elif method == "resources/list":
                resources = await mcp.list_resources()
                result = {"resources": [r.model_dump(mode="json", exclude_none=True) for r in resources]}
            elif method == "resources/read":
                uri = str(params.get("uri") or "")
                data = await mcp.read_resource(uri)
                if isinstance(data, str):
                    result = {"contents": [{"uri": uri, "text": data}]}
                else:
                    result = {"contents": [{"uri": uri, "text": str(data)}]}
            elif method == "prompts/list":
                prompts = await mcp.list_prompts()
                result = {"prompts": [p.model_dump(mode="json", exclude_none=True) for p in prompts]}
            elif method == "prompts/get":
                pname = str(params.get("name") or "")
                pargs = dict(params.get("arguments") or {})
                prompt_res = await mcp.get_prompt(pname, pargs)
                result = prompt_res.model_dump(mode="json", exclude_none=True)
            else:
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}},
                    status_code=200,
                )
            return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": result})
        except Exception as exc:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(exc)}},
                status_code=200,
            )

    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/events", events_sse, methods=["GET"]),
            Route("/mcp", mcp_jsonrpc, methods=["POST"]),
        ],
        lifespan=_http_lifespan,
    )


def main(argv: Optional[List[str]] = None):
    """Run the MCP server on stdio, SSE, or native Streamable HTTP."""
    import argparse
    parser = argparse.ArgumentParser(description="HoudiniLens v3.2.1 Live-GUI MCP bridge")
    parser.add_argument("--transport", default=os.getenv("HOUDINILENS_TRANSPORT", "stdio"), choices=["stdio", "sse", "streamable-http"])
    parser.add_argument("--http-host", default=os.getenv("HOUDINILENS_HTTP_HOST", "127.0.0.1"))
    parser.add_argument("--http-port", type=int, default=int(os.getenv("HOUDINILENS_HTTP_PORT", "8765")))
    args = parser.parse_args(argv)

    if not _ENABLE_OPUS:
        logger.info("OPUS tools disabled (set HOUDINILENS_ENABLE_OPUS=1 or configure RapidAPI in urls.env to enable).")
    logger.info(
        "HoudiniLens v3.2.1 starting (transport=%s, tool_mode=%s, %d tools exposed, live_gui_only).",
        args.transport,
        _TOOL_MODE,
        len(mcp._tool_manager.list_tools()),
    )
    logger.info(f"Langchain available: {LANGCHAIN_AVAILABLE}")
    if args.transport == "streamable-http":
        import uvicorn
        uvicorn.run(build_http_asgi_app(), host=args.http_host, port=args.http_port)
    elif args.transport == "sse":
        mcp.run(transport="sse")
    else:
        mcp.run()


if __name__ == "__main__":
    main()


