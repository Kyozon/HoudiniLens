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
from houdinilens_sessions import SessionRegistry
from houdinilens_workers import HythonWorkerPool
from houdinilens_docs import list_doc_topics, search_houdini_docs as _local_search_docs
from houdinilens_vision import (
    compare_images as _local_compare_images,
    compose_contact_sheet as _local_contact_sheet,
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


# Global Houdini connection, session routing, and warm worker pool singletons.
_houdini_connection: HoudiniConnection = None
_job_status_connection: HoudiniConnection = None
_session_registry: SessionRegistry = SessionRegistry()
_selected_session: Optional[Dict[str, Any]] = None
_worker_pool: Optional[HythonWorkerPool] = None


def _get_worker_pool() -> HythonWorkerPool:
    global _worker_pool
    if _worker_pool is None:
        _worker_pool = HythonWorkerPool(registry=_session_registry)
    return _worker_pool


def _reset_connections() -> None:
    global _houdini_connection, _job_status_connection
    if _houdini_connection is not None:
        _houdini_connection.disconnect()
        _houdini_connection = None
    if _job_status_connection is not None:
        _job_status_connection.disconnect()
        _job_status_connection = None


def _active_target() -> tuple[str, int, int]:
    if _selected_session is not None:
        host = str(_selected_session.get("host") or "localhost")
        port = int(_selected_session.get("port") or 9877)
        status_port = int(_selected_session.get("status_port") or (port + 1))
        return host, port, status_port
    if os.getenv("HOUDINILENS_PORT"):
        port = int(os.getenv("HOUDINILENS_PORT", "9877"))
        return os.getenv("HOUDINILENS_HOST", "localhost"), port, port + 1
    try:
        resolved = _session_registry.resolve_session(default_host="localhost", default_port=9877)
        host = str(resolved.get("host") or "localhost")
        port = int(resolved.get("port") or 9877)
        status_port = int(resolved.get("status_port") or (port + 1))
        return host, port, status_port
    except Exception:
        return "localhost", 9877, 9878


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
        raise ConnectionError(f"Could not connect to Houdini on {host}:{target_port}. Is the plugin running?")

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
    "session": "Session capabilities, hardware profile, multi-session routing, and warm hython worker pool.",
    "inspect": "Token-efficient tiered inspection, dependency tracing, scene audits, and local docs search.",
    "graph": "Transactional graph patch kernel v2, legacy node edits, layout, flags, and undoable recovery.",
    "code": "First-class VEX, OpenCL GPU, Python SOP, and APEX code authoring with line diagnostics.",
    "hda": "Digital Asset inspection, packaging, parameter promotion, versioning, and portability audits.",
    "solaris": "Solaris LOP USD stage inspection, MaterialX parameter/port edits, and Karma XPU previews.",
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
        "HoudiniLens v2.0 Dual-Engine MCP for SideFX Houdini. "
        "Read get_session_capabilities and get_hardware_profile first, then inspect_network(detail='summary'|'standard', output_format='compact_text') "
        "or trace_dependencies before editing. Discover node types/docs with list_node_types, get_node_type_schema, and search_houdini_docs. "
        "Use apply_graph_patch (supports nested subnets, expressions, ramps, multiparms, named ports, delete, colors, boxes, notes) "
        "with expected_revision and idempotency_key. Use author_node_code for VEX/OpenCL/Python/APEX. "
        "Offload heavy sweeps and clean-room tests to sweep_variants / run_in_worker on warm hython workers. "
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
    logger.info("HoudiniLens v2.0 MCP bridge starting up (stdio, mode=%s).", _TOOL_MODE)
    yield {}
    logger.info("HoudiniLens MCP bridge shutting down.")
    _reset_connections()
    global _worker_pool
    if _worker_pool is not None:
        _worker_pool.shutdown()
        _worker_pool = None
    logger.info("Connection to Houdini and worker pool closed.")


mcp.lifespan = server_lifespan

def _send_houdini(
    cmd_type: str,
    params: Dict[str, Any] = None,
    *,
    status_channel: bool = False,
    timeout: float = None,
) -> dict:
    """Forward a typed command and preserve one structured result/error contract."""
    try:
        conn = get_job_status_connection() if status_channel else get_houdini_connection()
        if timeout is not None:
            response = conn.send_command(cmd_type, params or {}, timeout=timeout)
        else:
            response = conn.send_command(cmd_type, params or {})
        return normalize_response(response, origin=f"houdini.{cmd_type}")
    except ConnectionError as e:
        return failure(
            "connection_failed",
            str(e),
            origin="mcp.bridge.connection",
            retryable=True,
            suggestion="Start HoudiniLens in Houdini and confirm HOUDINILENS_PORT matches the plugin port.",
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
# HoudiniLens v2.0 Tools: Hardware, Sessions & Warm Worker Pool
# -------------------------------------------------------------------

@mcp.tool()
def get_hardware_profile(ctx: Context, refresh: bool = False) -> dict:
    """Detect host CPU, RAM, GPUs, Houdini binaries, and recommended worker/Karma XPU budgets."""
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
    """List registered Houdini GUI and headless hython sessions ordered by priority."""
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
def select_session(ctx: Context, session_id: str = None) -> dict:
    """Route subsequent MCP calls to a specific live Houdini session (or reset to default if omitted)."""
    global _selected_session
    try:
        if not session_id:
            _selected_session = None
            _reset_connections()
            host, port, status_port = _active_target()
            return success({"mode": "default_auto", "host": host, "port": port, "status_port": status_port})
        resolved = _session_registry.resolve_session(session_id=session_id)
        _selected_session = resolved
        _reset_connections()
        return success({"mode": "pinned", "session": resolved})
    except Exception as exc:
        return failure("session_select_failed", str(exc), origin="mcp.sessions")


@mcp.tool()
def manage_worker_pool(
    ctx: Context,
    action: str = "status",
    target_count: int = None,
) -> dict:
    """Inspect, scale, or shut down the warm background hython worker pool."""
    act = str(action or "status").strip().lower()
    pool = _get_worker_pool()
    try:
        if act == "status":
            return success(pool.status())
        if act == "scale":
            if target_count is None:
                return failure("invalid_argument", "target_count is required when action='scale'.", origin="mcp.workers")
            return success(pool.scale(target_count))
        if act == "shutdown":
            pool.shutdown()
            return success(pool.status())
        return failure(
            "invalid_argument",
            f"Unsupported action '{action}'. Use status, scale, or shutdown.",
            origin="mcp.workers",
        )
    except Exception as exc:
        return failure("worker_pool_error", str(exc), origin="mcp.workers")


@mcp.tool()
def run_in_worker(
    ctx: Context,
    command: str,
    parameters: Dict[str, Any] = None,
    timeout_s: float = 120.0,
) -> dict:
    """Execute one HoudiniLens command on an idle warm hython worker (offloading the GUI)."""
    try:
        pool = _get_worker_pool()
        return pool.execute_task(command, parameters or {}, timeout=float(timeout_s))
    except Exception as exc:
        return failure("worker_task_failed", str(exc), origin="mcp.workers")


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
    """Run parameter/seed variants concurrently across warm hython workers with optional contact sheet."""
    try:
        pool = _get_worker_pool()
        sweep_res = pool.sweep_variants(
            base_setup or {},
            variants,
            max_concurrency=max_concurrency,
            timeout=float(timeout_s),
        )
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
        return failure("sweep_failed", str(exc), origin="mcp.workers.sweep")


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
def verify_hda_portability(ctx: Context, path: str, use_worker: bool = False) -> dict:
    """Audit an HDA for external path leaks, missing files, lock state, and cook errors."""
    if use_worker:
        return _get_worker_pool().execute_task("audit_hda_portability", {"path": path}, timeout=60.0)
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
) -> dict:
    """Inspect HIP info, save, save incremental _v### versions, load safely, or allocate versioned output dirs."""
    payload: Dict[str, Any] = {"action": action, "ignore_unsaved": ignore_unsaved}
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


# -------------------------------------------------------------------
# MCP Prompts (reusable production workflow templates)
# -------------------------------------------------------------------

@mcp.prompt(name="procedural_build", description="Plan, patch, validate, and visually review a Houdini SOP network.")
def prompt_procedural_build(goal: str, scope_path: str = "/obj/asset") -> str:
    return (
        f"Build in Houdini scope `{scope_path}`: {goal}\n"
        "1. Call `get_session_capabilities`, `get_hardware_profile`, and `inspect_network(path=scope_path, output_format='compact_text')`.\n"
        "2. Discover node types/docs with `list_node_types` and `search_houdini_docs`.\n"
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
        "1. Call `inspect_solaris_stage(lop_path)` and `get_hardware_profile`.\n"
        "2. Batch-edit shaders with `set_material_parameters` and named ports with `connect_vop_named`.\n"
        "3. Preview with `render_solaris_preview(lop_path=lop_path, engine='auto', queued=True)`.\n"
        "4. Diff before/after with `compare_renders` and report SSIM/PSNR alongside visual observations."
    )


@mcp.prompt(name="hda_release", description="Package, expose parameters, version, and clean-room verify an HDA.")
def prompt_hda_release(subnet_path: str, type_name: str, library_path: str) -> str:
    return (
        f"Release HDA `{type_name}` from `{subnet_path}` to `{library_path}`:\n"
        "1. Run `audit_scene(scope_path=subnet_path)` and `trace_dependencies(subnet_path)`.\n"
        "2. Call `create_hda_from_subnet` with the versioned `type_name` and new `.hda` path.\n"
        "3. Promote artist controls with `configure_hda_interface(..., bind_children=True)`.\n"
        "4. Run `verify_hda_portability(..., use_worker=True)` in a clean headless worker.\n"
        "5. Run `sweep_variants` with `build_contact_sheet=True` across boundary seeds."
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
    ("manage_worker_pool", "session", "execute", False, False),
    ("run_in_worker", "session", "execute", False, False),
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
    ("author_node_code", "code", "write", False, False),
    ("inspect_hda", "hda", "read", False, True),
    ("create_hda_from_subnet", "hda", "write", False, False),
    ("configure_hda_interface", "hda", "write", False, False),
    ("update_hda_definition", "hda", "write", False, False),
    ("verify_hda_portability", "hda", "read", False, True),
    ("inspect_solaris_stage", "solaris", "read", False, True),
    ("set_material_parameters", "solaris", "write", False, False),
    ("connect_vop_named", "solaris", "write", False, True),
    ("render_solaris_preview", "solaris", "execute", False, True),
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


def main():
    """Run the MCP server on stdio."""
    if not _ENABLE_OPUS:
        logger.info("OPUS tools disabled (set HOUDINILENS_ENABLE_OPUS=1 or configure RapidAPI in urls.env to enable).")
    logger.info("HoudiniLens v2.0 starting in tool_mode=%s (%d tools exposed).", _TOOL_MODE, len(mcp._tool_manager.list_tools()))
    logger.info(f"Langchain available: {LANGCHAIN_AVAILABLE}")
    mcp.run()


if __name__ == "__main__":
    main()

