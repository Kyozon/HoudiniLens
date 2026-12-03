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


import json
import socket
import logging
import base64
import binascii
import time
import threading
import uuid
from dataclasses import dataclass
from typing import Dict, Any, List
from contextlib import asynccontextmanager
from mcp.server.fastmcp import FastMCP, Context
from mcp.server.fastmcp.utilities.types import Image
from mcp.types import TextContent
import asyncio
from houdinilens_contracts import failure, normalize_response
from houdinilens_tool_models import GraphOperation
from houdinilens_transport import JsonStreamDecoder, encode_frame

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
        "connect_nodes", "layout_children", "layout_graph", "set_flags",
        "execute_code", "set_material", "import_opus_url",
        "render_single_view", "render_quad_view", "render_specific_camera",
        "capture_viewport_screenshot", "start_job", "cancel_job",
        "apply_graph_patch", "create_hda_from_subnet", "export_hda_definition",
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
            # A persistent stream has one response per request. Serialize use
            # of the socket so concurrent MCP calls cannot steal each other's replies.
            with self._lock:
                # Another queued caller may have disconnected after our initial
                # connection check. Reconnect only before sending this request.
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


# A global Houdini connection object
_houdini_connection: HoudiniConnection = None
_job_status_connection: HoudiniConnection = None

def get_houdini_connection() -> HoudiniConnection:
    """Get or create a persistent HoudiniConnection object."""
    global _houdini_connection
    if _houdini_connection is None:
        logger.info("Creating new HoudiniConnection.")
        port = int(os.getenv("HOUDINILENS_PORT", "9877"))
        _houdini_connection = HoudiniConnection(host="localhost", port=port)

    # Always try to connect, returns True if already connected or successful now
    if not _houdini_connection.connect():
         port = _houdini_connection.port
         _houdini_connection = None
         raise ConnectionError(f"Could not connect to Houdini on localhost:{port}. Is the plugin running?")

    return _houdini_connection


def get_job_status_connection() -> HoudiniConnection:
    """Use the side-channel listener so job polling works while Houdini's UI thread is busy."""
    global _job_status_connection
    if _job_status_connection is None:
        main_port = int(os.getenv("HOUDINILENS_PORT", "9877"))
        _job_status_connection = HoudiniConnection(
            host="localhost",
            port=main_port + 1,
        )
    if not _job_status_connection.connect():
        port = _job_status_connection.port
        _job_status_connection = None
        raise ConnectionError(
            f"Could not connect to the HoudiniLens job status channel on localhost:{port}."
        )
    return _job_status_connection


# Now define the MCP server that Claude will talk to over stdio
mcp = FastMCP(
    "HoudiniLens",
    instructions=(
        "Read get_session_capabilities and focused context before editing. "
        "Discover installed node types and parameter names instead of guessing. "
        "For coherent builds, use get_graph_revision then apply_graph_patch with that revision "
        "and a unique idempotency key. Inspect failure state and reconcile unknown outcomes "
        "before retrying. Routine edits do not explicitly cook; queue validate_node through "
        "start_houdini_job after meaningful edits. Inconclusive validation is not a full pass. "
        "Viewport capture queues by default; retrieve native images with get_job_result. "
        "Prefer these typed tools over execute_houdini_code."
    ),
)

@asynccontextmanager
async def server_lifespan(app: FastMCP):
    """Startup/shutdown logic. Called automatically by fastmcp."""
    logger.info("HoudiniLens MCP bridge starting up (stdio).")
    # Attempt to connect right away? Or lazily on first call? Lazy seems safer.
    # try:
    #     get_houdini_connection()
    #     logger.info("Successfully connected to Houdini on startup.")
    # except Exception as e:
    #     logger.warning(f"Could not connect to Houdini on startup: {e}")
    #     logger.warning("Make sure HoudiniLens is running in Houdini on port 9877.")
    yield {} # Context is empty for now
    logger.info("HoudiniLens MCP bridge shutting down.")
    global _houdini_connection
    if _houdini_connection is not None:
        _houdini_connection.disconnect()
        _houdini_connection = None
    global _job_status_connection
    if _job_status_connection is not None:
        _job_status_connection.disconnect()
        _job_status_connection = None
    logger.info("Connection to Houdini closed.")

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
def get_graph_revision(ctx: Context, path: str) -> dict:
    """Fingerprint one network's direct children before a patch. No full-HIP traversal or cook."""
    return _send_houdini("get_graph_revision", {"path": path})


@mcp.tool()
def apply_graph_patch(
    ctx: Context,
    scope_path: str,
    operations: List[GraphOperation],
    expected_revision: str,
    idempotency_key: str,
    dry_run: bool = False,
) -> dict:
    """Apply a scoped, recoverable SOP/OBJ graph change without intermediate explicit cooks.

    Read get_graph_revision first; use its token as expected_revision. Reuse the
    same unique idempotency_key only for the identical request after a lost reply.
    Paths must be direct children of scope_path; new nodes use @alias references.
    No arbitrary Python, external writes, deletion, or HDA definition updates.
    Recovery covers supported graph edits, not external callback side effects.
    After success queue validate_node and a viewport capture through start_houdini_job.
    """
    return _send_houdini("apply_graph_patch", {
        "scope_path": scope_path,
        "operations": [operation.model_dump() for operation in operations],
        "expected_revision": expected_revision,
        "idempotency_key": idempotency_key,
        "dry_run": dry_run,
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


# ... (rest of existing code, main function etc) ...


def main():
    """Run the MCP server on stdio."""
    if not RAPIDAPI_HOST_URL or not RAPIDAPI_HOST or not RAPIDAPI_KEY:
        logger.warning("OPUS tools are disabled because RapidAPI settings are incomplete.")
    else:
        logger.info(f"Using RapidAPI Host URL: {RAPIDAPI_HOST_URL}")
        logger.info(f"Using RapidAPI Host Header: {RAPIDAPI_HOST}")
    logger.info(f"Langchain available: {LANGCHAIN_AVAILABLE}")
    mcp.run()

if __name__ == "__main__":
    main()
