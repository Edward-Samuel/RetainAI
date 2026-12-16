"""Read-only MCP stdio server. Run as python -m apps.crm_mcp."""

import json
import os
import re
import sys
from urllib.parse import quote

import httpx

TOOLS = [
    dict(
        name="customer_profile",
        description="Read one accessible synthetic customer profile.",
        inputSchema={
            "type": "object",
            "properties": {
                "customer_id": {"type": "string", "pattern": "^TEL-[0-9]{4,9}$"}
            },
            "required": ["customer_id"],
            "additionalProperties": False,
        },
        annotations={"readOnlyHint": True},
    ),
    dict(
        name="case_status",
        description="Read case status and earlier case references without messages.",
        inputSchema={
            "type": "object",
            "properties": {"case_id": {"type": "integer", "minimum": 1}},
            "required": ["case_id"],
            "additionalProperties": False,
        },
        annotations={"readOnlyHint": True},
    ),
]


def call(name, args, client):
    if (
        name == "customer_profile"
        and set(args) == {"customer_id"}
        and isinstance(args["customer_id"], str)
        and re.fullmatch(r"TEL-[0-9]{4,9}", args["customer_id"])
    ):
        return (
            client.get("/customers/" + quote(args["customer_id"]))
            .raise_for_status()
            .json()
        )
    if (
        name == "case_status"
        and set(args) == {"case_id"}
        and type(args["case_id"]) == int
        and args["case_id"] > 0
    ):
        data = client.get("/cases/" + str(args["case_id"])).raise_for_status().json()
        return {k: data[k] for k in ["id", "status", "created", "history"]}
    raise ValueError("Unsupported tool or arguments")


def dispatch(request, client):
    if "id" not in request:
        return
    response = {"jsonrpc": "2.0", "id": request["id"]}
    method = request.get("method")
    if method == "initialize":
        preferred = request.get("params", {}).get("protocolVersion")
        result = {
            "protocolVersion": preferred
            if preferred in ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"]
            else "2025-06-18",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "retain-crm", "version": "1.0.0"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        try:
            p = request["params"]
            value = call(p["name"], p["arguments"], client)
            result = {"content": [{"type": "text", "text": json.dumps(value)}]}
        except (ValueError, KeyError, TypeError, httpx.HTTPError):
            result = {
                "isError": True,
                "content": [{"type": "text", "text": "Invalid or inaccessible record"}],
            }
    else:
        return dict(response, error={"code": -32601, "message": "Method not found"})
    return dict(response, result=result)


def main():
    with httpx.Client(
        base_url=os.getenv("RETAIN_API", "http://127.0.0.1:8000"),
        headers={
            "Authorization": "Bearer " + os.getenv("RETAIN_MCP_KEY", "demo-agent")
        },
        timeout=4,
    ) as client:
        for line in sys.stdin:
            try:
                response = dispatch(json.loads(line), client)
            except (ValueError, TypeError, AttributeError):
                response = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid request"},
                }
            if response:
                print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
