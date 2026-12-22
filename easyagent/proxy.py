"""Proxy CLI: python -m easyagent.proxy --port 8000 --upstream <url>."""

import argparse
import os

from easyagent.adapter.proxy import run_proxy


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="easy-agent-trl OpenAI-compatible recording proxy")
    parser.add_argument("--host", default=os.environ.get("PROXY_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PROXY_PORT", "8000")))
    parser.add_argument(
        "--upstream",
        default=os.environ.get("PROXY_UPSTREAM", None),
        help="upstream OpenAI-compatible base URL",
    )
    args = parser.parse_args()

    upstream = args.upstream
    if not upstream:
        # default without leaking the URL into docs: instruct the user
        parser.error("--upstream or PROXY_UPSTREAM required (e.g. http://localhost:11434/v1)")
    run_proxy(host=args.host, port=args.port, upstream=upstream)


if __name__ == "__main__":
    main()
