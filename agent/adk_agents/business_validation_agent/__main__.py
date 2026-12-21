"""Run the Business Validation Agent from the command line.

    PYTHONPATH=agent python -m adk_agents.business_validation_agent '{"extracted_fields": {...}, "line_items": [...]}'
    cat invoice.json | PYTHONPATH=agent python -m adk_agents.business_validation_agent

Needs mock-ERP reachable at MOCK_ERP_HOST:MOCK_ERP_PORT.
"""

import sys

from .agent import parse_input
from .runner import validate_invoice_sync


def main() -> None:
    text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else sys.stdin.read()
    print(validate_invoice_sync(parse_input(text)).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
