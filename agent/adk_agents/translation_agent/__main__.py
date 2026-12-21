"""Run the Translation Agent from the command line.

    PYTHONPATH=agent python -m adk_agents.translation_agent "Factura n.º 2024-001 ..."
    echo "raw text" | PYTHONPATH=agent python -m adk_agents.translation_agent
"""

import sys

from .runner import translate_text_sync


def main() -> None:
    text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else sys.stdin.read()
    print(translate_text_sync(text).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
