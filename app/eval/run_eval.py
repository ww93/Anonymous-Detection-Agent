from __future__ import annotations

import json

from app.eval.metrics import evaluate


def main() -> None:
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

