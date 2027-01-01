"""Tiny optional debug logger, matching the original assistant layout."""

import os


def log(message):
    if os.getenv("DEBUG", "False").lower() == "true":
        print(f"    \033[90m{message}\033[0m")
