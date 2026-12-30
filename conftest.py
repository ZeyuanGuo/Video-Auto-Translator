"""Repository test isolation hooks.

Some CLI tests intentionally reload ``vat.cli.commands`` to prove that help
does not eagerly import the pipeline. Other test modules import Click command
objects during collection. Restore the original module identity after each
test so those command objects cannot silently bypass later monkeypatches and
touch the user's real config/database.
"""

import sys
import vat.cli as cli_package

import pytest


@pytest.fixture(autouse=True)
def restore_cli_commands_module():
    original = sys.modules.get("vat.cli.commands")
    original_attr = getattr(cli_package, "commands", None)
    yield
    if original is None:
        sys.modules.pop("vat.cli.commands", None)
        if hasattr(cli_package, "commands"):
            delattr(cli_package, "commands")
    else:
        sys.modules["vat.cli.commands"] = original
        if original_attr is not None:
            cli_package.commands = original_attr
