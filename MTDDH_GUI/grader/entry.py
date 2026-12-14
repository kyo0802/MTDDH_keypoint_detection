"""Entry point: --worker runs the prediction subprocess, otherwise the GUI."""
import sys


def run():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        from .worker import main as worker_main
        sys.exit(worker_main(sys.argv[2:]))
    from .app import main as gui_main
    gui_main(sys.argv[1:])
