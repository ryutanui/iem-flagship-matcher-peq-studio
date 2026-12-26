"""IEM Flagship Matcher & PEQ Studio — entry point.

Run on macOS (Apple Silicon) with:
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python main.py
"""
import sys

from PySide6.QtWidgets import QApplication

from ui_main import APP_NAME, THEME, MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("Ronny Ryutanui")
    app.setStyleSheet(THEME)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
