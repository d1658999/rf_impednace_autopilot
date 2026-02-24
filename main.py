from __future__ import annotations


def main() -> None:
    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError as exc:  # pragma: no cover - runtime environment dependent
        print(f"PyQt6 is required to run the UI: {exc}")
        return

    from app.main_window import MainWindow

    app = QApplication([])
    window = MainWindow()
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
