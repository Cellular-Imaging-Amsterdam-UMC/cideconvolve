"""Consistent readable Qt colours on XFCE, independent of its host theme."""
from PyQt6.QtGui import QColor, QPalette


def configure_application(app):
    app.setStyle("Fusion")
    palette = QPalette()
    colors = {
        QPalette.ColorRole.Window: "#202225",
        QPalette.ColorRole.WindowText: "#f3f4f6",
        QPalette.ColorRole.Base: "#292c30",
        QPalette.ColorRole.AlternateBase: "#34383e",
        QPalette.ColorRole.Text: "#f3f4f6",
        QPalette.ColorRole.Button: "#34383e",
        QPalette.ColorRole.ButtonText: "#f3f4f6",
        QPalette.ColorRole.Highlight: "#377db6",
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.ToolTipBase: "#34383e",
        QPalette.ColorRole.ToolTipText: "#f3f4f6",
        QPalette.ColorRole.BrightText: "#ff6b6b",
    }
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#92979f"))
    app.setPalette(palette)
