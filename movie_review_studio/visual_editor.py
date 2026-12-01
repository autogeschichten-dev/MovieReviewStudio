"""Project-scoped image research and reuse documentation."""
from pathlib import Path
from shutil import copyfile

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QListWidget, QSpinBox, QVBoxLayout)

from . import editorial
from .media import identity


def open_visual_editor(studio):
    dialog = QDialog(studio)
    dialog.setWindowTitle("Visual Editor")
    dialog.resize(680, 530)
    layout = QVBoxLayout(dialog)
    form = QFormLayout()
    layout.addLayout(form)
    config = studio.visual
    assets = [dict(row) for row in config.get("assets", [])]
    enabled = QCheckBox("Use non-linear footage and narration-matched images")
    enabled.setChecked(config.get("enabled", False))
    form.addRow(enabled)
    coverage = QSpinBox()
    coverage.setRange(19, 21)
    coverage.setValue(config.get("coverage", 20))
    coverage.setSuffix("%")
    form.addRow("Image coverage target", coverage)
    automatic = QCheckBox("Search for images automatically when opening Visual Editor")
    automatic.setChecked(config.get("automatic_research", False))
    form.addRow(automatic)
    rights = {}
    for name in ("movie", "music"):
        field = QComboBox()
        field.addItems(["unknown", "authorized", "documented exception"])
        field.setCurrentText(config.get(f"{name}_rights", "unknown"))
        note = QLineEdit(config.get(f"{name}_note", ""))
        note.setPlaceholderText("Permission, license or exception justification")
        form.addRow(f"{name.title()} rights", field)
        form.addRow("Documentation", note)
        rights[name] = field, note
    form.addRow(QLabel("Strict source and decoded-output cleaning is active."))
    listing = QListWidget()
    layout.addWidget(listing, 1)

    def refresh():
        listing.clear()
        for asset in assets:
            item = f"{asset['description']} · {asset['status']} · {asset.get('license') or 'License not recorded'}"
            listing.addItem(item)
            listing.item(listing.count() - 1).setToolTip(asset.get("url", ""))

    def edit(index, candidate):
        asset = QDialog(dialog)
        asset.setWindowTitle("Image details")
        fields = QFormLayout(asset)
        form_fields = {}
        for key, label in (("description", "What does the image show?"), ("url", "Source URL"),
                           ("license", "License"), ("attribution", "Attribution"), ("note", "Permission / exception documentation")):
            field = QLineEdit(candidate.get(key, ""))
            fields.addRow(label, field)
            form_fields[key] = field
        if candidate.get("license_url"):
            label = QLabel(candidate["license_url"])
            label.setTextInteractionFlags(label.textInteractionFlags() | Qt.TextInteractionFlag.TextSelectableByMouse)
            fields.addRow("Reported license URL", label)
        status = QComboBox()
        status.addItems(["unknown", "authorized", "documented exception"])
        status.setCurrentText(candidate.get("status", "unknown"))
        fields.addRow("Usage status", status)
        motion = QComboBox()
        motion.addItems(editorial.MOTIONS)
        motion.setCurrentText(candidate.get("motion", editorial.MOTIONS[0]))
        fields.addRow("Camera movement", motion)
        section = QComboBox()
        section.addItem("Match to narration by description", "")
        section.addItem("Use the verified timeline range below", "Manual narration match")
        for part in studio.script:
            section.addItem(f"{part.id} · {part.text[:52]}", part.id)
        section.setCurrentIndex(max(0, section.findData(candidate.get("section", ""))))
        fields.addRow("Narration match", section)
        limits = []
        for key, label in (("start", "Movie timeline in (seconds, excluding branding)"),
                           ("end", "Movie timeline out (seconds, excluding branding)")):
            time = QDoubleSpinBox()
            time.setRange(0, 86400)
            time.setDecimals(2)
            time.setValue(candidate.get(key) or 0)
            limits.append(time)
            fields.addRow(label, time)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(asset.accept)
        buttons.rejected.connect(asset.reject)
        fields.addRow(buttons)
        if asset.exec() != QDialog.DialogCode.Accepted:
            return
        row = dict(candidate, **{key: field.text().strip() for key, field in form_fields.items()})
        row.update(status=status.currentText(), section=section.currentData(), motion=motion.currentText())
        first, last = (control.value() for control in limits)
        if first or last or row["section"] == "Manual narration match":
            if last <= first:
                raise ValueError("Set a valid narration time range for a manual match.")
            row.update(start=first, end=last)
        else:
            row.update(start=None, end=None)
        if not row["description"]:
            raise ValueError("Describe the image so it can be matched to narration.")
        if row["status"] in editorial.APPROVED and not row["note"]:
            raise ValueError("Record the basis for approving this image.")
        if index < 0:
            assets.append(row)
        else:
            assets[index] = row
        refresh()

    def import_image(replace=False):
        index = listing.currentRow() if replace else -1
        if replace and index < 0:
            raise ValueError("Select an image to replace.")
        path, _ = QFileDialog.getOpenFileName(dialog, "Import photograph", "", "Image (*.jpg *.jpeg *.png *.webp)")
        if not path:
            return
        source = Path(path)
        signature = editorial.image_signature(source)
        cached = studio.cache / f"editorial-{identity(source)}{source.suffix.lower()}"
        if not cached.is_file():
            copyfile(source, cached)
        edit(index, dict(path=str(cached), signature=signature, description=source.stem, status="unknown"))

    def research(use_title=False):
        title = studio.film_card.get("title") or studio.title.text()
        query = title.strip()
        if not use_title:
            query, ok = QInputDialog.getText(dialog, "Online image research", "Film, person, place or narration topic", text=title)
            if not ok:
                return
        if not query.strip():
            return

        def pick(results):
            if not dialog.isVisible():
                return
            if not results:
                raise ValueError("Wikimedia Commons returned no image results. Try a person, location or historical topic.")
            labels = [f"{row['description']} · {row['license'] or 'Rights unknown'}" for row in results]
            choice, accepted = QInputDialog.getItem(dialog, "Wikimedia Commons", "Choose an image to review", labels, editable=False)
            if accepted:
                row = results[labels.index(choice)]
                studio.background("Downloading the selected Commons image…",
                                  lambda _: editorial.download(studio.cache, row),
                                  lambda data: edit(-1, data) if dialog.isVisible() else None)

        studio.background("Researching images on Wikimedia Commons…", lambda _: editorial.commons(studio.cache, query), pick,
                          on_error=lambda message: studio.error(f"Online image research failed. You can import images locally. {message}"))

    actions = QHBoxLayout()
    for text, callback in (("Research online", research), ("Import image", import_image),
                           ("Edit image", lambda: edit(listing.currentRow(), assets[listing.currentRow()]) if listing.currentRow() >= 0 else None),
                           ("Replace", lambda: import_image(True)),
                           ("Remove", lambda: (assets.pop(listing.currentRow()), refresh()) if listing.currentRow() >= 0 else None)):
        actions.addWidget(studio.button(text, callback))
    layout.addLayout(actions)
    refresh()
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    if automatic.isChecked():
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, dialog, lambda: research(use_title=True))
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return
    result = dict(enabled=enabled.isChecked(), coverage=coverage.value(), assets=assets,
                  automatic_research=automatic.isChecked())
    for name, (status, note) in rights.items():
        result[f"{name}_rights"] = status.currentText()
        result[f"{name}_note"] = note.text().strip()
        if status.currentText() in editorial.APPROVED and not note.text().strip():
            raise ValueError(f"Document the approval basis for the {name}.")
    if result["enabled"] and result["movie_rights"] not in editorial.APPROVED:
        raise ValueError("Record movie permission or a documented exception before enabling this mode.")
    studio.record_edit()
    studio.visual = result
    studio.regenerate_visual(record=False)
