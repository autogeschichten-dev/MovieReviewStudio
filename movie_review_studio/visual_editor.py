"""Project-scoped image research and reuse documentation."""
from pathlib import Path
from shutil import copyfile

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QSpinBox, QVBoxLayout)

from . import editorial, image_providers, image_research, narration
from .ai_settings import settings as ai_settings
from .media import identity


def open_visual_editor(studio, *, research_now=False):
    dialog = QDialog(studio)
    dialog.setWindowTitle("Visual Editor")
    dialog.resize(680, 530)
    layout = QVBoxLayout(dialog)
    form = QFormLayout()
    layout.addLayout(form)
    config = studio.visual
    assets = [dict(row) for row in config.get("assets", [])]
    film = studio.film_card.copy()
    image_narration = config.get("image_narration", {}).copy()
    identity_label = QLabel(" · ".join(film[key] for key in ("title", "original_title", "year", "imdb_id", "tmdb_id")
                                       if film.get(key)) or "Confirm the film in Film Information Manager.")
    identity_label.setTextFormat(Qt.TextFormat.PlainText)
    identity_label.setWordWrap(True)
    form.addRow("Film identity", identity_label)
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
    listing.setIconSize(QSize(94, 54))
    layout.addWidget(listing, 1)

    def refresh():
        listing.clear()
        for asset in assets:
            item = f"{asset['description']} · {asset['status']} · {asset.get('license') or 'License not recorded'}"
            if not image_research.asset_eligible(asset, film):
                item += " · Different film identity"
            row = QListWidgetItem(item)
            if asset.get("path"):
                row.setIcon(QIcon(asset["path"]))
            row.setToolTip(asset.get("url", ""))
            listing.addItem(row)

    def edit(index, candidate):
        asset = QDialog(dialog)
        asset.setWindowTitle("Image details")
        fields = QFormLayout(asset)
        if candidate.get("path"):
            preview = QLabel()
            preview.setPixmap(QPixmap(candidate["path"]).scaled(
                240, 144, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            fields.addRow(preview)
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

    def load_narration(import_text=False):
        if not studio.voice_recording or not studio.voice_sync_valid():
            raise ValueError("Merge & Synchronize the narration before adding image timing.")
        recording = studio.voice_recording
        captions = studio.voice_captions
        if import_text:
            path, _ = QFileDialog.getOpenFileName(dialog, "Import timed narration text", "",
                                                  "Timed narration (*.srt *.vtt)")
            if not path:
                return
            captions = Path(path)
        parts = tuple(part for part in studio.voice_parts if part)

        def ready(cues):
            if not cues:
                raise ValueError("Narration timing is unavailable. Import timed SRT or VTT narration text.")
            image_narration.update(recording=str(recording.path), cues=cues)
            narration_status.setText(f"{len(cues)} timed narration cues")

        studio.background("Finding narration timing…",
                          lambda progress: narration.transcript(recording, parts, captions, studio.cache, progress),
                          ready)

    cues = studio.image_cues()
    narration_status = QLabel(f"{len(cues)} timed narration cues" if cues else "Add speech timing for researched images.")
    form.addRow(narration_status)
    narration_row = QHBoxLayout()
    narration_row.addWidget(studio.button("Transcribe narration", load_narration))
    narration_row.addWidget(studio.button("Import timed narration text…", lambda: load_narration(True)))
    form.addRow(narration_row)

    activity = QLabel()
    activity.setWordWrap(True)
    activity.setTextFormat(Qt.TextFormat.PlainText)
    form.addRow(activity)
    studio.statusBar().messageChanged.connect(activity.setText)

    def download_result(row):
        studio.background(f"Downloading image from {row['provider']}…",
                          lambda progress: image_providers.download(studio.cache, row, progress),
                          lambda data: edit(-1, data) if dialog.isVisible() else None)

    def review(results):
        rows, status = results
        if not dialog.isVisible():
            return
        chooser = QDialog(dialog)
        chooser.setWindowTitle("Online image results")
        chooser.resize(720, 520)
        box = QVBoxLayout(chooser)
        summary = QLabel("\n".join(f"{name} · {value}" for name, value in status.items()))
        summary.setTextFormat(Qt.TextFormat.PlainText)
        summary.setWordWrap(True)
        box.addWidget(summary)
        candidates = QListWidget()
        candidates.setIconSize(QSize(94, 54))
        box.addWidget(candidates, 1)
        details = QLabel()
        details.setTextFormat(Qt.TextFormat.PlainText)
        details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        details.setWordWrap(True)
        box.addWidget(details)
        thumbnail = QLabel()
        box.addWidget(thumbnail)
        feedback = QLabel()
        feedback.setTextFormat(Qt.TextFormat.PlainText)
        box.addWidget(feedback)
        studio.statusBar().messageChanged.connect(feedback.setText)
        for row in rows:
            candidates.addItem(f"{row['description']} · {row['provider']}")

        def selected():
            index = candidates.currentRow()
            if index < 0:
                return
            row = rows[index]
            details.setText(f"{row['url']}\n{row.get('license') or 'Rights unknown'} · Awaiting approval"
                            + (f"\n{row['attribution']}" if row.get("attribution") else ""))
            thumbnail.clear()

        def load_thumbnail():
            index = candidates.currentRow()
            if index < 0:
                return

            def display(path):
                if chooser.isVisible():
                    candidates.item(index).setIcon(QIcon(str(path)))
                    if candidates.currentRow() == index:
                        thumbnail.setPixmap(QPixmap(str(path)))

            studio.background("Loading image thumbnail…",
                              lambda progress: image_providers.image_path(
                                  studio.cache, rows[index], thumbnail=True, progress=progress), display)

        candidates.currentRowChanged.connect(selected)
        candidates.setCurrentRow(0)
        controls = QHBoxLayout()
        preview_button = studio.button("Load thumbnail", load_thumbnail)
        approve_button = studio.button("Download and review rights", chooser.accept)
        for control in (preview_button, approve_button):
            control.setEnabled(bool(rows))
            controls.addWidget(control)
        controls.addWidget(studio.button("Close", chooser.reject))
        box.addLayout(controls)
        if chooser.exec() == QDialog.DialogCode.Accepted and candidates.currentRow() >= 0:
            download_result(rows[candidates.currentRow()])

    def research(missing_only=False):
        spoken = image_narration.get("cues") or cues
        image_research.queries(film, spoken)
        key = ai_settings().value("production/tmdb_key", "", str).strip()
        studio.background("Researching images online…", lambda progress: image_providers.discovery(
            studio.cache, film, spoken, assets, key, progress, missing_only=missing_only), review)

    def test_connections():
        key = ai_settings().value("production/tmdb_key", "", str).strip()
        studio.background("Testing live image providers…", lambda progress: image_providers.connections(key, progress),
                          lambda status: review(([], status)))

    def add_official():
        page, accepted = QInputDialog.getText(dialog, "Official publicity", "Official press or rights-holder page URL")
        if not accepted:
            return
        url, accepted = QInputDialog.getText(dialog, "Official publicity", "Direct image URL from that resource")
        if not accepted:
            return
        description, accepted = QInputDialog.getText(dialog, "Official publicity", "What does this image show?")
        if accepted and description.strip():
            download_result(image_providers.official(film, page.strip(), url.strip(), description.strip()))

    research_actions = QHBoxLayout()
    for text, callback in (("Research online", research), ("Test provider connections", test_connections),
                           ("Add official publicity URL…", add_official)):
        research_actions.addWidget(studio.button(text, callback))
    layout.addLayout(research_actions)

    actions = QHBoxLayout()
    for text, callback in (("Import image", import_image),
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
    if research_now or automatic.isChecked() and image_research.identity_key(film):
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, dialog, lambda: studio.perform(lambda: research(missing_only=not research_now)))
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return
    result = dict(enabled=enabled.isChecked(), coverage=coverage.value(), assets=assets,
                  automatic_research=automatic.isChecked(), image_narration=image_narration)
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
