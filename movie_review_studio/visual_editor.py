"""Project-scoped image research and reuse documentation."""
from pathlib import Path
from shutil import copyfile

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QPlainTextEdit, QListView, QListWidget, QListWidgetItem, QPushButton, QSpinBox, QVBoxLayout,
                               QAbstractItemView)

from . import editorial, image_providers, image_research, commentary
from . import credentials
from .media import identity


class ThumbnailGallery(QListWidget):
    def resizeEvent(self, event):
        super().resizeEvent(event)
        width = self.viewport().width()
        columns = max(4, min(6, width // 160))
        self.setGridSize(QSize(max(85, width // columns - 2), 123))


def open_visual_editor(studio, *, research_now=False):
    dialog = QDialog(studio)
    dialog.setWindowTitle("Visual Editor")
    dialog.resize(680, 530)
    layout = QVBoxLayout(dialog)
    form = QFormLayout()
    layout.addLayout(form)
    config = studio.visual
    rejected_urls = set(config.get("rejected_image_urls", ()))
    assets = [editorial.normalize_rights(row) for row in config.get("assets", [])]
    film = studio.film_card.copy()
    image_narration = config.get("image_narration", {}).copy()
    recording_key = str(getattr(studio.voice_recording, "path", ""))
    if image_narration.get("recording") != recording_key:
        image_narration = {}
    current_cues = studio.image_cues()
    if current_cues and "cues" not in image_narration:
        image_narration = dict(recording=recording_key, cues=current_cues)
    commentary_input = config.get("commentary_input", {}).copy()
    identity_label = QLabel(" · ".join(film[key] for key in ("title", "original_title", "year", "imdb_id", "tmdb_id")
                                       if film.get(key)) or "Confirm the film in Film Information Manager.")
    identity_label.setTextFormat(Qt.TextFormat.PlainText)
    identity_label.setWordWrap(True)
    form.addRow("Film identity", identity_label)
    enabled = QCheckBox("Use non-linear footage and narration-matched images")
    enabled.setChecked(config.get("enabled", False))
    form.addRow(enabled)
    coverage = QSpinBox()
    coverage.setRange(19, 20)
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
    warning = QLabel("Movie rights are unresolved. Private planning is available. Publication export requires documentation.")
    warning.setWordWrap(True)
    movie_rights = rights["movie"][0]
    movie_rights.currentTextChanged.connect(lambda value: warning.setVisible(value not in editorial.APPROVED))
    warning.setVisible(movie_rights.currentText() not in editorial.APPROVED)
    form.addRow(warning)
    listing = QListWidget()
    listing.setIconSize(QSize(94, 54))
    layout.addWidget(listing, 1)

    available = QLabel()
    form.addRow(available)

    def refresh():
        listing.clear()
        signatures = set()
        approved = missing = mismatched = 0
        for asset in assets:
            documented = editorial.approved_image(asset)
            eligible = image_research.asset_eligible(asset, film)
            local = bool(asset.get("path") and Path(asset["path"]).is_file())
            if documented:
                approved += 1
                missing += not local
                mismatched += not eligible
                if local and eligible:
                    signatures.add(asset.get("signature") or asset["path"])
            item = (f"{asset.get('description') or 'Saved image'} · {asset.get('status', 'unknown')} · "
                    f"{asset.get('license') or 'License not recorded'}")
            if not eligible:
                item += " · Different film identity"
            if not local:
                item += " · Local copy missing"
            row = QListWidgetItem(item)
            if asset.get("path"):
                row.setIcon(QIcon(asset["path"]))
            row.setToolTip(asset.get("url", ""))
            listing.addItem(row)
        available.setText(f"{approved} approved records · {len(signatures)} distinct eligible local images"
                          f" · {missing} missing files · {mismatched} film identity mismatches")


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
        row = editorial.normalize_rights(row)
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

    def refresh_narration():
        cues = image_narration.get("cues", ())
        pending = image_narration.get("unmatched", ())
        duration = studio.voice_recording.duration if studio.voice_recording else 0
        covered = sum(row["end"] - row["start"] for row in cues)
        sources = commentary_input.get("names", ())
        narration_status.setText(
            f"{' · '.join(sources) or 'No commentary document'} · {duration:.1f} s narration\n"
            f"{len(cues)} timed entries · {covered:.1f} s covered · {len(pending)} sentences need timing")
        if not cues and not pending:
            timing_preview.setReadOnly(True)
            timing_preview.setPlainText("\n\n".join(commentary_input.get("text", ())))
        else:
            timing_preview.setReadOnly(False)
            timing_preview.setPlainText("\n".join(
                f"{row['start']:.3f} | {row['end']:.3f} | {row['text']}" for row in cues)
                + ("\n" if cues and pending else "")
                + "\n".join(f" |  | {sentence}" for sentence in pending))

    def reset_timing():
        image_narration.clear()
        # An explicit empty cue set invalidates the prior recording transcript.
        if recording_key:
            image_narration.update(recording=recording_key, cues=[])
        refresh_narration()

    def import_commentary():
        paths, _ = QFileDialog.getOpenFileNames(dialog, "Import commentary in narration part order", "",
            "Commentary (*.txt *.docx *.srt *.vtt)")
        if not paths:
            return
        if len(paths) not in (1, 3):
            raise ValueError("Choose one complete commentary or three parts in narration order.")
        if len(paths) == 3:
            numbered = QDialog(dialog)
            numbered.setWindowTitle("Confirm commentary part order")
            fields = QFormLayout(numbered)
            selections = []
            for index in range(3):
                menu = QComboBox()
                menu.addItems(paths)
                menu.setCurrentIndex(index)
                fields.addRow(f"Part {index + 1:02}", menu)
                selections.append(menu)
            confirm = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            confirm.accepted.connect(numbered.accept)
            confirm.rejected.connect(numbered.reject)
            fields.addRow(confirm)
            if numbered.exec() != QDialog.DialogCode.Accepted:
                return
            paths = [menu.currentText() for menu in selections]
            if len(set(paths)) != 3:
                raise ValueError("Choose a different commentary file for each part.")
        sources = [Path(path) for path in paths]
        timed = [path.suffix.lower() in {".srt", ".vtt"} for path in sources]
        if any(timed) and not all(timed):
            raise ValueError("Choose either timed captions or commentary documents for every part.")
        try:
            text = [commentary.read_document(path) for path in sources]
        except Exception as error:
            raise ValueError(f"Could not read commentary: {error}") from error
        if not all(item.strip() for item in text):
            raise ValueError("One of the commentary documents is empty.")
        commentary_input.update(names=[path.name for path in sources], text=text, timed=all(timed))
        reset_timing()

    def paste_commentary():
        text, accepted = QInputDialog.getMultiLineText(dialog, "Paste Commentary Text", "Complete commentary")
        if accepted and text.strip():
            commentary_input.update(names=["Pasted commentary"], text=[text], timed=False)
            reset_timing()

    def load_narration():
        if not studio.voice_recording or not studio.voice_sync_valid():
            raise ValueError("Merge & Synchronize the narration before generating timing.")
        recording = studio.voice_recording
        parts = tuple(part for part in studio.voice_parts if part)
        generate_timing.setEnabled(False)
        import_button.setEnabled(False)
        paste_button.setEnabled(False)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        documents = tuple(commentary_input.get("text", ()))
        timed_input = commentary_input.get("timed")
        captions = studio.voice_captions

        def enable_controls():
            for control in (generate_timing, import_button, paste_button,
                            buttons.button(QDialogButtonBox.StandardButton.Ok)):
                control.setEnabled(True)

        def ready(result):
            cues, unmatched = result
            image_narration.update(recording=str(recording.path), cues=cues, unmatched=unmatched)
            if cues:
                enabled.setChecked(True)
            enable_controls()
            refresh_narration()
            activity.setText("Timing ready. Click OK to apply and automatically place matching approved images."
                             if cues else "No sentences could be aligned. Enter verified times in the preview.")

        def failed(error):
            enable_controls()
            activity.setText(str(error))

        def work(progress):
            return commentary.timing(recording, parts, () if timed_input else documents,
                                     commentary.caption_parts(documents, recording) if timed_input else (),
                                     captions, studio.cache, progress)

        studio.background("Generating local narration timing…", work, ready, on_error=failed)

    narration_status = QLabel()
    narration_status.setTextFormat(Qt.TextFormat.PlainText)
    narration_status.setWordWrap(True)
    form.addRow(narration_status)
    narration_row = QHBoxLayout()
    import_button = studio.button("Import Commentary TXT / DOCX", import_commentary)
    paste_button = studio.button("Paste Commentary Text", paste_commentary)
    narration_row.addWidget(import_button)
    narration_row.addWidget(paste_button)
    generate_timing = studio.button("Generate Narration Timing", load_narration)
    narration_row.addWidget(generate_timing)
    form.addRow(narration_row)
    timing_preview = QPlainTextEdit()
    timing_preview.setMaximumHeight(95)
    timing_preview.setPlaceholderText("Start seconds | End seconds | Commentary. Leave both times blank for untimed text.")
    timing_preview.setToolTip(timing_preview.placeholderText())
    form.addRow(timing_preview)
    refresh_narration()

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
        rows = [row for row in rows if row["download"] not in rejected_urls]
        if not dialog.isVisible():
            return
        chooser = QDialog(dialog)
        chooser.setWindowTitle("Online image results")
        chooser.resize(920, 600)
        box = QVBoxLayout(chooser)
        summary = QLabel("\n".join(f"{name} · {value}" for name, value in status.items()))
        summary.setTextFormat(Qt.TextFormat.PlainText)
        summary.setWordWrap(True)
        box.addWidget(summary)
        candidates = ThumbnailGallery()
        candidates.setIconSize(QSize(150, 85))
        candidates.setViewMode(QListView.ViewMode.IconMode)
        candidates.setResizeMode(QListView.ResizeMode.Adjust)
        candidates.setMovement(QListView.Movement.Static)
        candidates.setGridSize(QSize(166, 123))
        candidates.setWordWrap(True)
        candidates.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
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
            item = QListWidgetItem(f"{row.get('category', 'image')} · {row['provider']}\n{row.get('resolution', 'Resolution unknown')} · {row.get('license') or 'Rights unknown'}")
            item.setToolTip(row["description"])
            candidates.addItem(item)

        def selected():
            index = candidates.currentRow()
            if index < 0:
                return
            row = rows[index]
            details.setText(f"{row['url']}\n{row.get('license') or 'Rights unknown'} · Awaiting approval"
                            + f"\n{row.get('relevance', row.get('subject') or row.get('category', 'Image'))}"
                            + (f"\n{row['attribution']}" if row.get("attribution") else ""))
            thumbnail.clear()

        def load_thumbnails(progress):
            for index, row in enumerate(rows):
                progress(f"Loading thumbnails · {index + 1}/{len(rows)}")
                try:
                    path = image_providers.image_path(studio.cache, row, thumbnail=True)
                except (ValueError, OSError):
                    continue
                progress({"gallery_thumbnail": (index, str(path))})

        def preview_full():
            index = candidates.currentRow()
            if index < 0:
                return

            def display(path):
                if chooser.isVisible():
                    view = QDialog(chooser)
                    view.setWindowTitle("Image preview")
                    layout = QVBoxLayout(view)
                    image = QLabel()
                    image.setPixmap(QPixmap(str(path)).scaled(
                        960, 620, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
                    layout.addWidget(image)
                    view.exec()

            studio.background("Fetching full image preview…",
                              lambda progress: image_providers.image_path(studio.cache, rows[index], progress=progress),
                              display)

        def reject_selected():
            for item in candidates.selectedItems():
                row = candidates.row(item)
                rejected_urls.add(rows[row]["download"])
                item.setHidden(True)

        candidates.currentRowChanged.connect(selected)
        candidates.setCurrentRow(0)
        controls = QHBoxLayout()
        for title, callback in (("Preview full image", preview_full), ("Reject selected", reject_selected),
                                ("Download and review rights", chooser.accept), ("Close", chooser.reject)):
            button = studio.button(title, callback)
            button.setEnabled(bool(rows) or title == "Close")
            controls.addWidget(button)
        cancel = QPushButton("Cancel download")
        cancel.clicked.connect(studio.cancel_operation)
        controls.addWidget(cancel)
        box.addLayout(controls)

        def thumbnails():
            def display(message):
                if chooser.isVisible():
                    index, path = message["gallery_thumbnail"]
                    candidates.item(index).setIcon(QIcon(path))
            studio.background("Loading gallery thumbnails…", load_thumbnails, lambda _: None,
                              on_observation=display)

        if rows:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, chooser, lambda: studio.perform(thumbnails))
        if chooser.exec() != QDialog.DialogCode.Accepted:
            return
        selection = [rows[candidates.row(item)] for item in candidates.selectedItems() if not item.isHidden()]
        if len(selection) == 1:
            download_result(selection[0])
        elif selection:
            choice, ok = QInputDialog.getItem(dialog, "Approve selected images", "Shared rights status",
                                              ["authorized", "documented exception"], editable=False)
            if not ok:
                return
            note, ok = QInputDialog.getText(dialog, "Approve selected images",
                                          "Permission or exception basis that applies to every selected image")
            if not ok or not note.strip():
                return

            def download_batch(progress):
                downloaded, errors = [], []
                for index, row in enumerate(selection, 1):
                    progress(f"Downloading approved image · {index}/{len(selection)}")
                    try:
                        data = image_providers.download(studio.cache, row, progress)
                    except (ValueError, OSError) as error:
                        errors.append(str(error))
                        continue
                    downloaded.append(editorial.normalize_rights(dict(data, status=choice, note=note.strip())))
                return downloaded, errors

            def completed(result):
                downloaded, errors = result
                if dialog.isVisible():
                    assets.extend(downloaded)
                    refresh()
                    activity.setText(f"{len(downloaded)} images approved and downloaded · {len(errors)} failed."
                                     + (" " + errors[0] if errors else ""))
            studio.background("Downloading approved images…", download_batch, completed)

    def research(missing_only=False):
        spoken = image_narration.get("cues") or tuple(
            {"text": document} for document in commentary_input.get("text", ()))
        image_research.queries(film, spoken)
        key, token = credentials.tmdb()
        studio.background("Researching images online…", lambda progress: image_providers.discovery(
            studio.cache, film, spoken, assets, key, progress, missing_only=missing_only, token=token), review)

    def test_connections():
        key, token = credentials.tmdb()
        studio.background("Testing live image providers…", lambda progress: image_providers.connections(key, progress, token=token),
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
    result = dict(config, enabled=enabled.isChecked(), coverage=coverage.value(), assets=assets,
                  rejected_image_urls=sorted(rejected_urls),
                  automatic_research=automatic.isChecked(), image_narration=image_narration,
                  commentary_input=commentary_input)
    for name, (status, note) in rights.items():
        result[f"{name}_rights"] = status.currentText()
        result[f"{name}_note"] = note.text().strip()
        if status.currentText() in editorial.APPROVED and not note.text().strip():
            raise ValueError(f"Document the approval basis for the {name}.")
    if timing_preview.document().isModified():
        edited, unmatched = commentary.read_preview(timing_preview.toPlainText(), studio.voice_recording)
        image_narration.update(recording=str(studio.voice_recording.path), cues=edited, unmatched=unmatched)
    if image_narration.get("cues"):
        commentary.write_captions(studio.cache, image_narration["cues"])
    studio.record_edit()
    studio.visual = result
    studio.regenerate_visual(record=False)
    if (studio.visual.get("enabled") and studio.clips and studio.voice_sync_valid()
            and any(editorial.approved_image(asset) for asset in assets)):
        if studio.image_cues():
            studio.auto_place_images()
        else:
            studio.statusBar().showMessage("Approved images are ready. Generate Narration Timing in Visual Editor to place them.")
