"""Shared frame-based UNSPOKEN overlay for the preview and export."""
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QFontMetrics, QImage, QLinearGradient, QPainter, QPen

IVORY = "#F3EBDD"
GOLD = "#D2B98F"
CHARCOAL = "#101211"
SECONDARY = "#C9C4BA"
RED = "#D43B21"
FLAGS = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)


@lru_cache(maxsize=1)
def font_families():
    directory = Path(__file__).parent / "assets" / "fonts"
    families = []
    for name, fallback in (("CormorantGaramond", "Georgia"), ("Inter", "Segoe UI")):
        font_id = QFontDatabase.addApplicationFont(str(directory / f"{name}.ttf"))
        names = QFontDatabase.applicationFontFamilies(font_id)
        families.append(names[0] if names else fallback)
    return tuple(families)


@lru_cache(maxsize=8)
def picture_insets(path, duration):
    """Use only dark borders present in several widely separated source frames."""
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(path))
    margins = []
    try:
        for portion in (.2, .45, .72):
            capture.set(cv2.CAP_PROP_POS_MSEC, duration * portion * 1000)
            ok, frame = capture.read()
            if not ok:
                return 0., 0.
            gray = cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            dark = gray <= 20
            rows = np.flatnonzero(np.mean(dark, axis=1) < .98)
            columns = np.flatnonzero(np.mean(dark, axis=0) < .98)
            if not len(rows) or not len(columns):
                continue
            margins.append((min(columns[0], 159 - columns[-1]) / 160,
                            min(rows[0], 89 - rows[-1]) / 90))
    finally:
        capture.release()
    if len(margins) < 2:
        return 0., 0.
    return tuple(float(min(axis)) if .02 <= min(axis) <= .25 else 0. for axis in zip(*margins))


def smooth(value, start, end):
    t = max(0., min(1., (value - start) / (end - start)))
    return t * t * t * (10 + t * (-15 + 6 * t))


class FilmGraphic:
    """Paint each element once, then composite the small transparent rectangle per frame."""

    def __init__(self, width, height, card, insets=(0., 0.)):
        scale = card.get("scale", 100) / 100
        visible_w, visible_h = width * (1 - 2 * insets[0]), height * (1 - 2 * insets[1])
        self.w = max(2, round(min(visible_w * .43 * scale, visible_h * 1.20)) // 2 * 2)
        self.h = max(2, round(min(self.w * .42, visible_h * .38)) // 2 * 2)
        position = card.get("position", "Lower left")
        side = width * insets[0] + visible_w * .06
        # Leave the bottom subtitle area clear even when the source is letterboxed.
        vertical = height * insets[1] + visible_h * (.11 if insets[1] else .15)
        self.x = round((width - self.w - side if position.endswith("right") else side) / 2) * 2
        self.y = round((height - self.h - vertical if position.startswith("Lower") else vertical) / 2) * 2
        self.animated = card.get("animated", True)
        self.duration = max(1, card.get("duration", 10))
        self.entrance = max(.1, card.get("entrance", .18 * self.duration))
        self.exit = max(.1, card.get("exit", .12 * self.duration))
        self.unit = min(self.w / 400, self.h / 168)
        self.layers = self.build(card)

    def canvas(self):
        image = QImage(self.w, self.h, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        return image

    def build(self, card):
        title_family, meta_family = font_families()
        u = self.unit
        poster = QImage(card["poster"]) if card.get("poster") else QImage()
        cover = QRectF(16*u, 16*u, 88*u, self.h - 32*u)
        left = 122*u if not poster.isNull() else 22*u
        text_width = self.w - left - 40*u
        background = self.canvas()
        painter = QPainter(background)
        gradient = QLinearGradient(0, 0, self.w, 0)
        dark = QColor(CHARCOAL)
        dark.setAlphaF(card.get("opacity", 82) / 100)
        gradient.setColorAt(0., dark)
        gradient.setColorAt(.72, dark)
        dark.setAlpha(0)
        gradient.setColorAt(1., dark)
        painter.fillRect(background.rect(), gradient)
        painter.end()

        def compose(draw):
            image = self.canvas()
            painter = QPainter(image)
            painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing |
                                   QPainter.RenderHint.SmoothPixmapTransform)
            draw(painter)
            painter.end()
            return image

        def draw_poster(painter):
            if poster.isNull():
                return
            fitted = poster.scaled(max(1, round(cover.width())), max(1, round(cover.height())),
                                   Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            x, y = cover.center().x() - fitted.width()/2, cover.center().y() - fitted.height()/2
            painter.drawImage(QPointF(x, y), fitted)
            painter.setPen(QPen(QColor(GOLD), max(.6, u * .65)))
            for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                corner = QPointF(x - 3*u if sx > 0 else x + fitted.width() + 3*u,
                                 y - 3*u if sy > 0 else y + fitted.height() + 3*u)
                painter.drawLine(corner, corner + QPointF(sx*8*u, 0))
                painter.drawLine(corner, corner + QPointF(0, sy*8*u))

        def meta(painter, text, y, color=SECONDARY, tracking=0):
            font = QFont(meta_family)
            font.setPixelSize(max(1, round(11*u)))
            font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, tracking*u)
            painter.setFont(font)
            painter.setPen(QColor(color))
            shown = QFontMetrics(font).elidedText(text, Qt.TextElideMode.ElideRight, max(1, int(text_width)))
            painter.drawText(QRectF(left, y*u, text_width, 16*u), FLAGS, shown)

        title = card.get("title") or card.get("original_title", "")
        def draw_title(painter):
            font = QFont(title_family)
            rect = QRectF(left, 37*u, text_width, 68*u)
            wrapped = FLAGS | int(Qt.TextFlag.TextWordWrap)
            for size in range(max(1, round(37*u)), max(1, round(18*u)) - 1, -1):
                font.setPixelSize(size)
                painter.setFont(font)
                bounds = painter.boundingRect(rect, wrapped, title)
                if bounds.height() <= rect.height() and bounds.width() <= rect.width() + 1:
                    break
            else:
                title_line = QFontMetrics(font).elidedText(title, Qt.TextElideMode.ElideRight, int(text_width))
                painter.setPen(QColor(IVORY))
                painter.drawText(rect, FLAGS, title_line)
                return
            painter.setPen(QColor(IVORY))
            painter.drawText(rect, wrapped, title)

        def draw_details(painter):
            primary = "  ·  ".join(card[key] for key in ("year", "country", "genre") if card.get(key))
            alternate = card.get("original_title", "")
            if alternate and alternate != title:
                primary = "  ·  ".join(filter(None, (primary, alternate)))
            meta(painter, primary, 104)

        def draw_credits(painter):
            stroke = max(.65, u*.7)
            painter.setPen(QPen(QColor(GOLD), stroke))
            painter.drawLine(QPointF(left, 126*u), QPointF(left + min(text_width, 132*u), 126*u))
            painter.setPen(QPen(QColor(RED), max(.9, 1.8*u)))
            painter.drawLine(QPointF(left, 19*u), QPointF(left + 16*u, 19*u))
            director = f"Directed by {card['director']}" if card.get("director") else ""
            rating = f"IMDb  {card['rating']}" if card.get("rating") else ""
            if director:
                meta(painter, director, 130)
            if rating:
                meta(painter, rating, 146 if director else 130, GOLD)

        return [background, compose(draw_poster),
                compose(lambda p: meta(p, "UNSPOKEN / WORLD CINEMA", 24, GOLD, 1.55)),
                compose(draw_title), compose(draw_details), compose(draw_credits)]

    def animation_times(self, duration):
        ratio = min(duration / self.duration, duration / (self.entrance + self.exit))
        return self.entrance * ratio, self.exit * ratio

    def frame(self, elapsed, duration):
        image = self.canvas()
        painter = QPainter(image)
        entrance, exit_time = self.animation_times(duration)
        exit_amount = smooth(elapsed, duration - exit_time, duration) if self.animated else 0.
        for layer, (begin, end, dx, dy) in zip(self.layers, (
            (0, .60, 0, 0), (.15, 1, -8, 0), (.35, 1.05, 0, 0),
            (.50, 1.35, 0, 5), (.85, 1.55, 0, 0), (1.10, 1.80, 0, 0),
        )):
            amount = smooth(elapsed, begin * entrance / 1.8, end * entrance / 1.8) if self.animated else 1.
            painter.setOpacity(amount * (1 - exit_amount))
            painter.drawImage(QPointF(dx*(1 - amount)*self.unit, (dy*(1 - amount) - exit_amount*2)*self.unit), layer)
        painter.end()
        return image

    def composite(self, background, elapsed, duration):
        image = background.copy()
        painter = QPainter(image)
        painter.drawImage(self.x, self.y, self.frame(elapsed, duration))
        painter.end()
        return image
