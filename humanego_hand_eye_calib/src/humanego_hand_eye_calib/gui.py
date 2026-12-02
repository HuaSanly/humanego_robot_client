from __future__ import annotations

import cv2

from .camera_source import image_size


def open_window(name, camera):
    width, height = image_size(camera, "preview_width", "preview_height")
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(name, width, height)


def show(name, image):
    cv2.imshow(name, image)
    key = cv2.waitKey(1) & 0xff
    return ord("q") if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1 else key


def hud(image, lines):
    scale = max(0.45, image.shape[1] / 1500)
    line_height = max(17, round(27 * scale))
    thickness = max(1, round(1.4 * scale))
    for index, line in enumerate(lines, 1):
        origin = (12, 8 + line_height * index)
        cv2.putText(image, line, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                    thickness + 3, cv2.LINE_AA)
        cv2.putText(image, line, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                    thickness, cv2.LINE_AA)
