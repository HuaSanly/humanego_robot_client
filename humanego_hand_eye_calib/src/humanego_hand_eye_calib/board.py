from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import struct
import zlib

import cv2
import numpy as np

from .geometry import depths, pixel_rmse, pose, projection
from .settings import atomic_write, integer, positive


@dataclass
class Detection:
    object_points: np.ndarray
    image_points: np.ndarray
    corner_ids: np.ndarray
    T_optical_from_board: np.ndarray
    reproj_px: float


@dataclass(frozen=True)
class StereoDetection:
    T_optical_from_board: np.ndarray
    left: Detection
    right: Detection | None
    combined_reproj_px: float


def _detector_parameters(aruco):
    factory = getattr(aruco, "DetectorParameters", None) or aruco.DetectorParameters_create
    params = factory()
    # Allow compact 13.5 mm markers to be detected at 0.3–1.2 m on 1080p/2400p frames
    # (OpenCV's default minMarkerPerimeterRate=0.03 discards <14.4 px markers on 1920x1080).
    for attr, value in (
        ("minMarkerPerimeterRate", 0.008),
        ("maxMarkerPerimeterRate", 4.0),
        ("adaptiveThreshWinSizeMin", 3),
        ("adaptiveThreshWinSizeMax", 35),
        ("adaptiveThreshWinSizeStep", 6),
        ("polygonalApproxAccuracyRate", 0.05),
        ("cornerRefinementWinSize", 5),
        ("cornerRefinementMaxIterations", 30),
        ("cornerRefinementMinAccuracy", 0.05),
    ):
        if hasattr(params, attr):
            setattr(params, attr, value)
    if hasattr(params, "cornerRefinementMethod") and hasattr(aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    return params


class CalibrationBoard:
    def __init__(self, config):
        self.kind = config["type"]
        if self.kind not in ("charuco", "chessboard"):
            raise ValueError("board.type must be charuco or chessboard")
        self.columns = integer(config["squares_x"], "board.squares_x", 3)
        self.rows = integer(config["squares_y"], "board.squares_y", 3)
        self.square = positive(config["square_length_m"], "board.square_length_m")
        self.min_corners = integer(config["min_corners"], "board.min_corners", 4)
        if self.min_corners > (self.columns - 1) * (self.rows - 1):
            raise ValueError("board.min_corners exceeds the number of interior corners")
        if self.kind == "chessboard":
            grid = np.mgrid[1:self.columns, 1:self.rows].T.reshape(-1, 2)
            self.points = np.column_stack((grid, np.zeros(len(grid)))) * self.square
            return

        self.marker = positive(config["marker_length_m"], "board.marker_length_m")
        if self.marker >= self.square:
            raise ValueError("board.marker_length_m must be smaller than a square")
        self.dictionary_name = config["dictionary"]
        aruco = getattr(cv2, "aruco", None)
        if aruco is None:
            raise RuntimeError("ChArUco requires an OpenCV build with cv2.aruco")
        if not isinstance(self.dictionary_name, str) or not self.dictionary_name.startswith("DICT_"):
            raise ValueError("board.dictionary must name a predefined ArUco dictionary")
        code = getattr(aruco, self.dictionary_name, None)
        if code is None:
            raise ValueError(f"unknown ArUco dictionary {self.dictionary_name}")
        dictionary_factory = getattr(aruco, "getPredefinedDictionary", None) or aruco.Dictionary_get
        self.dictionary = dictionary_factory(code)
        if self.columns * self.rows // 2 > len(self.dictionary.bytesList):
            raise ValueError("the selected dictionary cannot fill the ChArUco board")
        self.parameters = _detector_parameters(aruco)
        self.modern = hasattr(aruco, "CharucoDetector") and hasattr(aruco, "CharucoBoard")
        if self.modern:
            self.board = aruco.CharucoBoard(
                (self.columns, self.rows), self.square, self.marker, self.dictionary
            )
            if config.get("legacy_pattern") and self.rows % 2 == 0:
                if not hasattr(self.board, "setLegacyPattern"):
                    raise RuntimeError("this OpenCV build cannot select legacy ChArUco layout")
                self.board.setLegacyPattern(True)
        else:
            self.board = aruco.CharucoBoard_create(
                self.columns, self.rows, self.square, self.marker, self.dictionary
            )
            version = tuple(int(part) for part in cv2.__version__.split(".")[:2])
            if self.rows % 2 == 0 and bool(config.get("legacy_pattern")) != (version < (4, 6)):
                raise ValueError("this OpenCV build requires its native even-row ChArUco layout")

    def _solve_pnp(self, obj, img, camera_matrix, distortion):
        # Try SQPNP (avoids planar pose-flip local minima) and ITERATIVE, pick lowest RMSE.
        flags_list = [cv2.SOLVEPNP_ITERATIVE]
        if hasattr(cv2, "SOLVEPNP_SQPNP"):
            flags_list.insert(0, cv2.SOLVEPNP_SQPNP)
        best = None
        for flag in flags_list:
            try:
                ok, rvec, tvec = cv2.solvePnP(obj, img, camera_matrix, distortion, flags=flag)
            except cv2.error:
                continue
            if not ok:
                continue
            if hasattr(cv2, "solvePnPRefineLM"):
                try:
                    rvec, tvec = cv2.solvePnPRefineLM(obj, img, camera_matrix, distortion, rvec, tvec)
                except cv2.error:
                    pass
            transform = pose(cv2.Rodrigues(rvec)[0], tvec)
            if not np.isfinite(transform).all() or np.any(depths(obj, transform) <= 0):
                continue
            error = pixel_rmse(projection(obj, transform, camera_matrix, distortion) - img)
            if not np.isfinite(error):
                continue
            if best is None or error < best[1]:
                best = (transform, error)
        return best

    def detect(self, bgr, camera_matrix, distortion):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.kind == "chessboard":
            matched = self._chessboard_points(gray)
        else:
            matched = self._charuco_points(gray, camera_matrix, distortion)
        if matched is None:
            return None
        obj, img, ids = matched
        obj = np.ascontiguousarray(obj, dtype=np.float64).reshape(-1, 3)
        img = np.ascontiguousarray(img, dtype=np.float64).reshape(-1, 2)
        if len(obj) < self.min_corners or np.linalg.matrix_rank(obj[:, :2] - obj[0, :2]) < 2:
            return None
        solved = self._solve_pnp(obj, img, camera_matrix, distortion)
        if solved is None:
            return None
        transform, error = solved
        return Detection(obj, img, np.asarray(ids).reshape(-1), transform, error)

    def detect_stereo(self, left_bgr, right_bgr, left_intrinsics, right_intrinsics,
                      T_right_from_left, R_rect_from_raw):
        left = self.detect(left_bgr, left_intrinsics.matrix, left_intrinsics.distortion)
        if left is None:
            return None
        right = self.detect(right_bgr, right_intrinsics.matrix, right_intrinsics.distortion)
        T_rect_left_from_board = left.T_optical_from_board
        combined = left.reproj_px
        if right is not None:
            from scipy.optimize import least_squares

            def residual(detection, intrinsics, transform):
                return (projection(detection.object_points, transform, intrinsics.matrix, intrinsics.distortion)
                        - detection.image_points)

            def residuals(parameters):
                transform = pose(cv2.Rodrigues(parameters[:3])[0], parameters[3:])
                return np.concatenate((
                    residual(left, left_intrinsics, transform).ravel(),
                    residual(right, right_intrinsics, T_right_from_left @ transform).ravel(),
                ))

            initial = np.r_[cv2.Rodrigues(T_rect_left_from_board[:3, :3])[0].ravel(),
                            T_rect_left_from_board[:3, 3]]
            result = least_squares(residuals, initial, method="lm", x_scale="jac", max_nfev=80)
            accepted = False
            if result.success and np.isfinite(result.x).all() and np.isfinite(result.fun).all():
                candidate_left = pose(cv2.Rodrigues(result.x[:3])[0], result.x[3:])
                candidate_right = T_right_from_left @ candidate_left
                if (np.all(depths(left.object_points, candidate_left) > 0)
                        and np.all(depths(right.object_points, candidate_right) > 0)):
                    errors = result.fun.reshape(-1, 2)
                    candidate_combined = pixel_rmse(errors)
                    if candidate_combined <= max(3.0 * left.reproj_px, 4.0):
                        left_count = len(left.object_points)
                        T_rect_left_from_board = candidate_left
                        left = replace(left, T_optical_from_board=candidate_left,
                                       reproj_px=pixel_rmse(errors[:left_count]))
                        right = replace(right, T_optical_from_board=candidate_right,
                                        reproj_px=pixel_rmse(errors[left_count:]))
                        combined = candidate_combined
                        accepted = True
            if not accepted:
                # Fall back to the valid left-eye detection if stereo fusion is inconsistent.
                right = None
        T_optical_from_board = pose(R_rect_from_raw.T, np.zeros(3)) @ T_rect_left_from_board
        return StereoDetection(T_optical_from_board, left, right, combined)

    def _charuco_points(self, gray, camera_matrix, distortion):
        aruco = cv2.aruco
        if self.modern:
            if not hasattr(self, "detector"):
                parameters = aruco.CharucoParameters()
                parameters.cameraMatrix = camera_matrix
                parameters.distCoeffs = distortion
                if hasattr(parameters, "tryRefineMarkers"):
                    parameters.tryRefineMarkers = True
                if hasattr(parameters, "minMarkers"):
                    parameters.minMarkers = 1
                self.detector = aruco.CharucoDetector(self.board, parameters, self.parameters)
                self.detector_intrinsics = (camera_matrix.copy(), distortion.copy())
            old_matrix, old_distortion = self.detector_intrinsics
            if not np.array_equal(old_matrix, camera_matrix) or not np.array_equal(old_distortion, distortion):
                parameters = self.detector.getCharucoParameters()
                parameters.cameraMatrix = camera_matrix
                parameters.distCoeffs = distortion
                self.detector.setCharucoParameters(parameters)
                self.detector_intrinsics = (camera_matrix.copy(), distortion.copy())
            corners, ids, _, _ = self.detector.detectBoard(gray)
            if ids is not None and len(ids) >= self.min_corners:
                obj, img = self.board.matchImagePoints(corners, ids)
                return obj, img, ids
            return None

        markers, marker_ids, _ = aruco.detectMarkers(gray, self.dictionary, parameters=self.parameters)
        if marker_ids is None:
            return None
        count, corners, ids = aruco.interpolateCornersCharuco(
            markers, marker_ids, gray, self.board, cameraMatrix=camera_matrix, distCoeffs=distortion,
            minMarkers=1,
        )
        if count >= self.min_corners:
            return self.board.chessboardCorners[ids.reshape(-1)], corners, ids
        return None

    def _chessboard_points(self, gray):
        size = (self.columns - 1, self.rows - 1)
        if hasattr(cv2, "findChessboardCornersSB"):
            found, corners = cv2.findChessboardCornersSB(gray, size)
        else:
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCorners(gray, size, flags)
            if found:
                criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
                corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
        if not found:
            return None
        # Operators keep the printed TOP edge above the tab in the image.
        grid = corners.reshape(self.rows - 1, self.columns - 1, 2)
        down = (grid[-1] - grid[0]).mean(axis=0)
        if abs(down[1]) <= abs(down[0]):
            return None
        if down[1] < 0:
            corners = corners[::-1]
        return self.points, corners, np.arange(len(self.points))

    def annotate(self, image, detection, camera_matrix, distortion):
        for x, y in np.rint(detection.image_points).astype(int):
            cv2.circle(image, (int(x), int(y)), 5, (0, 255, 255), 2, cv2.LINE_AA)
        transform = detection.T_optical_from_board
        cv2.drawFrameAxes(image, camera_matrix, distortion,
                          cv2.Rodrigues(transform[:3, :3])[0], transform[:3, 3], self.square * 2, 3)

    def bitmap(self, square_pixels):
        size = (self.columns * square_pixels, self.rows * square_pixels)
        if self.kind == "charuco":
            if self.modern:
                return self.board.generateImage(size, marginSize=0, borderBits=1)
            return self.board.draw(size, marginSize=0, borderBits=1)
        y, x = np.indices((self.rows, self.columns))
        return ((x + y) % 2 * 255).astype(np.uint8).repeat(square_pixels, 0).repeat(square_pixels, 1)


DPI = 300
A4_MM = (210, 297)
POINTS_PER_MM = 72 / 25.4


def _png(bitmap, *, dpi=None):
    ok, encoded = cv2.imencode(".png", bitmap)
    if not ok:
        raise RuntimeError("could not encode board PNG")
    data = encoded.tobytes()
    if dpi is None:
        return data
    pixels_per_meter = round(dpi / 0.0254)
    chunk = b"pHYs" + struct.pack(">IIB", pixels_per_meter, pixels_per_meter, 1)
    return data[:33] + struct.pack(">I", 9) + chunk + struct.pack(">I", zlib.crc32(chunk)) + data[33:]


def _pdf(board, image_box, lines, labels):
    """Write an A4 page embedding the grayscale board raster with standard FlateDecode."""
    width, height = A4_MM
    x, y, w, h = image_box
    commands = [
        f"q {w * POINTS_PER_MM:.9f} 0 0 {h * POINTS_PER_MM:.9f} "
        f"{x * POINTS_PER_MM:.9f} {(height - y - h) * POINTS_PER_MM:.9f} cm /Board Do Q",
        "0 G 0.5 w",
    ]
    for x1, y1, x2, y2, dashed in lines:
        commands.append(
            f"{'[3 2]' if dashed else '[]'} 0 d "
            f"{x1 * POINTS_PER_MM:.6f} {(height - y1) * POINTS_PER_MM:.6f} m "
            f"{x2 * POINTS_PER_MM:.6f} {(height - y2) * POINTS_PER_MM:.6f} l S"
        )
    for x, y, label in labels:
        label = label.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        commands.append(f"BT /F1 10 Tf {x * POINTS_PER_MM:.6f} "
                        f"{(height - y) * POINTS_PER_MM:.6f} Td ({label}) Tj ET")
    gray = np.ascontiguousarray(board, dtype=np.uint8)
    compressed = zlib.compress(gray.tobytes(), level=9)

    def stream(data, attributes=""):
        return f"<< {attributes} /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"

    rows, columns = gray.shape
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width * POINTS_PER_MM:.9f} "
         f"{height * POINTS_PER_MM:.9f}] /Resources << /XObject << /Board 4 0 R >> "
         f"/Font << /F1 5 0 R >> >> /Contents 6 0 R >>").encode(),
        stream(compressed, f"/Type /XObject /Subtype /Image /Width {columns} /Height {rows} "
               f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        stream("\n".join(commands).encode("ascii")),
    ]
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(output)


def write_print_board(board, output_dir):
    width, height = A4_MM
    w, h = (board.columns * board.square * 1000, board.rows * board.square * 1000)
    if not (20 <= w <= 174 and 20 <= h <= 168) or board.square < 0.002:
        raise ValueError("A4 requires 2 mm or larger squares and a 20–174 x 20–168 mm active area")
    x, y = (width - w) / 2, 49
    labels = [
        (18, 17, f"HumanEgo {board.kind} calibration target"),
        (18, 24, f"{board.columns} x {board.rows} squares  |  {board.square * 1000:g} mm square  |  {w:g} x {h:g} mm active"),
        (18, 31, "Print at actual size (100%). Measure the ruler and the board before use."),
        (x, y - 2, "TOP"),
        (width / 2 - 16, y + h + 15, "CLAMPING TAB"),
        (55, 261, "0"),
        (102, 261, "50 mm"),
        (147, 261, "100 mm"),
    ]
    if board.kind == "charuco":
        labels.append((18, 37, f"{board.dictionary_name}  |  {board.marker * 1000:g} mm marker"))
    left, right, top, bottom = x - 7, x + w + 7, y - 7, y + h + 7
    tab_left, tab_right = width / 2 - 18, width / 2 + 18
    outline = [(left, top), (right, top), (right, bottom), (tab_right, bottom),
               (tab_right, bottom + 20), (tab_left, bottom + 20), (tab_left, bottom),
               (left, bottom), (left, top)]
    lines = [(*a, *b, True) for a, b in zip(outline, outline[1:])]
    lines.append((55, 252, 155, 252, False))
    for mm in range(0, 101, 10):
        lines.append((55 + mm, 252, 55 + mm, 252 - (5 if mm % 50 == 0 else 2), False))

    def px(mm):
        return round(mm * DPI / 25.4)

    # Reuse the same board raster in the PDF at exact physical dimensions.
    bitmap = board.bitmap(max(24, round(board.square * 1000 * 600 / 25.4)))
    page = np.full((px(height), px(width)), 255, dtype=np.uint8)
    page[px(y):px(y + h), px(x):px(x + w)] = cv2.resize(
        bitmap, (px(x + w) - px(x), px(y + h) - px(y)), interpolation=cv2.INTER_NEAREST
    )
    for x1, y1, x2, y2, dashed in lines:
        if dashed:
            length = float(np.hypot(x2 - x1, y2 - y1))
            for start in np.arange(0, length, 2.0):
                a, b = start / length, min(start + 1.2, length) / length
                cv2.line(page, (px(x1 + a * (x2 - x1)), px(y1 + a * (y2 - y1))),
                         (px(x1 + b * (x2 - x1)), px(y1 + b * (y2 - y1))), 0, 2)
        else:
            cv2.line(page, (px(x1), px(y1)), (px(x2), px(y2)), 0, 2)
    for x_label, y_label, label in labels:
        cv2.putText(page, label, (px(x_label), px(y_label)), cv2.FONT_HERSHEY_SIMPLEX,
                    1.4, 0, 2, cv2.LINE_AA)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{board.kind}_a4.png"
    pdf_path = output_dir / f"{board.kind}_a4.pdf"
    atomic_write(png_path, _png(page, dpi=DPI))
    atomic_write(pdf_path, _pdf(bitmap, (x, y, w, h), lines, labels))
    return pdf_path, png_path
