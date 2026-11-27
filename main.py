"""Track a planar object in a video using ORB features and a homography."""

import argparse
from pathlib import Path

import cv2
import numpy as np


MIN_MATCHES = 6
MIN_TRACKING_MATCHES = 8
RATIO_THRESHOLD = 0.72
MIN_INLIER_RATIO = 0.3
MAX_DRAWN_KEYPOINTS = 100
SCALE_SEARCH_INTERVAL = 5
ANCHOR_REFRESH_INTERVAL = 10
MIN_ANCHOR_MATCHES = 12


def _find_object(
    reference_keypoints: list,
    reference_descriptors: np.ndarray,
    frame_keypoints: list,
    frame_descriptors: np.ndarray | None,
    matcher: cv2.BFMatcher,
    reference_size: tuple[int, int],
    frame_size: tuple[int, int],
    coordinate_scale: float = 1.0,
) -> tuple[np.ndarray | None, int, np.ndarray | None]:
    if frame_descriptors is None:
        return None, 0, None

    pairs = matcher.knnMatch(reference_descriptors, frame_descriptors, k=2)
    good_matches = [
        pair[0]
        for pair in pairs
        if len(pair) == 2 and pair[0].distance < RATIO_THRESHOLD * pair[1].distance
    ]
    if len(good_matches) < MIN_MATCHES:
        return None, 0, None

    source_points = np.float32(
        [reference_keypoints[match.queryIdx].pt for match in good_matches]
    ).reshape(-1, 1, 2)
    target_points = np.float32(
        [
            np.asarray(frame_keypoints[match.trainIdx].pt) / coordinate_scale
            for match in good_matches
        ]
    ).reshape(-1, 1, 2)
    homography, inlier_mask = cv2.findHomography(
        source_points, target_points, cv2.RANSAC, 4.0
    )
    if homography is None or inlier_mask is None:
        return None, 0, None

    inlier_count = int(inlier_mask.sum())
    if (
        inlier_count < MIN_MATCHES
        or inlier_count / len(good_matches) < MIN_INLIER_RATIO
    ):
        return None, 0, None

    reference_width, reference_height = reference_size
    corners = np.float32(
        [
            [0, 0],
            [reference_width - 1, 0],
            [reference_width - 1, reference_height - 1],
            [0, reference_height - 1],
        ]
    ).reshape(-1, 1, 2)
    polygon = cv2.perspectiveTransform(corners, homography)
    if not _is_valid_polygon(polygon, frame_size):
        return None, 0, None

    inlier_points = target_points.reshape(-1, 2)[inlier_mask.ravel() > 0]
    return polygon, inlier_count, inlier_points


def _is_valid_polygon(polygon: np.ndarray, frame_size: tuple[int, int]) -> bool:
    if not np.isfinite(polygon).all():
        return False

    polygon_points = polygon.reshape(-1, 2).astype(np.float32)
    if not cv2.isContourConvex(polygon_points):
        return False

    frame_width, frame_height = frame_size
    if (
        np.any(polygon_points[:, 0] < -0.5 * frame_width)
        or np.any(polygon_points[:, 0] > 1.5 * frame_width)
        or np.any(polygon_points[:, 1] < -0.5 * frame_height)
        or np.any(polygon_points[:, 1] > 1.5 * frame_height)
    ):
        return False

    area = abs(cv2.contourArea(polygon_points))
    frame_area = frame_width * frame_height
    return 0.001 * frame_area <= area <= 4 * frame_area


def _is_plausible_transition(
    previous_polygon: np.ndarray, polygon: np.ndarray
) -> bool:
    previous_points = previous_polygon.reshape(-1, 2).astype(np.float32)
    points = polygon.reshape(-1, 2).astype(np.float32)
    previous_area = abs(cv2.contourArea(previous_points))
    area = abs(cv2.contourArea(points))
    if previous_area == 0 or not 0.5 <= area / previous_area <= 2.0:
        return False

    previous_center = previous_points.mean(axis=0)
    center = points.mean(axis=0)
    maximum_step = max(12.0, 0.75 * np.sqrt(previous_area))
    return np.linalg.norm(center - previous_center) <= maximum_step


def _track_from_previous(
    previous_keypoints: list,
    previous_descriptors: np.ndarray,
    previous_polygon: np.ndarray,
    frame_keypoints: list,
    frame_descriptors: np.ndarray | None,
    matcher: cv2.BFMatcher,
    frame_size: tuple[int, int],
) -> tuple[np.ndarray | None, int, np.ndarray | None]:
    if frame_descriptors is None:
        return None, 0, None

    frame_width, frame_height = frame_size
    polygon_mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
    polygon_points = np.round(previous_polygon.reshape(-1, 2)).astype(np.int32)
    cv2.fillConvexPoly(polygon_mask, polygon_points, 255)
    selected_indices = [
        index
        for index, keypoint in enumerate(previous_keypoints)
        if polygon_mask[
            int(np.clip(round(keypoint.pt[1]), 0, frame_height - 1)),
            int(np.clip(round(keypoint.pt[0]), 0, frame_width - 1)),
        ]
    ]
    if len(selected_indices) < MIN_TRACKING_MATCHES:
        return None, 0, None

    source_descriptors = previous_descriptors[selected_indices]
    pairs = matcher.knnMatch(source_descriptors, frame_descriptors, k=2)
    good_matches = [
        pair[0]
        for pair in pairs
        if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance
    ]
    if len(good_matches) < MIN_TRACKING_MATCHES:
        return None, 0, None

    source_points = np.float32(
        [
            previous_keypoints[selected_indices[match.queryIdx]].pt
            for match in good_matches
        ]
    ).reshape(-1, 1, 2)
    target_points = np.float32(
        [frame_keypoints[match.trainIdx].pt for match in good_matches]
    ).reshape(-1, 1, 2)
    homography, inlier_mask = cv2.findHomography(
        source_points, target_points, cv2.RANSAC, 4.0
    )
    if homography is None or inlier_mask is None:
        return None, 0, None

    inlier_count = int(inlier_mask.sum())
    if (
        inlier_count < MIN_TRACKING_MATCHES
        or inlier_count / len(good_matches) < MIN_INLIER_RATIO
    ):
        return None, 0, None

    polygon = cv2.perspectiveTransform(previous_polygon, homography)
    if not _is_valid_polygon(polygon, frame_size):
        return None, 0, None
    inlier_points = target_points.reshape(-1, 2)[inlier_mask.ravel() > 0]
    return polygon, inlier_count, inlier_points


def _draw_result(
    frame: np.ndarray,
    polygon: np.ndarray | None,
    inlier_count: int,
    keypoint_locations: np.ndarray | None,
) -> None:
    if polygon is None:
        text = "Object not found"
        color = (0, 0, 255)
        position = (10, 30)
    else:
        cv2.polylines(frame, [np.round(polygon).astype(np.int32)], True, (0, 255, 0), 3)
        point = polygon.reshape(-1, 2)[0]
        frame_height = frame.shape[0]
        x = int(np.clip(point[0], 0, frame.shape[1] - 1))
        y = int(np.clip(point[1] - 10, 25, frame_height - 5))
        text = f"Object tracked ({inlier_count} matches)"
        color = (0, 255, 0)
        position = (x, y)
        if keypoint_locations is not None:
            frame_height, frame_width = frame.shape[:2]
            for point in keypoint_locations[:MAX_DRAWN_KEYPOINTS]:
                point_x, point_y = np.round(point).astype(int)
                if 0 <= point_x < frame_width and 0 <= point_y < frame_height:
                    cv2.circle(
                        frame,
                        (point_x, point_y),
                        2,
                        (0, 255, 255),
                        -1,
                        cv2.LINE_AA,
                    )

    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )


def track(input_path: Path, output_path: Path, display: bool = False) -> None:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise OSError(f"Cannot open video: {input_path}")

    writer = None
    try:
        ok, first_frame = capture.read()
        if not ok:
            raise OSError(f"Cannot read the first frame: {input_path}")

        height, width = first_frame.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise OSError(f"Cannot create output video: {output_path}")

        orb = cv2.ORB_create(nfeatures=2000, fastThreshold=10)
        reference_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        reference_keypoints, reference_descriptors = orb.detectAndCompute(
            reference_gray, None
        )
        if reference_descriptors is None or len(reference_keypoints) < MIN_MATCHES:
            raise RuntimeError("Not enough keypoints in the first frame to track")

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        reference_size = (width, height)
        frame_size = (width, height)
        anchor_keypoints = reference_keypoints
        anchor_descriptors = reference_descriptors
        anchor_polygon = np.float32(
            [[[0, 0]], [[width - 1, 0]], [[width - 1, height - 1]], [[0, height - 1]]]
        )
        last_polygon = anchor_polygon
        anchor_frame_index = 0
        frames_since_detection = 0
        frame_index = 0

        _draw_result(
            first_frame,
            anchor_polygon,
            len(reference_keypoints),
            np.asarray([keypoint.pt for keypoint in reference_keypoints]),
        )
        writer.write(first_frame)

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_keypoints, frame_descriptors = orb.detectAndCompute(gray, None)
            polygon, inlier_count, keypoint_locations = _find_object(
                reference_keypoints,
                reference_descriptors,
                frame_keypoints,
                frame_descriptors,
                matcher,
                reference_size,
                frame_size,
            )
            reference_match = polygon is not None
            if (
                polygon is not None
                and last_polygon is not None
                and not _is_plausible_transition(last_polygon, polygon)
            ):
                polygon, inlier_count, keypoint_locations = None, 0, None
                reference_match = False
            if (
                polygon is not None
                and last_polygon is None
                and inlier_count < MIN_ANCHOR_MATCHES
            ):
                polygon, inlier_count, keypoint_locations = None, 0, None
                reference_match = False

            if polygon is None and anchor_polygon is not None:
                polygon, inlier_count, keypoint_locations = _track_from_previous(
                    anchor_keypoints,
                    anchor_descriptors,
                    anchor_polygon,
                    frame_keypoints,
                    frame_descriptors,
                    matcher,
                    frame_size,
                )
                if (
                    polygon is not None
                    and last_polygon is not None
                    and not _is_plausible_transition(last_polygon, polygon)
                ):
                    polygon, inlier_count, keypoint_locations = None, 0, None
            if polygon is None and (
                anchor_polygon is not None
                or frame_index % SCALE_SEARCH_INTERVAL == 0
            ):
                for coordinate_scale in (1.5, 2.0):
                    scaled_gray = cv2.resize(
                        gray,
                        None,
                        fx=coordinate_scale,
                        fy=coordinate_scale,
                        interpolation=cv2.INTER_CUBIC,
                    )
                    scaled_keypoints, scaled_descriptors = orb.detectAndCompute(
                        scaled_gray, None
                    )
                    polygon, inlier_count, keypoint_locations = _find_object(
                        reference_keypoints,
                        reference_descriptors,
                        scaled_keypoints,
                        scaled_descriptors,
                        matcher,
                        reference_size,
                        frame_size,
                        coordinate_scale,
                    )
                    if (
                        polygon is not None
                        and last_polygon is not None
                        and not _is_plausible_transition(last_polygon, polygon)
                    ):
                        polygon, inlier_count, keypoint_locations = None, 0, None
                    if (
                        polygon is not None
                        and last_polygon is None
                        and inlier_count < MIN_ANCHOR_MATCHES
                    ):
                        polygon, inlier_count, keypoint_locations = None, 0, None
                    if polygon is not None:
                        reference_match = True
                        break
            _draw_result(frame, polygon, inlier_count, keypoint_locations)
            writer.write(frame)

            if polygon is not None:
                last_polygon = polygon
                frames_since_detection = 0
                if (
                    frame_descriptors is not None
                    and inlier_count >= MIN_ANCHOR_MATCHES
                    and (
                        reference_match
                        or frame_index - anchor_frame_index
                        >= ANCHOR_REFRESH_INTERVAL
                    )
                ):
                    anchor_keypoints = frame_keypoints
                    anchor_descriptors = frame_descriptors
                    anchor_polygon = polygon
                    anchor_frame_index = frame_index
            else:
                frames_since_detection += 1
                if frames_since_detection >= 3:
                    last_polygon = None
                    anchor_polygon = None

            if display:
                cv2.imshow("Planar object tracker", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track the planar object shown in the first video frame."
    )
    parser.add_argument("input", type=Path, help="Input video path")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output video path (default: <input>_tracked.avi)",
    )
    parser.add_argument(
        "--display", action="store_true", help="Display the video while processing"
    )
    args = parser.parse_args()

    output_path = args.output or args.input.with_name(
        f"{args.input.stem}_tracked.avi"
    )
    track(args.input, output_path, args.display)
    print(f"Saved tracked video: {output_path}")


if __name__ == "__main__":
    main()
