#!/usr/bin/env python
"""
GazeLLE DENSO向けシンプルカメラ推論

- カメラ入力のみ対応
- InsightFaceで毎フレーム顔検出
- 検出した1人分のbboxで視線推定
- q キーで終了
"""

import argparse
import math
import time

import cv2
import torch
from PIL import Image

from gazelle.model import get_gazelle_model

INOUT_THRESHOLD = 0.3
LABEL_RADIUS_RATIO = 0.15
TARGET_WINDOW_NAME = "GazeLLE Label Target Selection"


def resolve_torch_device(device_arg: str) -> str:
    """CLI引数に応じて利用デバイスを決定する。"""
    device_arg = device_arg.lower()
    has_mps_backend = hasattr(torch.backends, "mps")
    mps_is_built = has_mps_backend and torch.backends.mps.is_built()
    mps_is_available = has_mps_backend and torch.backends.mps.is_available()
    cuda_is_available = torch.cuda.is_available()

    if device_arg == "auto":
        if cuda_is_available:
            return "cuda"
        if mps_is_available:
            return "mps"
        return "cpu"

    if device_arg == "cuda":
        if not cuda_is_available:
            raise RuntimeError("cuda を指定しましたが、この環境では利用できません。")
        return "cuda"

    if device_arg == "mps":
        if not has_mps_backend or not mps_is_built:
            raise RuntimeError(
                "mps を指定しましたが、現在の PyTorch は MPS バックエンド非対応です。"
            )
        if not mps_is_available:
            raise RuntimeError(
                "mps を指定しましたが、この環境では MPS デバイスを利用できません。"
            )
        return "mps"

    if device_arg == "cpu":
        return "cpu"

    raise RuntimeError(f"未対応のデバイス指定です: {device_arg}")


def init_face_detector(det_size: int):
    """InsightFaceの顔検出器を初期化する。"""
    try:
        from insightface.app import FaceAnalysis
    except ImportError as e:
        raise RuntimeError(
            "InsightFace を読み込めません。`pip install insightface onnxruntime` "
            "を実行してください。"
        ) from e

    ctx_id = 0 if torch.cuda.is_available() else -1
    detector = FaceAnalysis(name="buffalo_l")
    detector.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
    return detector


def _bbox_area_xyxy(bbox_xyxy):
    """xyxy bboxの面積を返す。"""
    x1, y1, x2, y2 = bbox_xyxy
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def detect_face_bbox(frame_bgr, detector, prev_bbox=None):
    """InsightFaceで顔を検出し、正規化bboxを返す。"""
    height, width = frame_bgr.shape[:2]
    faces = detector.get(frame_bgr)
    if not faces:
        return None

    if prev_bbox is not None:
        prev_cx = (prev_bbox[0] + prev_bbox[2]) * 0.5 * width
        prev_cy = (prev_bbox[1] + prev_bbox[3]) * 0.5 * height

        def distance_to_prev(face):
            x1, y1, x2, y2 = face.bbox
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            return (cx - prev_cx) ** 2 + (cy - prev_cy) ** 2

        face = min(faces, key=distance_to_prev)
    else:
        face = max(faces, key=lambda f: _bbox_area_xyxy(f.bbox))

    x1, y1, x2, y2 = [float(v) for v in face.bbox]
    x1 = max(0.0, min(float(width - 1), x1))
    y1 = max(0.0, min(float(height - 1), y1))
    x2 = max(0.0, min(float(width - 1), x2))
    y2 = max(0.0, min(float(height - 1), y2))

    if x2 <= x1 or y2 <= y1:
        return None

    return (
        x1 / float(width),
        y1 / float(height),
        x2 / float(width),
        y2 / float(height),
    )


def label_name(index: int) -> str:
    """0->A, 1->B, ... 25->Z, 26->AA のようにラベル名を返す。"""
    idx = index
    chars = []
    while True:
        idx, rem = divmod(idx, 26)
        chars.append(chr(ord("A") + rem))
        if idx == 0:
            break
        idx -= 1
    return "".join(reversed(chars))


def select_label_targets(cap, radius_ratio):
    """ライブ映像上でラベル対象点をクリック選択する。"""
    points = []
    latest_frame = {"image": None}
    radius_px = {"value": 20}

    def redraw(frame_bgr):
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        radius_px["value"] = max(20, int(min(h, w) * max(0.01, radius_ratio)))
        instructions = [
            "Left click: add target (A, B, C, ...)",
            "u or Backspace: undo last point",
            "Enter: finish / Esc or q: cancel",
            f"Judgement radius: {radius_px['value']}px",
        ]
        for idx, line in enumerate(instructions):
            y = 28 + idx * 26
            cv2.putText(
                canvas,
                line,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        for idx, (x, y) in enumerate(points):
            label = label_name(idx)
            cv2.circle(canvas, (x, y), radius_px["value"], (0, 165, 255), 2)
            cv2.circle(canvas, (x, y), 7, (0, 255, 255), -1)
            cv2.circle(canvas, (x, y), 14, (0, 255, 255), 2)
            cv2.putText(
                canvas,
                label,
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        cv2.imshow(TARGET_WINDOW_NAME, canvas)

    def on_mouse(event, x, y, _flags, _param):
        frame = latest_frame["image"]
        if frame is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            h, w = frame.shape[:2]
            x = max(0, min(w - 1, x))
            y = max(0, min(h - 1, y))
            idx = len(points)
            points.append((x, y))
            print(f"追加: {label_name(idx)} -> ({x}, {y})")

    cv2.namedWindow(TARGET_WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(TARGET_WINDOW_NAME, on_mouse)

    # カメラの露出が安定するまで少し読み飛ばす（黒画面対策）
    for _ in range(20):
        ok, _frame = cap.read()
        if not ok:
            break

    while True:
        ok, frame = cap.read()
        if not ok:
            print("ラベル選択中にフレーム取得に失敗しました。")
            points = []
            break
        latest_frame["image"] = frame
        redraw(frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (10, 13):
            if points:
                break
            print("少なくとも1点は選択してください。")
        elif key in (8, 127, ord("u")):
            if points:
                removed_idx = len(points) - 1
                removed_pt = points.pop()
                print(f"削除: {label_name(removed_idx)} -> {removed_pt}")
        elif key in (27, ord("q")):
            points = []
            break

    cv2.destroyWindow(TARGET_WINDOW_NAME)

    targets = []
    for idx, (x, y) in enumerate(points):
        targets.append({"label": label_name(idx), "x": x, "y": y})
    return targets, radius_px["value"]


def assign_label(gaze_x_px, gaze_y_px, inout_prob, targets, radius_px, inout_threshold):
    """推定視線点を1つのラベルに割り当てる。"""
    if inout_prob is None or inout_prob < inout_threshold:
        return "none", float("inf")

    best_label = "none"
    best_distance = float("inf")
    for target in targets:
        distance = math.hypot(gaze_x_px - target["x"], gaze_y_px - target["y"])
        if distance < best_distance:
            best_distance = distance
            best_label = target["label"]

    if best_distance <= radius_px:
        return best_label, best_distance
    return "none", best_distance


def infer_gaze_from_frame(frame_bgr, model, transform, device, bbox):
    """1フレームから視線座標(正規化)とinout確率を推定する。"""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)

    input_data = {
        "images": transform(image).unsqueeze(dim=0).to(device),
        "bboxes": [[bbox]],
    }
    with torch.no_grad():
        output = model(input_data)

    heatmap = output["heatmap"][0][0].detach().float().cpu()
    inout_prob = float(output["inout"][0][0].item())

    h, w = int(heatmap.shape[0]), int(heatmap.shape[1])
    flat_idx = int(heatmap.flatten().argmax().item())
    y, x = divmod(flat_idx, w)

    gaze_x = x / float(max(w - 1, 1))
    gaze_y = y / float(max(h - 1, 1))
    return gaze_x, gaze_y, inout_prob


def draw_overlay(
    frame_bgr,
    bbox,
    gaze_x,
    gaze_y,
    inout_prob,
    fps,
    face_status,
    targets,
    radius_px,
    assigned_label,
):
    """推論結果をフレームに重畳する。"""
    out = frame_bgr.copy()
    height, width = out.shape[:2]

    if bbox is not None:
        x1 = int(round(bbox[0] * width))
        y1 = int(round(bbox[1] * height))
        x2 = int(round(bbox[2] * width))
        y2 = int(round(bbox[3] * height))
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2)

    if gaze_x is not None and gaze_y is not None:
        gx = int(round(gaze_x * (width - 1)))
        gy = int(round(gaze_y * (height - 1)))
        cv2.circle(out, (gx, gy), 10, (0, 0, 255), -1)
        cv2.circle(out, (gx, gy), 16, (0, 255, 255), 2)

    for target in targets:
        tx, ty = int(target["x"]), int(target["y"])
        label = target["label"]
        is_current = label == assigned_label and assigned_label != "none"
        color = (0, 255, 0) if is_current else (0, 255, 255)
        cv2.circle(out, (tx, ty), radius_px, (0, 165, 255), 2)
        cv2.circle(out, (tx, ty), 6, color, -1)
        cv2.putText(
            out,
            label,
            (tx + 10, ty - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        out,
        f"In-frame: {inout_prob:.2%}" if inout_prob is not None else "In-frame: -",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"Face: {face_status}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"FPS: {fps:.1f}",
        (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"Label: {assigned_label}",
        (10, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        "q: quit",
        (10, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return out


def main():
    parser = argparse.ArgumentParser(description="GazeLLE DENSO向けシンプルカメラ推論")
    parser.add_argument("--camera_id", type=int, default=0, help="カメラID (default: 0)")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="推論デバイス (default: auto)",
    )
    parser.add_argument(
        "--face_det_size",
        type=int,
        default=640,
        help="InsightFaceの検出入力サイズ (default: 640)",
    )
    parser.add_argument(
        "--inout_threshold",
        type=float,
        default=INOUT_THRESHOLD,
        help=f"inout判定しきい値 (default: {INOUT_THRESHOLD})",
    )
    parser.add_argument(
        "--label_radius_ratio",
        type=float,
        default=LABEL_RADIUS_RATIO,
        help=f"ラベル判定半径比率 (default: {LABEL_RADIUS_RATIO})",
    )
    args = parser.parse_args()

    try:
        device = resolve_torch_device(args.device)
    except RuntimeError as e:
        print(f"エラー: {e}")
        return

    print(f"使用デバイス: {device}")
    print("モデルを読み込んでいます...")
    model, transform = get_gazelle_model("gazelle_dinov2_vitb14_inout")

    ckpt_url = (
        "https://github.com/fkryan/gazelle/releases/download/"
        "v1.0.0/gazelle_dinov2_vitb14_inout.pt"
    )
    state_dict = torch.hub.load_state_dict_from_url(ckpt_url)
    model.load_gazelle_state_dict(state_dict)
    model.to(device)
    model.eval()
    print("モデル準備完了")

    try:
        detector = init_face_detector(args.face_det_size)
    except RuntimeError as e:
        print(f"エラー: {e}")
        return
    print("InsightFace準備完了")

    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        print(f"エラー: カメラを開けませんでした (camera_id={args.camera_id})")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nライブ映像でラベリング対象をクリック選択してください。")
    print("左クリックで A -> B -> C ... の順に追加し、Enterで確定します。")
    targets, radius_px = select_label_targets(cap, args.label_radius_ratio)
    if not targets:
        cap.release()
        print("ラベル対象が選択されなかったため終了します。")
        return

    target_text = ", ".join(f"{t['label']}({t['x']},{t['y']})" for t in targets)
    print(f"対象点: {target_text}")
    print(f"判定半径: {radius_px}px / inout_threshold: {args.inout_threshold:.2f}")

    print("カメラ推論を開始します。終了するには q を押してください。")

    frame_count = 0
    fps_display = 0.0
    fps_start = time.time()
    last_bbox = None
    last_printed_label = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("フレーム取得に失敗したため終了します。")
                break

            detected_bbox = detect_face_bbox(frame, detector, prev_bbox=last_bbox)
            if detected_bbox is not None:
                bbox = detected_bbox
                last_bbox = detected_bbox
                face_status = "detected"
            elif last_bbox is not None:
                bbox = last_bbox
                face_status = "tracking-last"
            else:
                bbox = None
                face_status = "none"

            gaze_x = None
            gaze_y = None
            inout_prob = None
            assigned_label = "none"
            if bbox is not None:
                gaze_x, gaze_y, inout_prob = infer_gaze_from_frame(
                    frame,
                    model,
                    transform,
                    device,
                    bbox,
                )
                gaze_x_px = int(round(gaze_x * (frame.shape[1] - 1)))
                gaze_y_px = int(round(gaze_y * (frame.shape[0] - 1)))
                assigned_label, _distance = assign_label(
                    gaze_x_px,
                    gaze_y_px,
                    inout_prob,
                    targets,
                    radius_px,
                    args.inout_threshold,
                )

            frame_count += 1
            now = time.time()
            elapsed = now - fps_start
            if elapsed >= 1.0:
                fps_display = frame_count / elapsed
                frame_count = 0
                fps_start = now

            view = draw_overlay(
                frame,
                bbox,
                gaze_x,
                gaze_y,
                inout_prob,
                fps_display,
                face_status,
                targets,
                radius_px,
                assigned_label,
            )
            cv2.imshow("Gazelle DENSO Camera", view)

            if last_printed_label != assigned_label:
                print(f"\n視線先ラベル: {assigned_label}")
                last_printed_label = assigned_label
            else:
                print(f"\r視線先ラベル: {assigned_label}", end="", flush=True)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        print()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
