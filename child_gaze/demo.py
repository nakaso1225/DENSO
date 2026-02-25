#!/usr/bin/env python
import argparse
import json
import os
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import List, Dict

import numpy as np

# --- SSL対策 ---
import ssl
ssl._create_default_https_context = ssl._create_unverified_context



# ==============================================================
# データ構造
# ==============================================================

@dataclass
class TurnData:
    turn_id: int
    mother_utterance: str
    mother_gaze_during_speech: List[str]


@dataclass
class SharedState:
    gaze_buffer: List[str] = field(default_factory=list)
    gaze_lock: threading.Lock = field(default_factory=threading.Lock)
    is_speaking: bool = False
    turn_queue: queue.Queue = field(default_factory=queue.Queue)
    turn_count: int = 0
    shutdown: threading.Event = field(default_factory=threading.Event)
    ready_for_next_turn: threading.Event = field(default_factory=threading.Event)  # ターン制御用

    # GUI表示用（カメラスレッドが更新、メインスレッドは読むだけ）
    latest_gaze_label: str = "none"
    latest_inout: float = 0.0
    
    # フレーム表示用queue（カメラスレッド→メインスレッド）
    frame_queue: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=2))


# ==============================================================
# カメラスレッド（GUI付き + 時間ベースサンプリング）
# ==============================================================

class CameraThread(threading.Thread):
    def __init__(self, state: SharedState, camera_source=0,
                 device="auto", sample_every_n_frames=10,
                 use_dummy=False):
        super().__init__(daemon=True)
        self.state = state
        self.camera_source = camera_source
        self.device_arg = device
        self.sample_every_n_frames = sample_every_n_frames  # フレームカウントベース（デフォルト10f）
        self.use_dummy = use_dummy

    def setup(self):
        if self.use_dummy:
            print("[Camera] ダミーモード")
            return
        try:
            import cv2
            import torch
            from gazelle_denso import (
                resolve_torch_device, init_face_detector, select_label_targets,
            )
            from gazelle.model import get_gazelle_model
        except ImportError as e:
            print(f"[Camera] インポート失敗: {e}")
            print("[Camera] → ダミーモードに切り替えます")
            self.use_dummy = True
            return
        self.cv2 = cv2
        device = resolve_torch_device(self.device_arg)
        print(f"[Camera] デバイス: {device}")
        print("[Camera] GazeLLE 読み込み中...")
        self.model, self.transform = get_gazelle_model("gazelle_dinov2_vitb14_inout")
        ckpt_url = ("https://github.com/fkryan/gazelle/releases/download/"
                    "v1.0.0/gazelle_dinov2_vitb14_inout.pt")
        state_dict = torch.hub.load_state_dict_from_url(ckpt_url)
        self.model.load_gazelle_state_dict(state_dict)
        self.model.to(device)
        self.model.eval()
        self.device = device
        self.detector = init_face_detector(640)
        self.cap = cv2.VideoCapture(self.camera_source)
        if not self.cap.isOpened():
            raise RuntimeError(f"カメラを開けません (source={self.camera_source})")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print("[Camera] ラベル対象点をクリックで選択してください")
        self.targets, self.radius_px = select_label_targets(self.cap, 0.15)
        if not self.targets:
            raise RuntimeError("ラベル対象が選択されませんでした")
        print("[Camera] 準備完了")

    def run(self):
        try:
            if self.use_dummy:
                self._run_dummy()
            else:
                self._run_real()
        except Exception as e:
            print(f"[Camera] エラー: {type(e).__name__}: {e}")
            traceback.print_exc()
            self.state.shutdown.set()

    def _run_real(self):
        import cv2  
        from gazelle_denso import (
            detect_face_bbox, infer_gaze_from_frame, assign_label,
        )
        import math

        # カメラの実fpsからサンプリング間隔を確認してログ出力
        camera_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not camera_fps or camera_fps <= 0:
            camera_fps = 30.0
        sample_every_n = self.sample_every_n_frames
        print(f"[Camera] カメラfps={camera_fps:.1f}, {sample_every_n}フレームごとにサンプリング "
              f"(≈{camera_fps / sample_every_n:.1f}Hz)")

        last_bbox = None
        frame_count = 0
        fps_counter = 0
        fps_start = time.time()
        fps_display = 0.0

        while not self.state.shutdown.is_set():
            ok, frame = self.cap.read()
            if not ok:
                break

            now = time.time()
            frame_count += 1

            # FPS計算
            fps_counter += 1
            elapsed_fps = now - fps_start
            if elapsed_fps >= 1.0:
                fps_display = fps_counter / elapsed_fps
                fps_counter = 0
                fps_start = now

            # 毎フレーム顔検出（軽い）
            bbox = detect_face_bbox(frame, self.detector, prev_bbox=last_bbox)
            if bbox is not None:
                last_bbox = bbox
            elif last_bbox is not None:
                bbox = last_bbox

            # --- フレームカウントベースサンプリング ---
            do_sample = (frame_count % sample_every_n == 0)

            label = "none"
            gaze_x, gaze_y, inout_prob = None, None, None

            if bbox is not None and do_sample:
                gaze_x, gaze_y, inout_prob = infer_gaze_from_frame(
                    frame, self.model, self.transform, self.device, bbox)
                gx_px = int(round(gaze_x * (frame.shape[1] - 1)))
                gy_px = int(round(gaze_y * (frame.shape[0] - 1)))
                label, _ = assign_label(
                    gx_px, gy_px, inout_prob, self.targets, self.radius_px, 0.3)
                # 共有状態を更新
                self.state.latest_gaze_label = label
                self.state.latest_inout = inout_prob if inout_prob else 0.0

                # 発話中なら蓄積
                if self.state.is_speaking:
                    with self.state.gaze_lock:
                        self.state.gaze_buffer.append(label)

            # --- GUI描画用データを作成してqueueに送信 ---
            out = frame.copy()
            h, w = out.shape[:2]

            # bbox描画
            if bbox is not None:
                x1 = int(round(bbox[0] * w))
                y1 = int(round(bbox[1] * h))
                x2 = int(round(bbox[2] * w))
                y2 = int(round(bbox[3] * h))
                self.cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2)

            # 視線点描画
            if gaze_x is not None and gaze_y is not None:
                gx = int(round(gaze_x * (w - 1)))
                gy = int(round(gaze_y * (h - 1)))
                self.cv2.circle(out, (gx, gy), 10, (0, 0, 255), -1)
                self.cv2.circle(out, (gx, gy), 16, (0, 255, 255), 2)

            # ラベル対象点描画
            for target in self.targets:
                tx, ty = int(target["x"]), int(target["y"])
                tl = target["label"]
                is_current = (tl == self.state.latest_gaze_label and tl != "none")
                color = (0, 255, 0) if is_current else (0, 255, 255)
                self.cv2.circle(out, (tx, ty), self.radius_px, (0, 165, 255), 2)
                self.cv2.circle(out, (tx, ty), 6, color, -1)
                self.cv2.putText(out, tl, (tx + 10, ty - 10),
                                 self.cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # ステータス表示
            status_lines = [
                f"FPS: {fps_display:.1f}",
                f"Label: {self.state.latest_gaze_label}",
                f"In-frame: {self.state.latest_inout:.0%}",
                f"Speaking: {'YES' if self.state.is_speaking else 'no'}",
                f"Buffer: {len(self.state.gaze_buffer)} samples",
            ]
            for i, line in enumerate(status_lines):
                color = (0, 255, 0) if "YES" not in line else (0, 0, 255)
                self.cv2.putText(out, line, (10, 30 + i * 30),
                                 self.cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                 (0, 255, 0), 2, self.cv2.LINE_AA)

            # 発話中は赤枠で囲む
            if self.state.is_speaking:
                self.cv2.rectangle(out, (2, 2), (w - 3, h - 3), (0, 0, 255), 4)
                self.cv2.putText(out, "SPEAKING", (w // 2 - 60, h - 20),
                                 self.cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                 (0, 0, 255), 2, self.cv2.LINE_AA)

            # メインスレッドに画像を送信（古いフレームは捨てる）
            try:
                self.state.frame_queue.put_nowait(out)
            except queue.Full:
                # queueが満杯なら古いものを捨てる
                try:
                    self.state.frame_queue.get_nowait()
                    self.state.frame_queue.put_nowait(out)
                except queue.Empty:
                    pass

        if self.cap:
            self.cap.release()

    def _run_dummy(self):
        import random
        labels = ["A", "B", "C", "child", "none"]
        # ダミーは30fps想定で sample_every_n_frames フレーム分をsleepで代替
        sleep_sec = self.sample_every_n_frames / 30.0
        print(f"[Camera] ダミー視線生成中... ({sleep_sec:.2f}秒間隔)")
        while not self.state.shutdown.is_set():
            time.sleep(sleep_sec)
            if self.state.is_speaking:
                label = random.choice(labels)
                self.state.latest_gaze_label = label
                with self.state.gaze_lock:
                    self.state.gaze_buffer.append(label)


# ==============================================================
# 音声スレッド（speech_io 経由）
# ==============================================================

class AudioThread(threading.Thread):
    def __init__(self, state: SharedState,
                 pause_threshold: float = 1.5,
                 energy_threshold: int = 100,
                 use_manual: bool = False,
                 stt_backend: str = "google",
                 language: str = "ja-JP"):
        super().__init__(daemon=True)
        self.state = state
        self.pause_threshold = pause_threshold
        self.energy_threshold = energy_threshold
        self.use_manual = use_manual
        self.stt_backend = stt_backend
        self.language = language

    def run(self):
        if self.use_manual:
            self._run_manual()
            return
        try:
            from speech_io import (
                create_recognizer, create_microphone, adjust_for_ambient_noise,
                listen, transcribe_audio, get_exceptions,
            )
        except ImportError as e:
            print(f"[Audio] インポート失敗: {e}")
            print("[Audio] → 手動入力モードに切り替えます")
            self._run_manual()
            return

        UnknownValueError, RequestError, WaitTimeoutError = get_exceptions()

        recognizer = create_recognizer(self.pause_threshold, self.energy_threshold)
        mic = create_microphone(sample_rate=16000)

        adjust_for_ambient_noise(recognizer, mic, duration=1.0)
        print(f"[Audio] 準備完了 (pause={self.pause_threshold}s, backend={self.stt_backend})")
        print("[Audio] 母親の発話を待機中...\n")

        while not self.state.shutdown.is_set():
            # 次のターンの準備ができるまで待機
            if not self.state.ready_for_next_turn.wait(timeout=1.0):
                continue

            try:
                print("[Audio] 🎙️ 発話を受け付けます（話してください）")
                self.state.is_speaking = True
                with self.state.gaze_lock:
                    self.state.gaze_buffer.clear()
                audio = listen(recognizer, mic, timeout=30, phrase_time_limit=60)
                self.state.is_speaking = False

                try:
                    utterance = transcribe_audio(
                        recognizer, audio,
                        backend=self.stt_backend,
                        language=self.language,
                    )
                except UnknownValueError:
                    print("[Audio] ⚠ 聞き取れませんでした（スキップ）")
                    continue
                except RequestError as e:
                    print(f"[Audio] ⚠ STTエラー: {e}（スキップ）")
                    continue

                with self.state.gaze_lock:
                    gaze_list = list(self.state.gaze_buffer)
                    self.state.gaze_buffer.clear()

                print(f" 「{utterance}」 (視線{len(gaze_list)}サンプル)")

                self.state.turn_count += 1
                self.state.turn_queue.put(TurnData(
                    turn_id=self.state.turn_count,
                    mother_utterance=utterance,
                    mother_gaze_during_speech=gaze_list,
                ))
                # 次のターンの準備完了フラグをクリア
                self.state.ready_for_next_turn.clear()

            except WaitTimeoutError:
                self.state.is_speaking = False
                continue
            except Exception as e:
                self.state.is_speaking = False
                print(f"[Audio] エラー: {e}")

    def _run_manual(self):
        print("[Audio] 手動入力モード（空行で終了）\n")
        while not self.state.shutdown.is_set():
            # 次のターンの準備ができるまで待機
            if not self.state.ready_for_next_turn.wait(timeout=1.0):
                continue

            try:
                utterance = input("母の発話 > ").strip()
                if not utterance:
                    self.state.shutdown.set()
                    break
                self.state.is_speaking = True
                with self.state.gaze_lock:
                    self.state.gaze_buffer.clear()
                time.sleep(2.0)
                self.state.is_speaking = False
                with self.state.gaze_lock:
                    gaze_list = list(self.state.gaze_buffer)
                    self.state.gaze_buffer.clear()
                if not gaze_list:
                    gaze_input = input("母の視線 (例: B,B,child,B) > ").strip()
                    if gaze_input:
                        gaze_list = [g.strip() for g in gaze_input.split(",")]
                self.state.turn_count += 1
                self.state.turn_queue.put(TurnData(
                    turn_id=self.state.turn_count,
                    mother_utterance=utterance,
                    mother_gaze_during_speech=gaze_list,
                ))
                # 次のターンの準備完了フラグをクリア
                self.state.ready_for_next_turn.clear()
            except EOFError:
                self.state.shutdown.set()
                break


# ==============================================================
# LLM 推論
# ==============================================================

TRAINING_EXAMPLES = [
    {"turn_id":1,"m_utt":"はじめます. じゃあ, かいちゃんがこん中で一番お気に入りの指差してくれる?","m_gaze":["child","child","child","child","child","child","child","none","B","B","B","B","B","B","child","child","child","child","child","child","child"],"c_gaze":["B","B","B","B","B","B","B","B","B"]},
    {"turn_id":2,"m_utt":"指差して. 好きな順にじゃあ.","m_gaze":["B","B","B","child","child","child","child","child","child"],"c_gaze":["B","none","B","B","B","B","B","B","B"]},
    {"turn_id":3,"m_utt":"かいちゃんが思っている強い順に指差してくれる?","m_gaze":["B","B","child","child","child","C","C","B","C","B","B"],"c_gaze":["B","B","B","B","B","B","B","B","B","B","C","B","B","B","A","A","A","B","B","none","C","C","C","C","C","C","C","C","none","C"]},
    {"turn_id":4,"m_utt":"Aランクってこと?","m_gaze":["C","C","C","C","C","C","C"],"c_gaze":["B","B","B","none","none","none","B","B","B","A","A","A","A","B","B","B","B","B"]},
    {"turn_id":5,"m_utt":"こっちとこっちで戦うとどっちが勝つことが多い?","m_gaze":["B","child","B","B","B","B","child","child","B"],"c_gaze":["B","B","B","B","B","B","none","none","none","none","none","B","B","B","B"]},
    {"turn_id":6,"m_utt":"かいちゃんいつもどれ使っている?","m_gaze":["B","child","child","child","child","child","child"],"c_gaze":["B","none","none","none","C","C"]},
    {"turn_id":7,"m_utt":"この3つだったらどれ使っている?いつも","m_gaze":["B","B","none","none","B","A","A","A","A"],"c_gaze":["B","B","B","B","none","A","A","A"]},
    {"turn_id":8,"m_utt":"これは組み替えてないんだ. これそのままなんだ. これ組み換えられているやつ?","m_gaze":["A","none","A","A","A","A","B","B","B","B","child","none","A","A","A","A","A","A","A","A","A","A","none","none","none","B","B"],"c_gaze":["A","A","A","A","A","A","A","A","none","none","none","none","B"]},
    {"turn_id":9,"m_utt":"これは? これ組み替えられている?","m_gaze":["B","B","B","B","B"],"c_gaze":["B","B","B","B","B","B","B","B","none","none","none"]},
    {"turn_id":10,"m_utt":"これすごいさ, ここ削れているからさ相当使いんこんでいるんだから. どれが一番新しんだろう?","m_gaze":["B","B","B","B","B","B","B","B","child","child","B","B","B","child","child","child","child","B","child","B","A","A","A","B"],"c_gaze":["none","C","C","mother","A","A","A","B","none","none","none","none","C","C","mother","mother","A","mother","A","B","B","B","B","B"]},
    {"turn_id":11,"m_utt":"これはきれいじゃない？結構. 新しい, あんま使ってないのかな?","m_gaze":["C","C","C","C","C","A","A"],"c_gaze":["C","C","C","C","C","C","none","none","C","C","none","none","C","C","C"]},
    {"turn_id":12,"m_utt":"これとこれが結構ね, 使い込んでいる感じがする. これはちょっと大きくない?","m_gaze":["B","A","A","B","B","A","A","A","A","A","A","A","A","child","child","child","child"],"c_gaze":["A","B","B","B","A","A","A","A","A","A","none","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","A","none","B","B","B","mother","mother","mother","mother","mother","mother","B","B","B","B","B","B","B","B","A","A","A","none","B","B","B","B","B","mother","mother","mother","A"]},
    {"turn_id":13,"m_utt":"それいいってことだよね? それが強いってことだよね?","m_gaze":["B","B","B","child","child","child","child","child","child","child","child","child"],"c_gaze":["B","none","none","none","none","none","B","B"]},
    {"turn_id":14,"m_utt":"ピョーンって飛ばされちゃうのはどういう方が飛ばされちゃうの? 小っちゃいやつ? はじかれちゃう.","m_gaze":["B","B","B","B","child","child","child","child","child","child","child","child","child","child","child"],"c_gaze":["B","B","B","B","B","B","B","B","B","B","B","B","B","B"]},
    {"turn_id":15,"m_utt":"こいつ重いやつだっけ?","m_gaze":["none","A","B","child","child","child"],"c_gaze":["mother","mother","B","B","C","C","C","B","B"]},
    {"turn_id":16,"m_utt":"これ一番軽い. 重ければ重いほど強いのかな?","m_gaze":["B","C","C","C","C","B","A","A","B","none","A","child","child"],"c_gaze":["B","mother","mother","mother","mother","B","B","A","A","A","A","A","A","none","none","none","none","A","B","A","A","A","A","A","B","A","B","B","B"]},
    {"turn_id":17,"m_utt":"あー, 速すぎるとスタミナが切れちゃうんだね. ゆっくりのほうがスタミナが持つから長く走るわけね.","m_gaze":["B","child","none","child","child","child","child","child","child","child","child","child","none","none","child","child","child","child","child"],"c_gaze":["none","C","C","C","C","C","C","C","C","C","C","C","C","B","B","B","B","none","C","C","C","B","B","B","B","A","A","B","B","B"]},
    {"turn_id":18,"m_utt":"確かに確かにこれ尖っているね. これとこれは平らだもんね. そしてこれは太い. 下がさ. 一番下がね.","m_gaze":["B","B","C","C","C","B","B","B","A","A","B","B","B","B","B","A","A","A","A","A","A","child","child","child","B","B"],"c_gaze":["B","B","B","B","B","A","A","A","A","A","A","A","A","A","A","A","B","B","A","A","A","A","A","B","A","B","B","B","none","C","C","C","C","C","C","C","C","C"]},
]

SYSTEM_PROMPT = """# 子どもの視線行動予測タスク

あなたは母子インタラクション研究における視線行動の専門家です。

## タスク概要
母親と子どもがテーブルを囲んでおもちゃ（ベイブレード）について会話しています。
母親の発話内容と発話中の視線先から、発話終了後の子どもの視線先を予測してください。

## ラベル定義
- 母親の視線先: A, B, C（物体領域）, child（子どもの顔）, none
- 子どもの視線先（予測対象）: A, B, C（物体領域）, mother（母親の顔）, none

視線は約0.33秒間隔でサンプリングされたリストです。


## 出力形式（厳守）
以下のJSON形式のみを出力してください。マークダウンのコードブロック(```)は絶対に使わないでください。
{"reasoning": "予測の根拠", "predicted_child_gaze": ["ラベル1", "ラベル2", ...]}"""


class GazePredictor:
    def __init__(self):
        self.history: List[Dict] = []
        self.client = None

    def init_client(self):
        from dotenv import load_dotenv
        from openai import AzureOpenAI
        load_dotenv()
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION")
        self.model = os.getenv("AZURE_OPENAI_DEPLOYMENT")
        if not all([endpoint, api_key, api_version, self.model]):
            missing = [k for k, v in {
                "AZURE_OPENAI_ENDPOINT": endpoint, "AZURE_OPENAI_API_KEY": api_key,
                "AZURE_OPENAI_API_VERSION": api_version, "AZURE_OPENAI_DEPLOYMENT": self.model,
            }.items() if not v]
            raise RuntimeError(f".envに以下が未設定: {', '.join(missing)}")
        self.client = AzureOpenAI(
            api_version=api_version, azure_endpoint=endpoint, api_key=api_key)
        print(f"[LLM] Azure OpenAI 初期化完了 (deployment={self.model})")

    def predict(self, turn: TurnData) -> Dict:
        if self.client is None:
            self.init_client()

        history_text = ""
        if self.history:
            history_text = "\n## 直近の対話履歴\n"
            for h in self.history[-5:]:
                history_text += (
                    f"- ターン{h['turn_id']}: 母「{h['utterance']}」"
                    f" 母視線:{h['m_gaze']} → 子視線:{h['c_gaze']}\n")

        user_prompt = f"""## 訓練データ（18ターン分のFew-shot例）
{json.dumps(TRAINING_EXAMPLES, ensure_ascii=False)}

{history_text}

## 予測対象
- ターンID: {turn.turn_id}
- 母の発話: 「{turn.mother_utterance}」
- 母の視線: {json.dumps(turn.mother_gaze_during_speech)}

子どもの視線先リストをJSON形式で予測してください。コードブロックは使わず、JSONのみ出力してください。"""

        try:
            resp = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_completion_tokens=2048,
                model=self.model
            )
            choice = resp.choices[0]
            content = choice.message.content

            if not content:
                print(f"[LLM] ⚠ 空レスポンス (finish_reason={choice.finish_reason})")
                if hasattr(choice, 'content_filter_results'):
                    print(f"[LLM]   content_filter: {choice.content_filter_results}")
                return {"error": "empty response", "predicted_child_gaze": []}

            preview = content[:200].replace('\n', '\\n')
            print(f"[LLM] 生レスポンス: {preview}...")

            json_str = content.strip()
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0].strip()
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0].strip()

            result = json.loads(json_str)
            predicted = result.get("predicted_child_gaze", [])
            self.history.append({
                "turn_id": turn.turn_id,
                "utterance": turn.mother_utterance,
                "m_gaze": turn.mother_gaze_during_speech,
                "c_gaze": predicted,
            })
            return result

        except json.JSONDecodeError as e:
            print(f"[LLM] JSONパースエラー: {e}")
            print(f"[LLM] パース対象: '{json_str[:500] if 'json_str' in dir() else 'N/A'}'")
            return {"error": f"JSON parse: {e}", "predicted_child_gaze": []}
        except Exception as e:
            print(f"[LLM] エラー: {type(e).__name__}: {e}")
            return {"error": str(e), "predicted_child_gaze": []}


# ==============================================================
# JSON出力管理
# ==============================================================

class JsonOutputManager:
    """ターンごとの結果をJSONファイルに蓄積保存する"""

    def __init__(self, output_path: str):
        self.output_path = output_path
        self.turns: List[Dict] = []

    def add_turn(self, turn: TurnData, predicted_gaze: List[str], reasoning: str):
        entry = {
            "turn_id": turn.turn_id,
            "mother_utterance": turn.mother_utterance,
            "mother_gaze_during_speech": turn.mother_gaze_during_speech,
            "predicted_child_gaze": predicted_gaze,
            "reasoning": reasoning,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.turns.append(entry)
        self._save()
        return entry

    def _save(self):
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump({
                "task": "child_gaze_prediction",
                "total_turns": len(self.turns),
                "turns": self.turns,
            }, f, ensure_ascii=False, indent=2)


# ==============================================================
# メイン
# ==============================================================

def main():

    parser = argparse.ArgumentParser(description="リアルタイム視線予測パイプライン v3")
    parser.add_argument("--camera_id", type=int, default=0)
    parser.add_argument(
        "--camera_source",
        type=str,
        default=None,
        help="カメラ入力。整数ID(例: 0)またはストリームURL(例: http://192.168.1.18:8080/video)",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--sample_every_n_frames", type=int, default=10,
                        help="視線サンプリング間隔（フレーム数）。デフォルト10フレームごと")
    parser.add_argument("--pause_threshold", type=float, default=1.5,
                        help="発話終了とみなす無音秒数")
    parser.add_argument("--no_camera", action="store_true")
    parser.add_argument("--no_mic", action="store_true")
    parser.add_argument("--stt_backend", type=str, default="google",
                        help="STTバックエンド: google / espnet (デフォルト: google)")
    parser.add_argument("--language", type=str, default="ja-JP",
                        help="認識言語 (デフォルト: ja-JP)")
    parser.add_argument("-o", "--output", type=str, default="output.json",
                        help="結果出力JSONファイルパス")
    args = parser.parse_args()

    state = SharedState()

    # LLM
    predictor = GazePredictor()
    try:
        predictor.init_client()
    except Exception as e:
        print(f"[LLM] 初期化失敗: {e}")
        return

    # JSON出力
    json_out = JsonOutputManager(args.output)
    print(f"[Output] 結果は {args.output} に保存されます")

    # カメラ
    if args.camera_source is None:
        camera_source = args.camera_id
    else:
        source_text = args.camera_source.strip()
        camera_source = int(source_text) if source_text.isdigit() else source_text

    camera = CameraThread(
        state, camera_source=camera_source, device=args.device,
        sample_every_n_frames=args.sample_every_n_frames, use_dummy=args.no_camera)
    camera.setup()
    camera.start()

    # 音声（speech_io 経由）
    audio = AudioThread(
        state,
        pause_threshold=args.pause_threshold,
        use_manual=args.no_mic,
        stt_backend=args.stt_backend,
        language=args.language,
    )
    audio.start()

    print(f"\n{'=' * 50}")
    print(" パイプライン起動完了 (v3)")
    print(" ターン制: 予測完了後に次の発話を受け付けます")
    print(" Ctrl+C or q(カメラウィンドウ) で終了")
    print(f"{'=' * 50}\n")

    # 最初のターンを有効化
    state.ready_for_next_turn.set()

    # GUI用
    if not args.no_camera:
        import cv2
        cv2.namedWindow("GazeLLE Pipeline", cv2.WINDOW_NORMAL)

    try:
        while not state.shutdown.is_set():
            # フレーム表示（ノンブロッキング）
            if not args.no_camera:
                try:
                    frame = state.frame_queue.get_nowait()
                    cv2.imshow("GazeLLE Pipeline", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        state.shutdown.set()
                        break
                except queue.Empty:
                    # フレームがなければwaitKeyだけ実行してGUI応答性を保つ
                    cv2.waitKey(1)

            # ターン処理
            try:
                turn = state.turn_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            print(f"\n{'─' * 40}")
            print(f"ターン {turn.turn_id}")
            print(f"  母の発話: 「{turn.mother_utterance}」")
            print(f"  母の視線: {turn.mother_gaze_during_speech} ({len(turn.mother_gaze_during_speech)}サンプル)")
            print(f"  LLM推論中...")

            result = predictor.predict(turn)

            predicted = result.get("predicted_child_gaze", [])
            reasoning = result.get("reasoning", "")
            print(f"  → 子の視線予測: {predicted}")
            if reasoning:
                print(f"  → 理由: {reasoning}")

            # JSON保存
            entry = json_out.add_turn(turn, predicted, reasoning)
            print(f"  → {args.output} に保存 (計{len(json_out.turns)}ターン)")
            print(f"{'─' * 40}\n")
            
            # 次のターンの受付を許可
            state.ready_for_next_turn.set()

    except KeyboardInterrupt:
        print("\n終了します...")
        state.shutdown.set()

    camera.join(timeout=3)
    audio.join(timeout=3)
    
    if not args.no_camera:
        cv2.destroyAllWindows()
    
    print(f"完了（{len(json_out.turns)}ターン分の結果を {args.output} に保存済み）")


if __name__ == "__main__":
    main()