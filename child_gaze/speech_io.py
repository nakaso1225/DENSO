#!/usr/bin/env python
from typing import Optional


def create_recognizer(pause_threshold: float = 1.5, energy_threshold: int = 100):
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    recognizer.pause_threshold = pause_threshold
    recognizer.energy_threshold = energy_threshold
    recognizer.dynamic_energy_threshold = True
    return recognizer


def create_microphone(sample_rate: int = 16000):
    import speech_recognition as sr
    return sr.Microphone(sample_rate=sample_rate)


def adjust_for_ambient_noise(recognizer, mic, duration: float = 2.0):
    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=duration)


def listen(recognizer, mic, timeout: float = 30, phrase_time_limit: float = 60):
    with mic as source:
        return recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)


def get_exceptions():
    import speech_recognition as sr
    return sr.UnknownValueError, sr.RequestError, sr.WaitTimeoutError


def transcribe_audio(recognizer, audio, backend: str = "google", language: str = "ja-JP", **kwargs) -> str:
    backend = (backend or "google").lower()

    if backend == "google":
        return recognizer.recognize_google(audio, language=language)

    if backend == "espnet":
        raise NotImplementedError(
            "ESPnet 未実装"
        )

    raise ValueError(f"Unsupported STT backend: {backend}")


def synthesize_speech(
    text: str,
    backend: str = "none",
    output_path: Optional[str] = None,
    language: str = "ja-JP",
    **kwargs,
):
    backend = (backend or "none").lower()

    if backend in ("none", "off"):
        return None

    if backend == "print":
        print(f"[TTS] {text}")
        return None

    if backend == "espnet":
        raise NotImplementedError(
            "ESPnet TTS は未実装 "
        )

    raise ValueError(f"Unsupported TTS backend: {backend}")