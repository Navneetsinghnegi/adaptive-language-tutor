/**
 * useTutorSession
 *
 * Custom hook encapsulating:
 * - WebSocket lifecycle (connect, reconnect, close)
 * - MediaRecorder for capturing microphone audio
 * - Turn state management
 * - Audio playback of tutor TTS responses
 *
 * Design: all side-effectful logic lives here so components stay declarative.
 */
import { useCallback, useEffect, useRef, useState } from "react";

const WS_BASE = import.meta.env.VITE_WS_URL || "ws://localhost:8000";
const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

const HEARTBEAT_INTERVAL_MS = 15_000;
const AUDIO_CHUNK_MIME = "audio/webm;codecs=opus";

export function useTutorSession(sessionId) {
  const wsRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const heartbeatRef = useRef(null);
  const audioCtxRef = useRef(null);

  const [isConnected, setIsConnected] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [currentTurn, setCurrentTurn] = useState(null);
  const [transcript, setTranscript] = useState([]);
  const [sessionStats, setSessionStats] = useState(null);
  const [error, setError] = useState(null);

  // ── WebSocket connection ──────────────────────────────────────────────────

  const connect = useCallback(() => {
    if (!sessionId || wsRef.current?.readyState === WebSocket.OPEN) return;

    const ws = new WebSocket(`${WS_BASE}/ws/${sessionId}`);
    wsRef.current = ws;

    ws.onopen = () => {
      setIsConnected(true);
      setError(null);

      // Start heartbeat
      heartbeatRef.current = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "heartbeat", payload: {} }));
        }
      }, HEARTBEAT_INTERVAL_MS);
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        handleServerMessage(msg);
      } catch {
        console.warn("Failed to parse WS message", event.data);
      }
    };

    ws.onerror = () => {
      setError("Connection error — retrying…");
      setIsConnected(false);
    };

    ws.onclose = () => {
      setIsConnected(false);
      clearInterval(heartbeatRef.current);
    };
  }, [sessionId]);

  useEffect(() => {
    if (sessionId) connect();
    return () => {
      wsRef.current?.close();
      clearInterval(heartbeatRef.current);
    };
  }, [sessionId, connect]);

  // ── Message handler ───────────────────────────────────────────────────────

  const handleServerMessage = useCallback((msg) => {
    switch (msg.type) {
      case "session_start":
        setSessionStats((prev) => ({
          ...prev,
          targetLanguage: msg.payload.target_language,
          cefrLevel: msg.payload.cefr_level,
          learnerName: msg.payload.learner_name,
        }));
        break;

      case "turn_result": {
        const t = msg.payload;
        setCurrentTurn(t);

        setTranscript((prev) => [
          ...prev,
          {
            turn: t.turn_number,
            learner: t.transcript,
            tutor: t.tutor_response_text,
            scores: {
              pronunciation: t.pronunciation_score,
              grammar: t.grammar_score,
              vocabulary: t.vocabulary_score,
              composite: t.composite_score,
            },
            action: t.difficulty_action,
          },
        ]);

        setSessionStats((prev) => ({
          ...prev,
          cefrLevel: t.cefr_level,
          lastCompositeScore: t.composite_score,
          lastAction: t.difficulty_action,
        }));

        // Auto-play tutor's TTS response
        if (t.tutor_audio_b64) {
          playBase64Audio(t.tutor_audio_b64);
        }
        break;
      }

      case "error":
        setError(msg.payload.message);
        break;

      default:
        break;
    }
  }, []);

  // ── Audio playback ────────────────────────────────────────────────────────

  const playBase64Audio = useCallback(async (b64) => {
    try {
      const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      const blob = new Blob([bytes], { type: "audio/mp3" });
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audio.onended = () => URL.revokeObjectURL(url);
      await audio.play();
    } catch (err) {
      console.error("Audio playback error:", err);
    }
  }, []);

  // ── Recording ─────────────────────────────────────────────────────────────

  const startRecording = useCallback(async () => {
    if (!isConnected) {
      setError("Not connected to session");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          sampleRate: 16000,
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
        },
      });

      const mimeType = MediaRecorder.isTypeSupported(AUDIO_CHUNK_MIME)
        ? AUDIO_CHUNK_MIME
        : "audio/webm";

      const recorder = new MediaRecorder(stream, { mimeType });
      mediaRecorderRef.current = recorder;
      audioChunksRef.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) audioChunksRef.current.push(e.data);
      };

      recorder.start(100); // Collect in 100ms chunks
      setIsRecording(true);
      setError(null);
    } catch (err) {
      setError(`Microphone access denied: ${err.message}`);
    }
  }, [isConnected]);

  const stopRecording = useCallback(() => {
    const recorder = mediaRecorderRef.current;
    if (!recorder || recorder.state === "inactive") return;

    recorder.onstop = async () => {
      const blob = new Blob(audioChunksRef.current, { type: "audio/webm" });
      const buffer = await blob.arrayBuffer();
      const b64 = btoa(String.fromCharCode(...new Uint8Array(buffer)));

      // Send to backend
      wsRef.current?.send(
        JSON.stringify({
          type: "audio_chunk",
          payload: { audio_b64: b64 },
        })
      );

      // Stop all tracks
      recorder.stream.getTracks().forEach((t) => t.stop());
      audioChunksRef.current = [];
    };

    recorder.stop();
    setIsRecording(false);
  }, []);

  // ── Session control ───────────────────────────────────────────────────────

  const startSession = useCallback(() => {
    connect();
  }, [connect]);

  const endSession = useCallback(() => {
    wsRef.current?.close();
    setIsConnected(false);
    setIsRecording(false);
  }, []);

  return {
    isConnected,
    isRecording,
    currentTurn,
    transcript,
    sessionStats,
    startSession,
    startRecording,
    stopRecording,
    endSession,
    error,
  };
}
