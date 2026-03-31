/**
 * VoiceInterface — the main interaction component.
 * Shows a push-to-talk button, waveform indicator, and turn feedback.
 */
import { useEffect, useRef } from "react";

export function VoiceInterface({
  isRecording,
  isConnected,
  onStartRecording,
  onStopRecording,
  currentTurn,
  error,
}) {
  const canvasRef = useRef(null);
  const animFrameRef = useRef(null);

  // Draw a simple animated waveform when recording
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");

    let frame = 0;

    const draw = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (!isRecording) {
        // Idle flat line
        ctx.beginPath();
        ctx.moveTo(0, canvas.height / 2);
        ctx.lineTo(canvas.width, canvas.height / 2);
        ctx.strokeStyle = "#e5e7eb";
        ctx.lineWidth = 1.5;
        ctx.stroke();
        return;
      }

      // Animated waveform
      ctx.beginPath();
      const segments = 60;
      for (let i = 0; i <= segments; i++) {
        const x = (i / segments) * canvas.width;
        const noise = Math.sin(i * 0.4 + frame * 0.15) * 12
          + Math.sin(i * 0.9 + frame * 0.1) * 6
          + Math.sin(i * 0.2 + frame * 0.2) * 4;
        const y = canvas.height / 2 + noise;
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.strokeStyle = "#4f46e5";
      ctx.lineWidth = 2;
      ctx.stroke();

      frame++;
      animFrameRef.current = requestAnimationFrame(draw);
    };

    animFrameRef.current = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(animFrameRef.current);
  }, [isRecording]);

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-6 space-y-5">
      {/* Waveform */}
      <canvas
        ref={canvasRef}
        width={600}
        height={60}
        className="w-full h-14 rounded-lg bg-gray-50"
      />

      {/* Push-to-talk button */}
      <div className="flex flex-col items-center gap-3">
        <button
          onMouseDown={onStartRecording}
          onMouseUp={onStopRecording}
          onTouchStart={onStartRecording}
          onTouchEnd={onStopRecording}
          disabled={!isConnected}
          className={`
            w-20 h-20 rounded-full border-4 transition-all duration-150 select-none
            flex items-center justify-center text-sm font-medium
            ${isRecording
              ? "border-red-400 bg-red-50 scale-105 text-red-600"
              : isConnected
              ? "border-indigo-500 bg-white text-indigo-600 hover:bg-indigo-50 active:scale-95"
              : "border-gray-200 bg-gray-50 text-gray-400 cursor-not-allowed"
            }
          `}
        >
          {isRecording ? (
            <span className="flex flex-col items-center gap-0.5">
              <span className="w-4 h-4 bg-red-500 rounded-sm" />
              <span className="text-xs">Stop</span>
            </span>
          ) : (
            <span className="flex flex-col items-center gap-0.5">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
                <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
                <line x1="12" y1="19" x2="12" y2="23"/>
                <line x1="8" y1="23" x2="16" y2="23"/>
              </svg>
              <span className="text-xs">Hold</span>
            </span>
          )}
        </button>

        <p className="text-xs text-gray-400">
          {isRecording ? "Recording… release to send" : "Hold to speak"}
        </p>
      </div>

      {/* Error display */}
      {error && (
        <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-2.5 text-sm text-red-700">
          {error}
        </div>
      )}

      {/* Current turn feedback chips */}
      {currentTurn && (
        <div className="border-t border-gray-100 pt-4 space-y-2">
          <div className="flex items-center gap-2 flex-wrap">
            {currentTurn.difficulty_action === "level_up" && (
              <span className="bg-green-100 text-green-800 text-xs font-medium px-2.5 py-1 rounded-full">
                Level up!
              </span>
            )}
            {currentTurn.difficulty_action === "drill" && (
              <span className="bg-amber-100 text-amber-800 text-xs font-medium px-2.5 py-1 rounded-full">
                Practising weak area
              </span>
            )}
            <ScorePill label="Pronunciation" value={currentTurn.pronunciation_score} />
            <ScorePill label="Grammar" value={currentTurn.grammar_score} />
            <ScorePill label="Vocabulary" value={currentTurn.vocabulary_score} />
          </div>

          {currentTurn.tutor_response_text && (
            <div className="bg-indigo-50 rounded-lg px-4 py-3 text-sm text-indigo-900">
              <span className="font-medium text-indigo-600 text-xs block mb-1">Tutor</span>
              {currentTurn.tutor_response_text}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function ScorePill({ label, value }) {
  if (value == null) return null;
  const pct = Math.round(value * 100);
  const color =
    pct >= 85 ? "bg-green-100 text-green-800" :
    pct >= 65 ? "bg-amber-100 text-amber-800" :
    "bg-red-100 text-red-800";

  return (
    <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${color}`}>
      {label} {pct}%
    </span>
  );
}
