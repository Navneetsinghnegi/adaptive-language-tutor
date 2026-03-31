import { useState, useEffect, useRef, useCallback } from "react";
import { useTutorSession } from "./hooks/useTutorSession";
import { SessionSetup } from "./components/SessionSetup";
import { VoiceInterface } from "./components/VoiceInterface";
import { ScorePanel } from "./components/ScorePanel";
import { TranscriptPanel } from "./components/TranscriptPanel";
import { ProgressBar } from "./components/ProgressBar";

export default function App() {
  const [sessionId, setSessionId] = useState(null);
  const [learnerId, setLearnerId] = useState(() => localStorage.getItem("learnerId"));

  const {
    isConnected,
    isRecording,
    currentTurn,
    sessionStats,
    transcript,
    startSession,
    startRecording,
    stopRecording,
    endSession,
    error,
  } = useTutorSession(sessionId);

  const handleSessionStart = (newSessionId, newLearnerId) => {
    setSessionId(newSessionId);
    if (newLearnerId) {
      setLearnerId(newLearnerId);
      localStorage.setItem("learnerId", newLearnerId);
    }
  };

  if (!sessionId) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center p-4">
        <SessionSetup onStart={handleSessionStart} existingLearnerId={learnerId} />
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="bg-white border-b border-gray-200 px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 bg-indigo-600 rounded-lg flex items-center justify-center">
            <span className="text-white text-sm font-bold">VT</span>
          </div>
          <div>
            <h1 className="text-sm font-semibold text-gray-900">Voice Language Tutor</h1>
            <p className="text-xs text-gray-500">
              {sessionStats?.targetLanguage} · {sessionStats?.cefrLevel}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-4">
          <div className={`flex items-center gap-1.5 text-xs ${isConnected ? "text-green-600" : "text-gray-400"}`}>
            <span className={`w-1.5 h-1.5 rounded-full ${isConnected ? "bg-green-500" : "bg-gray-300"}`} />
            {isConnected ? "Connected" : "Disconnected"}
          </div>
          <button
            onClick={endSession}
            className="text-xs text-gray-500 hover:text-gray-700 border border-gray-300 rounded px-3 py-1"
          >
            End session
          </button>
        </div>
      </header>

      <div className="max-w-5xl mx-auto p-6 grid grid-cols-3 gap-6">
        {/* Main voice interface */}
        <div className="col-span-2 space-y-4">
          {sessionStats && (
            <ProgressBar
              composite={sessionStats.lastCompositeScore}
              action={sessionStats.lastAction}
              cefrLevel={sessionStats.cefrLevel}
            />
          )}

          <VoiceInterface
            isRecording={isRecording}
            isConnected={isConnected}
            onStartRecording={startRecording}
            onStopRecording={stopRecording}
            currentTurn={currentTurn}
            error={error}
          />

          <TranscriptPanel turns={transcript} />
        </div>

        {/* Scores sidebar */}
        <div className="col-span-1">
          <ScorePanel
            currentTurn={currentTurn}
            sessionStats={sessionStats}
          />
        </div>
      </div>
    </div>
  );
}
