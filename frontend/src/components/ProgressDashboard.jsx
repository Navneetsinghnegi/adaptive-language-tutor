/**
 * ProgressDashboard
 *
 * Full learner progress view — shown when a user clicks "My Progress".
 * Displays:
 *   - CEFR level timeline
 *   - Score trends across last N sessions
 *   - Weak phoneme heatmap
 *   - Grammar pattern frequency bars
 *   - Known/avoided word counters
 *   - Upcoming curriculum items
 */
import { useEffect, useState } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

const CEFR_LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"];
const CEFR_COLORS = {
  A1: "bg-slate-400",
  A2: "bg-blue-400",
  B1: "bg-indigo-400",
  B2: "bg-violet-400",
  C1: "bg-purple-500",
  C2: "bg-fuchsia-500",
};

export function ProgressDashboard({ learnerId, onClose }) {
  const [profile, setProfile] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!learnerId) return;
    fetch(`${API_BASE}/v1/learners/${learnerId}/profile`)
      .then((r) => {
        if (!r.ok) throw new Error("Failed to load profile");
        return r.json();
      })
      .then((data) => {
        setProfile(data);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.message);
        setLoading(false);
      });
  }, [learnerId]);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-sm text-gray-400">Loading your progress...</div>
      </div>
    );
  }

  if (error || !profile) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-sm text-red-500">{error || "Could not load profile"}</div>
      </div>
    );
  }

  const { learner, weak_phonemes, weak_grammar_patterns,
          known_word_count, avoided_word_count,
          next_curriculum_items, recent_sessions } = profile;

  const cefrIdx = CEFR_LEVELS.indexOf(learner.cefr_level);

  return (
    <div className="max-w-3xl mx-auto space-y-6 py-4">

      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold text-gray-900">{learner.name}</h2>
          <p className="text-sm text-gray-500">
            {learner.target_language.toUpperCase()} · {learner.total_session_minutes} min total
            · {learner.streak_days} day streak
          </p>
        </div>
        {onClose && (
          <button onClick={onClose} className="text-sm text-gray-400 hover:text-gray-600">
            ← Back
          </button>
        )}
      </div>

      {/* CEFR Level tracker */}
      <div className="bg-white rounded-xl border border-gray-200 p-5">
        <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-4">
          CEFR level
        </h3>
        <div className="flex items-center gap-1">
          {CEFR_LEVELS.map((level, i) => (
            <div key={level} className="flex-1 flex flex-col items-center gap-1.5">
              <div
                className={`w-full h-3 rounded-full transition-all ${
                  i < cefrIdx
                    ? "bg-indigo-500"
                    : i === cefrIdx
                    ? "bg-indigo-400 ring-2 ring-indigo-300 ring-offset-1"
                    : "bg-gray-100"
                }`}
              />
              <span className={`text-xs font-medium ${
                i === cefrIdx ? "text-indigo-600" : "text-gray-400"
              }`}>
                {level}
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* Stats row */}
      <div className="grid grid-cols-3 gap-4">
        <StatCard label="Known words" value={known_word_count} color="text-green-600" />
        <StatCard label="Words to learn" value={avoided_word_count} color="text-amber-600" />
        <StatCard label="Sessions" value={recent_sessions.length} color="text-indigo-600" />
      </div>

      {/* Weak phonemes */}
      {weak_phonemes.length > 0 && (
        <div className="bg-white rounded-xl border border-gray-200 p-5">
          <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-4">
            Pronunciation — weak areas
          </h3>
          <div className="space-y-3">
            {weak_phonemes.map((p) => (
              <div key={p.phoneme}>
                <div className="flex justify-between mb-1">
                  <span className="text-sm font-mono text-gray-700">/{p.phoneme}/</span>
                  <span className="text-xs text-gray-500">
                    {Math.round(p.score * 100)}% · {p.samples} samples
                  </span>
                </div>
                <div className="h-1.5 bg-gray-100 rounded-full">
                  <div
                    className={`h-1.5 rounded-full ${
                      p.score >= 0.65 ? "bg-amber-400" : "bg-red-400"
                    }`}
                    style={{ width: `${Math.round(p.score * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Grammar patterns */}
      {weak_grammar_patterns.length > 0 && (
        <div className="bg-white rounded-xl border border-gray-200 p-5">
          <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-4">
            Grammar — recurring issues
          </h3>
          <div className="space-y-2">
            {weak_grammar_patterns.map((p) => (
              <div key={p.pattern} className="flex items-center gap-3">
                <div className="flex-1">
                  <span className="text-sm text-gray-700">
                    {formatPatternName(p.pattern)}
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  {Array.from({ length: Math.min(p.count, 8) }).map((_, i) => (
                    <div
                      key={i}
                      className={`w-2 h-4 rounded-sm ${
                        p.count >= 6 ? "bg-red-400" :
                        p.count >= 3 ? "bg-amber-400" : "bg-gray-300"
                      }`}
                    />
                  ))}
                  <span className="text-xs text-gray-400 ml-1">{p.count}×</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Curriculum queue */}
      {next_curriculum_items.length > 0 && (
        <div className="bg-white rounded-xl border border-gray-200 p-5">
          <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-4">
            Up next
          </h3>
          <ol className="space-y-2">
            {next_curriculum_items.map((item, i) => (
              <li key={item.id || i} className="flex items-start gap-3">
                <span className="flex-shrink-0 w-5 h-5 rounded-full bg-indigo-100 text-indigo-700
                                 text-xs font-semibold flex items-center justify-center mt-0.5">
                  {i + 1}
                </span>
                <div>
                  <span className="text-sm text-gray-800">{item.content}</span>
                  <span className="ml-2 text-xs text-gray-400 capitalize">{item.type}</span>
                </div>
              </li>
            ))}
          </ol>
        </div>
      )}

      {/* Recent sessions */}
      {recent_sessions.length > 0 && (
        <div className="bg-white rounded-xl border border-gray-200 p-5">
          <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-4">
            Recent sessions
          </h3>
          <div className="space-y-2">
            {recent_sessions.map((s) => (
              <div
                key={s.id}
                className="flex items-center justify-between py-2 border-b border-gray-50 last:border-0"
              >
                <div className="text-sm text-gray-700">
                  {new Date(s.started_at).toLocaleDateString("en-GB", {
                    day: "numeric", month: "short",
                  })}
                </div>
                <div className="flex items-center gap-4 text-xs text-gray-500">
                  <span>{s.turns} turns</span>
                  {s.avg_pronunciation_score && (
                    <span>Pron {Math.round(s.avg_pronunciation_score * 100)}%</span>
                  )}
                  <div className="flex items-center gap-1">
                    <span className="text-gray-400">{s.cefr_level_at_start}</span>
                    {s.cefr_level_at_end && s.cefr_level_at_end !== s.cefr_level_at_start && (
                      <>
                        <span className="text-gray-300">→</span>
                        <span className="text-green-600 font-medium">{s.cefr_level_at_end}</span>
                      </>
                    )}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function StatCard({ label, value, color }) {
  return (
    <div className="bg-gray-50 rounded-xl p-4 text-center">
      <p className={`text-2xl font-semibold ${color}`}>{value}</p>
      <p className="text-xs text-gray-500 mt-1">{label}</p>
    </div>
  );
}

function formatPatternName(pattern) {
  return pattern
    .split("_")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

export default ProgressDashboard;
