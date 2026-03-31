/**
 * ScorePanel — sidebar showing rolling scores and session stats.
 */
export function ScorePanel({ currentTurn, sessionStats }) {
  return (
    <div className="space-y-4">
      <div className="bg-white rounded-xl border border-gray-200 p-4">
        <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-3">
          This turn
        </h3>
        {currentTurn ? (
          <div className="space-y-3">
            <ScoreBar label="Pronunciation" value={currentTurn.pronunciation_score} />
            <ScoreBar label="Grammar" value={currentTurn.grammar_score} />
            <ScoreBar label="Vocabulary" value={currentTurn.vocabulary_score} />
            <div className="border-t border-gray-100 pt-3">
              <ScoreBar label="Overall" value={currentTurn.composite_score} bold />
            </div>
            {currentTurn.pronunciation_feedback && (
              <FeedbackItem text={currentTurn.pronunciation_feedback} />
            )}
            {currentTurn.grammar_feedback && (
              <FeedbackItem text={currentTurn.grammar_feedback} />
            )}
          </div>
        ) : (
          <p className="text-xs text-gray-400">Scores will appear after your first turn.</p>
        )}
      </div>

      {sessionStats && (
        <div className="bg-white rounded-xl border border-gray-200 p-4">
          <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-3">
            Session
          </h3>
          <div className="grid grid-cols-2 gap-3">
            <StatCard label="Level" value={sessionStats.cefrLevel} />
            <StatCard label="Language" value={sessionStats.targetLanguage?.toUpperCase()} />
          </div>
        </div>
      )}
    </div>
  );
}

function ScoreBar({ label, value, bold }) {
  if (value == null) return null;
  const pct = Math.round(value * 100);
  const fill =
    pct >= 85 ? "bg-green-500" :
    pct >= 65 ? "bg-amber-400" :
    "bg-red-400";

  return (
    <div>
      <div className="flex justify-between mb-1">
        <span className={`text-xs ${bold ? "font-semibold text-gray-700" : "text-gray-500"}`}>{label}</span>
        <span className={`text-xs ${bold ? "font-semibold text-gray-700" : "text-gray-500"}`}>{pct}%</span>
      </div>
      <div className="h-1.5 bg-gray-100 rounded-full">
        <div
          className={`h-1.5 rounded-full transition-all duration-500 ${fill}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

function FeedbackItem({ text }) {
  return (
    <p className="text-xs text-gray-500 leading-relaxed border-l-2 border-indigo-200 pl-2">
      {text}
    </p>
  );
}

function StatCard({ label, value }) {
  return (
    <div className="bg-gray-50 rounded-lg p-3 text-center">
      <p className="text-xs text-gray-400 mb-0.5">{label}</p>
      <p className="text-sm font-semibold text-gray-800">{value || "—"}</p>
    </div>
  );
}


/**
 * TranscriptPanel — scrolling conversation history.
 */
export function TranscriptPanel({ turns }) {
  if (!turns?.length) {
    return (
      <div className="bg-white rounded-xl border border-gray-200 p-6 text-center">
        <p className="text-sm text-gray-400">Your conversation will appear here.</p>
      </div>
    );
  }

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-4 space-y-4 max-h-80 overflow-y-auto">
      {turns.map((t) => (
        <div key={t.turn} className="space-y-2">
          <div className="flex justify-end">
            <div className="bg-indigo-600 text-white text-sm rounded-xl rounded-tr-sm px-3 py-2 max-w-xs">
              {t.learner}
            </div>
          </div>
          {t.tutor && (
            <div className="flex justify-start">
              <div className="bg-gray-100 text-gray-800 text-sm rounded-xl rounded-tl-sm px-3 py-2 max-w-xs">
                {t.tutor}
              </div>
            </div>
          )}
        </div>
      ))}
    </div>
  );
}


/**
 * ProgressBar — shows CEFR level and last action badge.
 */
export function ProgressBar({ composite, action, cefrLevel }) {
  const LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"];
  const idx = LEVELS.indexOf(cefrLevel);

  return (
    <div className="bg-white rounded-xl border border-gray-200 px-4 py-3 flex items-center gap-4">
      <div className="flex gap-1">
        {LEVELS.map((l, i) => (
          <div
            key={l}
            className={`h-2 w-8 rounded-full transition-colors ${
              i < idx ? "bg-indigo-500" : i === idx ? "bg-indigo-400" : "bg-gray-200"
            }`}
          />
        ))}
      </div>
      <span className="text-xs font-semibold text-gray-700">{cefrLevel || "A2"}</span>
      {action === "level_up" && (
        <span className="ml-auto text-xs bg-green-100 text-green-800 px-2 py-0.5 rounded-full font-medium">
          Levelling up
        </span>
      )}
      {action === "drill" && (
        <span className="ml-auto text-xs bg-amber-100 text-amber-800 px-2 py-0.5 rounded-full font-medium">
          Drilling weak area
        </span>
      )}
    </div>
  );
}


/**
 * SessionSetup — language and level picker before session starts.
 */
export function SessionSetup({ onStart, existingLearnerId }) {
  const LANGUAGES = [
    { code: "es", name: "Spanish" },
    { code: "fr", name: "French" },
    { code: "de", name: "German" },
    { code: "it", name: "Italian" },
    { code: "pt", name: "Portuguese" },
    { code: "ja", name: "Japanese" },
  ];
  const LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"];
  const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

  const handleSubmit = async (e) => {
    e.preventDefault();
    const form = new FormData(e.target);

    try {
      let learnerId = existingLearnerId;

      if (!learnerId) {
        const res = await fetch(`${API_BASE}/learners`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: form.get("name"),
            email: form.get("email"),
            native_language: "en",
            target_language: form.get("language"),
            cefr_level: form.get("level"),
          }),
        });
        const learner = await res.json();
        learnerId = learner.id;
      }

      const sessionRes = await fetch(`${API_BASE}/sessions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ learner_id: learnerId, target_language: form.get("language") }),
      });
      const session = await sessionRes.json();

      onStart(session.id, learnerId);
    } catch (err) {
      alert(`Failed to start session: ${err.message}`);
    }
  };

  return (
    <div className="bg-white rounded-2xl border border-gray-200 shadow-sm p-8 w-full max-w-md">
      <div className="mb-6">
        <div className="w-10 h-10 bg-indigo-600 rounded-xl mb-4 flex items-center justify-center">
          <span className="text-white font-bold">VT</span>
        </div>
        <h1 className="text-xl font-semibold text-gray-900">Voice Language Tutor</h1>
        <p className="text-sm text-gray-500 mt-1">
          Adaptive AI tutor — speaks with you, corrects you in real time.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="space-y-4">
        {!existingLearnerId && (
          <>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Name</label>
              <input name="name" required placeholder="Your name"
                className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500" />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Email</label>
              <input name="email" type="email" required placeholder="you@example.com"
                className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500" />
            </div>
          </>
        )}

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Language to learn</label>
          <select name="language" defaultValue="es"
            className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500">
            {LANGUAGES.map((l) => (
              <option key={l.code} value={l.code}>{l.name}</option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Current level</label>
          <div className="grid grid-cols-6 gap-1.5">
            {LEVELS.map((l) => (
              <label key={l} className="cursor-pointer">
                <input type="radio" name="level" value={l} defaultChecked={l === "A2"} className="sr-only peer" />
                <div className="text-center text-xs py-2 rounded-lg border border-gray-200 peer-checked:border-indigo-500 peer-checked:bg-indigo-50 peer-checked:text-indigo-700 text-gray-500 hover:border-gray-300">
                  {l}
                </div>
              </label>
            ))}
          </div>
        </div>

        <button type="submit"
          className="w-full bg-indigo-600 text-white rounded-lg py-2.5 text-sm font-medium hover:bg-indigo-700 active:scale-[0.99] transition-all mt-2">
          Start session
        </button>
      </form>
    </div>
  );
}
