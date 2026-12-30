import { useState } from 'react'
import { api } from '../api'

export default function RetentionPlan({ employee }) {
  const [plan, setPlan] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notes, setNotes] = useState('')

  const draft = async () => {
    setBusy(true); setError('')
    try {
      const r = await api.suggestPlan(employee, notes)
      setPlan({ source: r.source, items: r.suggestions.map((s) => ({
        title: `${s.action} (${s.factor})`, text: s.note ? `${s.action}: ${s.note}` : s.action,
      })) })
    } catch { setPlan(null); setError('Suggestion unavailable') }
    setBusy(false)
  }
  const edit = (i, text) => setPlan({ ...plan, items: plan.items.map((x, j) => (j === i ? { ...x, text } : x)) })
  const remove = (i) => setPlan({ ...plan, items: plan.items.filter((_, j) => j !== i) })

  return (
    <div>
      <h3>Retention plan</h3>
      <label className="small">Manager notes (made-up only)
        <textarea rows={3} maxLength={500} style={{ width: '100%' }} value={notes} onChange={(e) => setNotes(e.target.value)} />
      </label>
      <button className="chip" onClick={draft} disabled={busy}>{busy ? 'Drafting…' : 'Draft retention plan'}</button>
      {error && <p className="error">{error}</p>}
      {plan && <p className="muted small">{plan.source === 'ai' ? 'AI draft. Check it before using.' : 'Suggestion unavailable. Showing standard suggestions.'}</p>}
      {plan?.items.map((s, i) => (
        <div key={s.title}>
          <label className="small">{s.title}
            <textarea rows={3} style={{ width: '100%' }} value={s.text} onChange={(e) => edit(i, e.target.value)} />
          </label>
          <button className="chip" onClick={() => remove(i)}>Remove</button>
        </div>
      ))}
    </div>
  )
}
