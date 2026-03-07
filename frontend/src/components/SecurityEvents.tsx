import { motion } from 'framer-motion'
import {
  ExclamationTriangleIcon,
  ShieldCheckIcon,
  ClockIcon,
  InformationCircleIcon,
} from '@heroicons/react/24/outline'

interface SecurityEventsProps {
  data: any
}

const SEVERITY_CONFIGS = {
  high: {
    color: '#f87171',
    bg: 'rgba(239,68,68,0.08)',
    border: 'rgba(239,68,68,0.25)',
    icon: ExclamationTriangleIcon,
    label: 'HIGH',
  },
  medium: {
    color: '#fbbf24',
    bg: 'rgba(245,158,11,0.08)',
    border: 'rgba(245,158,11,0.25)',
    icon: ExclamationTriangleIcon,
    label: 'MED',
  },
  low: {
    color: '#22d3ee',
    bg: 'rgba(6,182,212,0.08)',
    border: 'rgba(6,182,212,0.25)',
    icon: InformationCircleIcon,
    label: 'LOW',
  },
  default: {
    color: '#94a3b8',
    bg: 'rgba(148,163,184,0.06)',
    border: 'rgba(148,163,184,0.15)',
    icon: InformationCircleIcon,
    label: 'INFO',
  },
}

const EVENT_LABELS: Record<string, string> = {
  high_anomaly: 'High Anomaly Detected',
  quarantine: 'Client Quarantined',
  reputation_drop: 'Reputation Decreased',
  attack_detected: 'Attack Detected',
  system_alert: 'System Alert',
  client_disconnected: 'Client Disconnected',
  model_poisoning: 'Model Poisoning Attempt',
}

export default function SecurityEvents({ data }: SecurityEventsProps) {
  const events = data?.metrics?.security_events || []
  const recent = [...events].slice(-10).reverse()

  const getSeverity = (s: string) =>
    SEVERITY_CONFIGS[s as keyof typeof SEVERITY_CONFIGS] || SEVERITY_CONFIGS.default

  const formatTime = (ts: string) => {
    try {
      return new Date(ts).toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' })
    } catch { return '—' }
  }

  const counts = {
    high: events.filter((e: any) => e.severity === 'high').length,
    medium: events.filter((e: any) => e.severity === 'medium').length,
    low: events.filter((e: any) => e.severity === 'low').length,
  }

  return (
    <div className="rounded-2xl p-6" style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.07)' }}>
      {/* Header */}
      <div className="flex items-center justify-between mb-5">
        <h3 className="text-base font-semibold text-slate-200 flex items-center gap-2">
          <ShieldCheckIcon className="h-5 w-5 text-cyber-400" />
          Security Events
        </h3>
        <div className="flex items-center gap-1.5 text-xs text-slate-500">
          <ClockIcon className="h-3.5 w-3.5" />
          Last 10 events
        </div>
      </div>

      {/* Summary stat pills */}
      {events.length > 0 && (
        <div className="flex gap-2 mb-4">
          {[
            { label: 'High', count: counts.high, color: '#f87171', bg: 'rgba(239,68,68,0.1)', border: 'rgba(239,68,68,0.25)' },
            { label: 'Medium', count: counts.medium, color: '#fbbf24', bg: 'rgba(245,158,11,0.1)', border: 'rgba(245,158,11,0.25)' },
            { label: 'Low', count: counts.low, color: '#22d3ee', bg: 'rgba(6,182,212,0.1)', border: 'rgba(6,182,212,0.25)' },
          ].map(s => (
            <div key={s.label} className="flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold"
              style={{ background: s.bg, border: `1px solid ${s.border}`, color: s.color }}>
              <span className="text-base font-bold">{s.count}</span> {s.label}
            </div>
          ))}
        </div>
      )}

      {/* Event feed */}
      {recent.length === 0 ? (
        <div className="text-center py-12">
          <div className="flex justify-center mb-4">
            <div className="p-4 rounded-2xl" style={{ background: 'rgba(34,197,94,0.1)', border: '1px solid rgba(34,197,94,0.2)' }}>
              <ShieldCheckIcon className="h-10 w-10 text-green-400" />
            </div>
          </div>
          <h4 className="text-sm font-semibold text-slate-200 mb-1">All Clear</h4>
          <p className="text-xs text-slate-500">No security events detected. System is secure.</p>
        </div>
      ) : (
        <div className="space-y-2 max-h-80 overflow-y-auto scrollbar-thin pr-1">
          {recent.map((event: any, i: number) => {
            const cfg = getSeverity(event.severity)
            const Icon = cfg.icon
            return (
              <motion.div
                key={`${event.timestamp}-${i}`}
                initial={{ opacity: 0, x: -15 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: i * 0.04 }}
                className="flex items-start gap-3 p-3.5 rounded-xl"
                style={{ background: cfg.bg, border: `1px solid ${cfg.border}` }}
              >
                {/* Icon */}
                <div className="flex-shrink-0 p-1.5 rounded-lg" style={{ background: `${cfg.color}18` }}>
                  <Icon className="h-4 w-4" style={{ color: cfg.color }} />
                </div>

                {/* Content */}
                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between gap-2 mb-1">
                    <h4 className="text-xs font-semibold truncate" style={{ color: cfg.color }}>
                      {EVENT_LABELS[event.event_type] || event.event_type?.replace(/_/g, ' ').toUpperCase()}
                    </h4>
                    <div className="flex items-center gap-2 flex-shrink-0">
                      <span className="text-[10px] font-bold px-1.5 py-0.5 rounded"
                        style={{ background: `${cfg.color}20`, color: cfg.color }}>
                        {cfg.label}
                      </span>
                      <span className="text-[10px] text-slate-600 font-mono">
                        {formatTime(event.timestamp)}
                      </span>
                    </div>
                  </div>
                  {event.description && (
                    <p className="text-xs text-slate-400 mb-1.5 line-clamp-2">{event.description}</p>
                  )}
                  <div className="flex flex-wrap gap-x-3 text-[10px] text-slate-600">
                    {event.client_id && (
                      <span>Client: <span className="font-mono text-slate-400">{event.client_id}</span></span>
                    )}
                    {event.anomaly_score !== undefined && (
                      <span>Score: <span className="font-mono" style={{ color: cfg.color }}>
                        {event.anomaly_score.toFixed(3)}
                      </span></span>
                    )}
                  </div>
                </div>
              </motion.div>
            )
          })}
        </div>
      )}
    </div>
  )
}