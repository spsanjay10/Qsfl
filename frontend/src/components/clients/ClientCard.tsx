import { motion } from 'framer-motion'
import { Fragment } from 'react'
import { Menu, Transition } from '@headlessui/react'
import {
  EyeIcon,
  TrashIcon,
  MapPinIcon,
  ShieldCheckIcon,
  ExclamationTriangleIcon,
  SignalIcon,
  ClockIcon,
  EllipsisVerticalIcon,
} from '@heroicons/react/24/outline'

import { cn } from '@/utils/cn'
import { useAuth } from '@/hooks/useAuth'

interface ClientCardProps {
  clientId: string
  client: any
  onView: () => void
  onDelete: () => void
}

const TYPE_CONFIGS = {
  honest: {
    label: 'Honest',
    icon: ShieldCheckIcon,
    iconColor: '#4ade80',
    iconBg: 'rgba(34,197,94,0.12)',
    borderColor: 'rgba(34,197,94,0.25)',
    glowColor: 'rgba(34,197,94,0.12)',
    badgeBg: 'rgba(34,197,94,0.1)',
    badgeBorder: 'rgba(34,197,94,0.3)',
    badgeText: '#4ade80',
  },
  suspicious: {
    label: 'Suspicious',
    icon: ExclamationTriangleIcon,
    iconColor: '#fbbf24',
    iconBg: 'rgba(245,158,11,0.12)',
    borderColor: 'rgba(245,158,11,0.3)',
    glowColor: 'rgba(245,158,11,0.08)',
    badgeBg: 'rgba(245,158,11,0.1)',
    badgeBorder: 'rgba(245,158,11,0.35)',
    badgeText: '#fbbf24',
  },
  malicious: {
    label: 'Malicious',
    icon: ExclamationTriangleIcon,
    iconColor: '#f87171',
    iconBg: 'rgba(239,68,68,0.12)',
    borderColor: 'rgba(239,68,68,0.3)',
    glowColor: 'rgba(239,68,68,0.08)',
    badgeBg: 'rgba(239,68,68,0.1)',
    badgeBorder: 'rgba(239,68,68,0.35)',
    badgeText: '#f87171',
  },
}

const formatLastSeen = (lastUpdate: string | null) => {
  if (!lastUpdate) return 'Never'
  const diffMs = Date.now() - new Date(lastUpdate).getTime()
  const mins = Math.floor(diffMs / 60000)
  if (mins < 1) return 'Just now'
  if (mins < 60) return `${mins}m ago`
  if (mins < 1440) return `${Math.floor(mins / 60)}h ago`
  return `${Math.floor(mins / 1440)}d ago`
}

export default function ClientCard({ clientId, client, onView, onDelete }: ClientCardProps) {
  const { user } = useAuth()
  const canDelete = user?.permissions.includes('admin') || user?.permissions.includes('manage_clients')

  const cfg = TYPE_CONFIGS[client.type as keyof typeof TYPE_CONFIGS] || TYPE_CONFIGS.honest
  const TypeIcon = cfg.icon

  const reputationColor = client.reputation >= 0.8 ? '#4ade80' : client.reputation >= 0.5 ? '#fbbf24' : '#f87171'
  const anomalyColor = client.last_anomaly_score <= 0.3 ? '#4ade80' : client.last_anomaly_score <= 0.6 ? '#fbbf24' : '#f87171'

  return (
    <motion.div
      whileHover={{ y: -3, boxShadow: `0 12px 40px rgba(0,0,0,0.5), 0 0 20px ${cfg.glowColor}` }}
      transition={{ duration: 0.2 }}
      className="relative rounded-2xl overflow-hidden cursor-pointer"
      style={{
        background: 'rgba(255,255,255,0.03)',
        border: `1px solid ${cfg.borderColor}`,
        borderLeft: `3px solid ${cfg.iconColor}`,
      }}
      onClick={onView}
    >
      {/* Top shimmer accent */}
      <div className="absolute top-0 left-0 right-0 h-px"
        style={{ background: `linear-gradient(90deg, ${cfg.iconColor}80, transparent)` }} />

      <div className="p-5">
        {/* Header row */}
        <div className="flex items-start justify-between mb-4">
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl" style={{ background: cfg.iconBg }}>
              <TypeIcon className="h-5 w-5" style={{ color: cfg.iconColor }} />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-slate-100 truncate max-w-[140px]">{clientId}</h3>
              <div className="flex items-center gap-2 mt-0.5">
                <span
                  className="text-xs font-semibold px-2 py-0.5 rounded-full"
                  style={{ background: cfg.badgeBg, border: `1px solid ${cfg.badgeBorder}`, color: cfg.badgeText }}
                >
                  {cfg.label}
                </span>
                {client.quarantined && (
                  <span className="text-xs font-medium px-2 py-0.5 rounded-full"
                    style={{ background: 'rgba(249,115,22,0.12)', border: '1px solid rgba(249,115,22,0.3)', color: '#fb923c' }}>
                    Quarantined
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Status dot + menu */}
          <div className="flex items-center gap-2">
            <div className={cn(
              'w-2 h-2 rounded-full',
              client.quarantined ? 'bg-orange-400' : client.status === 'active' ? 'bg-green-400 animate-pulse' : 'bg-slate-500'
            )} />
            <Menu as="div" className="relative" onClick={e => e.stopPropagation()}>
              <Menu.Button className="p-1 rounded-lg text-slate-500 hover:text-slate-300 hover:bg-white/5 transition-colors">
                <EllipsisVerticalIcon className="h-4 w-4" />
              </Menu.Button>
              <Transition as={Fragment}
                enter="transition ease-out duration-100" enterFrom="opacity-0 scale-95" enterTo="opacity-100 scale-100"
                leave="transition ease-in duration-75" leaveFrom="opacity-100 scale-100" leaveTo="opacity-0 scale-95"
              >
                <Menu.Items className="absolute right-0 z-20 mt-1 w-44 origin-top-right rounded-xl py-1.5 focus:outline-none"
                  style={{ background: '#0d1424', border: '1px solid rgba(255,255,255,0.1)', boxShadow: '0 20px 50px rgba(0,0,0,0.5)' }}
                >
                  <Menu.Item>
                    {({ active }) => (
                      <button onClick={onView}
                        className={cn('flex items-center w-full px-3 py-2 text-sm gap-2 transition-colors', active ? 'text-white bg-white/5' : 'text-slate-400')}>
                        <EyeIcon className="h-4 w-4" /> View Details
                      </button>
                    )}
                  </Menu.Item>
                  {canDelete && (
                    <Menu.Item>
                      {({ active }) => (
                        <button onClick={onDelete}
                          className={cn('flex items-center w-full px-3 py-2 text-sm gap-2 transition-colors', active ? 'text-red-300 bg-red-500/10' : 'text-red-400')}>
                          <TrashIcon className="h-4 w-4" /> Delete
                        </button>
                      )}
                    </Menu.Item>
                  )}
                </Menu.Items>
              </Transition>
            </Menu>
          </div>
        </div>

        {/* Location */}
        {client.location && (
          <div className="flex items-center gap-1.5 text-xs text-slate-500 mb-4">
            <MapPinIcon className="h-3.5 w-3.5" />
            <span>{client.location.city}, {client.location.country}</span>
          </div>
        )}

        {/* Progress bars */}
        <div className="space-y-3 mb-4">
          {/* Reputation */}
          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-500">Reputation</span>
              <span className="font-semibold" style={{ color: reputationColor }}>
                {(client.reputation * 100).toFixed(0)}%
              </span>
            </div>
            <div className="h-1.5 rounded-full" style={{ background: 'rgba(255,255,255,0.07)' }}>
              <div className="h-1.5 rounded-full transition-all duration-500"
                style={{ width: `${client.reputation * 100}%`, background: reputationColor, boxShadow: `0 0 6px ${reputationColor}60` }} />
            </div>
          </div>
          {/* Anomaly */}
          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-500">Anomaly Score</span>
              <span className="font-semibold" style={{ color: anomalyColor }}>
                {(client.last_anomaly_score * 100).toFixed(0)}%
              </span>
            </div>
            <div className="h-1.5 rounded-full" style={{ background: 'rgba(255,255,255,0.07)' }}>
              <div className="h-1.5 rounded-full transition-all duration-500"
                style={{ width: `${client.last_anomaly_score * 100}%`, background: anomalyColor, boxShadow: `0 0 6px ${anomalyColor}60` }} />
            </div>
          </div>
        </div>

        {/* Stats row */}
        <div className="grid grid-cols-3 gap-2 text-center mb-4">
          {[
            { label: 'Updates', value: client.updates_sent || 0 },
            { label: 'Accuracy', value: client.model_accuracy ? `${(client.model_accuracy * 100).toFixed(1)}%` : 'N/A' },
            { label: 'Round', value: client.last_round || 0 },
          ].map(stat => (
            <div key={stat.label} className="rounded-lg py-2" style={{ background: 'rgba(255,255,255,0.03)' }}>
              <p className="text-sm font-bold text-slate-200">{stat.value}</p>
              <p className="text-[10px] text-slate-500 mt-0.5">{stat.label}</p>
            </div>
          ))}
        </div>

        {/* Footer */}
        <div className="pt-3 flex items-center justify-between text-xs text-slate-600"
          style={{ borderTop: '1px solid rgba(255,255,255,0.06)' }}>
          <div className="flex items-center gap-1">
            <ClockIcon className="h-3 w-3" />
            <span>Last seen {formatLastSeen(client.last_update)}</span>
          </div>
          <div className="flex items-center gap-1">
            <SignalIcon className="h-3 w-3" />
            <span>Round {client.last_round || 0}</span>
          </div>
        </div>
      </div>
    </motion.div>
  )
}