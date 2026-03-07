import { useState } from 'react'
import { motion } from 'framer-motion'
import {
  CogIcon as _CogIcon,
  ShieldCheckIcon as _ShieldCheckIcon,
  ServerIcon,
  BellIcon as _BellIcon,
  UserIcon,
  KeyIcon,
  ArrowPathIcon,
  CheckIcon,
} from '@heroicons/react/24/outline'

import PageHeader from '@/components/ui/PageHeader'
import { useAuth } from '@/hooks/useAuth'
import toast from 'react-hot-toast'

const container = {
  hidden: { opacity: 0 },
  visible: { opacity: 1, transition: { staggerChildren: 0.07 } },
}
const item = {
  hidden: { y: 16, opacity: 0 },
  visible: { y: 0, opacity: 1, transition: { type: 'spring', stiffness: 120 } },
}

function SettingsCard({ title, icon: Icon, iconColor, children }: {
  title: string
  icon: React.ComponentType<{ className?: string; style?: React.CSSProperties }>
  iconColor: string
  children: React.ReactNode
}) {
  return (
    <div className="rounded-2xl p-6" style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.07)' }}>
      <div className="flex items-center gap-3 mb-5">
        <div className="p-2 rounded-xl" style={{ background: `${iconColor}18` }}>
          <Icon className="h-4.5 w-4.5 h-[18px] w-[18px]" style={{ color: iconColor }} />
        </div>
        <h3 className="text-sm font-semibold text-slate-200">{title}</h3>
      </div>
      {children}
    </div>
  )
}

function ToggleSetting({ label, description, defaultOn = false }: { label: string; description: string; defaultOn?: boolean }) {
  const [on, setOn] = useState(defaultOn)
  return (
    <div className="flex items-start justify-between py-3" style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
      <div className="flex-1 mr-4">
        <p className="text-xs font-medium text-slate-200">{label}</p>
        <p className="text-[10px] text-slate-500 mt-0.5">{description}</p>
      </div>
      <button
        onClick={() => setOn(!on)}
        className="relative inline-flex h-5 w-9 flex-shrink-0 rounded-full transition-colors duration-200"
        style={{ background: on ? '#06b6d4' : 'rgba(255,255,255,0.1)', boxShadow: on ? '0 0 10px rgba(6,182,212,0.4)' : 'none' }}
      >
        <span className={`inline-block h-4 w-4 rounded-full bg-white shadow transform transition-transform duration-200 mt-0.5 ${on ? 'translate-x-4' : 'translate-x-0.5'}`} />
      </button>
    </div>
  )
}

export default function Settings() {
  const { user } = useAuth()
  const [backendUrl, setBackendUrl] = useState('http://localhost:5000')
  const [rounds, setRounds] = useState('30')
  const [threshold, setThreshold] = useState('0.7')

  const handleSave = () => {
    toast.success('Settings saved successfully')
  }

  return (
    <motion.div variants={container} initial="hidden" animate="visible" className="space-y-6">
      {/* Header */}
      <motion.div variants={item}>
        <PageHeader
          title="Settings"
          description="Configure system parameters, security thresholds & preferences"
        >
          <button onClick={handleSave} className="flex items-center gap-2 btn-primary">
            <CheckIcon className="h-4 w-4" />
            Save Changes
          </button>
        </PageHeader>
      </motion.div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Profile */}
        <motion.div variants={item}>
          <SettingsCard title="User Profile" icon={UserIcon} iconColor="#22d3ee">
            <div className="flex items-center gap-4 mb-5">
              <div className="flex h-14 w-14 items-center justify-center rounded-2xl text-lg font-bold text-white"
                style={{ background: 'linear-gradient(135deg, #0891b2, #7c3aed)' }}>
                {user?.name?.split(' ').map((n: string) => n[0]).join('').slice(0, 2).toUpperCase() || 'AD'}
              </div>
              <div>
                <p className="text-sm font-semibold text-slate-200">{user?.name}</p>
                <p className="text-xs text-slate-500">{user?.email}</p>
                <span className="inline-block mt-1 text-[10px] font-semibold px-2 py-0.5 rounded-full"
                  style={{ background: 'rgba(6,182,212,0.12)', border: '1px solid rgba(6,182,212,0.3)', color: '#22d3ee' }}>
                  {user?.role?.toUpperCase() || 'ADMINISTRATOR'}
                </span>
              </div>
            </div>
            <div className="space-y-0">
              <ToggleSetting label="Email Notifications" description="Receive alerts via email" defaultOn />
              <ToggleSetting label="Two-Factor Auth" description="Additional login security" defaultOn />
              <ToggleSetting label="Session Persistence" description="Stay logged in across tabs" />
            </div>
          </SettingsCard>
        </motion.div>

        {/* Backend Connection */}
        <motion.div variants={item}>
          <SettingsCard title="Backend Connection" icon={ServerIcon} iconColor="#a78bfa">
            <div className="space-y-4">
              <div>
                <label className="block text-[10px] font-semibold uppercase tracking-widest text-slate-500 mb-1.5">
                  API Endpoint
                </label>
                <div className="flex gap-2">
                  <input value={backendUrl} onChange={e => setBackendUrl(e.target.value)}
                    className="input-cyber flex-1 text-xs" />
                  <button className="btn-secondary text-xs px-3">Test</button>
                </div>
              </div>
              <div className="flex items-center justify-between p-3 rounded-xl"
                style={{ background: 'rgba(34,197,94,0.06)', border: '1px solid rgba(34,197,94,0.15)' }}>
                <span className="text-xs text-slate-400">Socket.IO Status</span>
                <span className="badge-online text-[10px]">
                  <motion.span animate={{ scale: [1, 1.4, 1], opacity: [1, 0.4, 1] }} transition={{ duration: 2, repeat: Infinity }}
                    className="w-1.5 h-1.5 rounded-full bg-green-400" />
                  Connected
                </span>
              </div>
              <div className="space-y-0">
                <ToggleSetting label="Auto-Reconnect" description="Reconnect on connection loss" defaultOn />
                <ToggleSetting label="Demo Mode Fallback" description="Use localStorage data when offline" defaultOn />
              </div>
            </div>
          </SettingsCard>
        </motion.div>

        {/* FL Parameters */}
        <motion.div variants={item}>
          <SettingsCard title="Federated Learning" icon={ArrowPathIcon} iconColor="#4ade80">
            <div className="space-y-4">
              {[
                { label: 'Max Training Rounds', value: rounds, setter: setRounds, hint: 'Total FL rounds to execute' },
                { label: 'Anomaly Threshold', value: threshold, setter: setThreshold, hint: 'Score above which client is flagged (0–1)' },
              ].map(f => (
                <div key={f.label}>
                  <label className="block text-[10px] font-semibold uppercase tracking-widest text-slate-500 mb-1.5">
                    {f.label}
                  </label>
                  <input value={f.value} onChange={e => f.setter(e.target.value)} className="input-cyber text-xs" />
                  <p className="text-[10px] text-slate-600 mt-1">{f.hint}</p>
                </div>
              ))}
              <div className="space-y-0">
                <ToggleSetting label="Reputation Weighting" description="Weight client updates by reputation score" defaultOn />
                <ToggleSetting label="SHAP Explanations" description="Generate per-client SHAP attributions" defaultOn />
                <ToggleSetting label="Auto-Quarantine" description="Automatically quarantine flagged clients" />
              </div>
            </div>
          </SettingsCard>
        </motion.div>

        {/* Security */}
        <motion.div variants={item}>
          <SettingsCard title="Security & Cryptography" icon={KeyIcon} iconColor="#fbbf24">
            <div className="space-y-4">
              <div className="p-4 rounded-xl space-y-2"
                style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.06)' }}>
                {[
                  { label: 'KEM Algorithm', value: 'CRYSTALS-Kyber768' },
                  { label: 'Signature Scheme', value: 'CRYSTALS-Dilithium3' },
                  { label: 'Shared Secret Size', value: '32 bytes (AES-256)' },
                  { label: 'PQC Library', value: 'liboqs (NIST PQC Round 3)' },
                ].map(row => (
                  <div key={row.label} className="flex justify-between text-xs">
                    <span className="text-slate-500">{row.label}</span>
                    <span className="font-mono text-slate-300">{row.value}</span>
                  </div>
                ))}
              </div>
              <div className="space-y-0">
                <ToggleSetting label="Signature Verification" description="Verify Dilithium signatures on every update" defaultOn />
                <ToggleSetting label="CRL Enforcement" description="Check credential revocation list" defaultOn />
                <ToggleSetting label="PQC Simulation Mode" description="Use HMAC fallback if liboqs unavailable" defaultOn />
              </div>
            </div>
          </SettingsCard>
        </motion.div>
      </div>
    </motion.div>
  )
}