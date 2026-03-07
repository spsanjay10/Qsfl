import { motion } from 'framer-motion'
import { useQuery } from '@tanstack/react-query'
import {
  ShieldCheckIcon,
  ExclamationTriangleIcon,
  LockClosedIcon,
  KeyIcon,
  CheckCircleIcon,
} from '@heroicons/react/24/outline'

import PageHeader from '@/components/ui/PageHeader'
import SecurityEvents from '@/components/SecurityEvents'
import SHAPPanel from '@/components/SHAPPanel'
import { getDashboardData } from '@/api/dashboard'
import { useSocket } from '@/hooks/useSocket'

const container = {
  hidden: { opacity: 0 },
  visible: { opacity: 1, transition: { staggerChildren: 0.07 } },
}
const item = {
  hidden: { y: 16, opacity: 0 },
  visible: { y: 0, opacity: 1, transition: { type: 'spring', stiffness: 120 } },
}

const THREAT_STATS = [
  { label: 'Threats Blocked', value: '247', change: 'Last 24h', color: '#f87171', glow: 'rgba(239,68,68,0.3)', bg: 'rgba(239,68,68,0.08)', border: 'rgba(239,68,68,0.2)', icon: ExclamationTriangleIcon },
  { label: 'Signatures Valid', value: '1,892', change: 'Dilithium-3', color: '#4ade80', glow: 'rgba(34,197,94,0.3)', bg: 'rgba(34,197,94,0.08)', border: 'rgba(34,197,94,0.2)', icon: CheckCircleIcon },
  { label: 'Active Sessions', value: '23', change: 'Kyber-768', color: '#22d3ee', glow: 'rgba(6,182,212,0.3)', bg: 'rgba(6,182,212,0.08)', border: 'rgba(6,182,212,0.2)', icon: KeyIcon },
  { label: 'Quarantined', value: '3', change: 'Clients isolated', color: '#fbbf24', glow: 'rgba(245,158,11,0.3)', bg: 'rgba(245,158,11,0.08)', border: 'rgba(245,158,11,0.2)', icon: LockClosedIcon },
]

const PQC_STATUS = [
  { name: 'CRYSTALS-Kyber768', role: 'Key Encapsulation', status: 'active', detail: '1,184-byte public keys' },
  { name: 'CRYSTALS-Dilithium3', role: 'Digital Signatures', status: 'active', detail: '3,293-byte signatures' },
  { name: 'Shared Secret', role: 'AES-256 Session Keys', status: 'active', detail: '32 bytes per session' },
  { name: 'Revocation List', role: 'CRL Enforcement', status: 'active', detail: '0 revoked credentials' },
]

const ATTACK_TYPES = [
  { name: 'Gradient Scaling', detected: 12, blocked: 12, score: 100 },
  { name: 'Label Flipping', detected: 8, blocked: 8, score: 100 },
  { name: 'Backdoor Injection', detected: 5, blocked: 5, score: 100 },
  { name: 'Noise Injection', detected: 19, blocked: 18, score: 95 },
  { name: 'Model Replacement', detected: 3, blocked: 3, score: 100 },
]

export default function Security() {
  const { data: dashboardData } = useQuery({
    queryKey: ['dashboard'],
    queryFn: getDashboardData,
    refetchInterval: 5000,
  })
  const { data: realtimeData } = useSocket('dashboard_update')
  const data = realtimeData || dashboardData

  return (
    <motion.div variants={container} initial="hidden" animate="visible" className="space-y-6">
      {/* Page header */}
      <motion.div variants={item}>
        <PageHeader
          title="Security Monitoring"
          description="Real-time threat detection, PQC status & anomaly coverage"
        />
      </motion.div>

      {/* Stat cards */}
      <motion.div variants={item} className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {THREAT_STATS.map(stat => (
          <motion.div key={stat.label} whileHover={{ y: -3 }}
            className="relative rounded-2xl p-5 overflow-hidden"
            style={{ background: stat.bg, border: `1px solid ${stat.border}` }}
          >
            <div className="absolute top-0 left-0 right-0 h-px"
              style={{ background: `linear-gradient(90deg, transparent, ${stat.color}80, transparent)` }} />
            <div className="flex items-start justify-between mb-3">
              <div className="p-2.5 rounded-xl" style={{ background: `${stat.color}18` }}>
                <stat.icon className="h-5 w-5" style={{ color: stat.color }} />
              </div>
            </div>
            <p className="text-2xl font-bold text-slate-100">{stat.value}</p>
            <p className="text-xs font-medium text-slate-400 mt-0.5">{stat.label}</p>
            <p className="text-[10px] text-slate-600 mt-1">{stat.change}</p>
          </motion.div>
        ))}
      </motion.div>

      {/* PQC Status + Attack Detection */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* PQC Stack */}
        <motion.div variants={item} className="rounded-2xl p-6"
          style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.07)' }}>
          <div className="flex items-center gap-2 mb-5">
            <KeyIcon className="h-5 w-5 text-cyber-400" />
            <h3 className="text-sm font-semibold text-slate-200">Post-Quantum Cryptography Stack</h3>
          </div>
          <div className="space-y-3">
            {PQC_STATUS.map((p, i) => (
              <div key={i} className="flex items-center justify-between p-3.5 rounded-xl"
                style={{ background: 'rgba(6,182,212,0.05)', border: '1px solid rgba(6,182,212,0.12)' }}>
                <div>
                  <p className="text-xs font-semibold text-slate-200">{p.name}</p>
                  <p className="text-[10px] text-slate-500 mt-0.5">{p.role} — {p.detail}</p>
                </div>
                <span className="badge-online text-[10px]">
                  <motion.span animate={{ scale: [1, 1.4, 1], opacity: [1, 0.4, 1] }} transition={{ duration: 2, repeat: Infinity }}
                    className="w-1.5 h-1.5 rounded-full bg-green-400" />
                  ACTIVE
                </span>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Attack Detection */}
        <motion.div variants={item} className="rounded-2xl p-6"
          style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.07)' }}>
          <div className="flex items-center gap-2 mb-5">
            <ShieldCheckIcon className="h-5 w-5 text-neon-400" />
            <h3 className="text-sm font-semibold text-slate-200">Attack Detection Coverage</h3>
          </div>
          <div className="space-y-4">
            {ATTACK_TYPES.map((a, i) => (
              <div key={i}>
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <span className="text-slate-300 font-medium">{a.name}</span>
                  <div className="flex items-center gap-2">
                    <span className="text-slate-500">{a.blocked}/{a.detected}</span>
                    <span className="font-bold" style={{ color: a.score === 100 ? '#4ade80' : '#fbbf24' }}>
                      {a.score}%
                    </span>
                  </div>
                </div>
                <div className="h-1.5 rounded-full" style={{ background: 'rgba(255,255,255,0.06)' }}>
                  <motion.div className="h-1.5 rounded-full"
                    initial={{ width: 0 }}
                    animate={{ width: `${a.score}%` }}
                    transition={{ duration: 0.8, delay: i * 0.1 }}
                    style={{
                      background: a.score === 100 ? '#4ade80' : '#fbbf24',
                      boxShadow: `0 0 6px ${a.score === 100 ? 'rgba(74,222,128,0.5)' : 'rgba(251,191,36,0.5)'}`,
                    }} />
                </div>
              </div>
            ))}
          </div>
        </motion.div>
      </div>

      {/* SHAP Anomaly Explanations — research showcase */}
      <motion.div variants={item}>
        <SHAPPanel data={data} />
      </motion.div>

      {/* Security Events feed */}
      <motion.div variants={item}>
        <SecurityEvents data={data} />
      </motion.div>
    </motion.div>
  )
}