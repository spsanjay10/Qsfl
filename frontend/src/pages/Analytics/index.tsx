import { motion } from 'framer-motion'
import { useQuery } from '@tanstack/react-query'
import {
  ChartBarIcon,
  ArrowTrendingUpIcon,
  CpuChipIcon,
  BoltIcon,
} from '@heroicons/react/24/outline'

import PageHeader from '@/components/ui/PageHeader'
import AnomalyChart from '@/components/charts/AnomalyChart'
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

const PERF_METRICS = [
  { label: 'Model Accuracy', value: '94.7%', delta: '+1.2%', positive: true, color: '#4ade80' },
  { label: 'Avg Anomaly Score', value: '0.142', delta: '-0.03', positive: true, color: '#22d3ee' },
  { label: 'Detection Rate', value: '98.3%', delta: '+0.5%', positive: true, color: '#a78bfa' },
  { label: 'False Positives', value: '1.7%', delta: '-0.3%', positive: true, color: '#fbbf24' },
]

const ROUND_BREAKDOWN = [
  { label: 'Completed Rounds', value: 24, max: 30, color: '#22d3ee' },
  { label: 'Clients Participated', value: 3, max: 5, color: '#4ade80' },
  { label: 'Updates Accepted', value: 21, max: 24, color: '#a78bfa' },
  { label: 'Updates Rejected', value: 3, max: 24, color: '#f87171' },
]

export default function Analytics() {
  const { data: dashboardData } = useQuery({
    queryKey: ['dashboard'],
    queryFn: getDashboardData,
    refetchInterval: 5000,
  })
  const { data: realtimeData } = useSocket('dashboard_update')
  const data = realtimeData || dashboardData

  return (
    <motion.div variants={container} initial="hidden" animate="visible" className="space-y-6">
      {/* Header */}
      <motion.div variants={item}>
        <PageHeader
          title="Advanced Analytics"
          description="Deep insights into model performance, anomaly trends & federated rounds"
        />
      </motion.div>

      {/* Performance metric cards */}
      <motion.div variants={item} className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {PERF_METRICS.map(m => (
          <motion.div key={m.label} whileHover={{ y: -3 }}
            className="relative rounded-2xl p-5 overflow-hidden"
            style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.07)' }}>
            <div className="absolute top-0 left-0 right-0 h-px"
              style={{ background: `linear-gradient(90deg, transparent, ${m.color}60, transparent)` }} />
            <p className="text-[10px] font-semibold uppercase tracking-widest text-slate-500 mb-2">{m.label}</p>
            <p className="text-2xl font-bold text-slate-100">{m.value}</p>
            <span className="inline-flex items-center gap-1 mt-2 text-xs font-semibold px-2 py-0.5 rounded-full"
              style={{ background: m.positive ? 'rgba(34,197,94,0.1)' : 'rgba(239,68,68,0.1)', color: m.positive ? '#4ade80' : '#f87171', border: `1px solid ${m.positive ? 'rgba(34,197,94,0.25)' : 'rgba(239,68,68,0.25)'}` }}>
              {m.delta}
            </span>
          </motion.div>
        ))}
      </motion.div>

      {/* Anomaly chart + Round breakdown */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        {/* Anomaly chart */}
        <motion.div variants={item} className="lg:col-span-2 rounded-2xl overflow-hidden"
          style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.07)' }}>
          <div className="px-5 pt-5 pb-1">
            <div className="flex items-center gap-2 mb-0.5">
              <ChartBarIcon className="h-4 w-4 text-cyber-400" />
              <p className="text-xs font-semibold uppercase tracking-widest text-slate-500">Anomaly Trend</p>
            </div>
            <h3 className="text-sm font-semibold text-slate-200">Score Distribution Per Round</h3>
          </div>
          <AnomalyChart data={data} />
        </motion.div>

        {/* Round breakdown */}
        <motion.div variants={item} className="rounded-2xl p-6"
          style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.07)' }}>
          <div className="flex items-center gap-2 mb-5">
            <CpuChipIcon className="h-4 w-4 text-neon-400" />
            <h3 className="text-sm font-semibold text-slate-200">Round Breakdown</h3>
          </div>
          <div className="space-y-5">
            {ROUND_BREAKDOWN.map(r => (
              <div key={r.label}>
                <div className="flex justify-between text-xs mb-1.5">
                  <span className="text-slate-400">{r.label}</span>
                  <span className="font-bold text-slate-200">{r.value}<span className="text-slate-600 font-normal">/{r.max}</span></span>
                </div>
                <div className="h-2 rounded-full" style={{ background: 'rgba(255,255,255,0.06)' }}>
                  <motion.div className="h-2 rounded-full"
                    initial={{ width: 0 }}
                    animate={{ width: `${(r.value / r.max) * 100}%` }}
                    transition={{ duration: 0.8 }}
                    style={{ background: r.color, boxShadow: `0 0 8px ${r.color}50` }} />
                </div>
              </div>
            ))}
          </div>

          {/* Summary */}
          <div className="mt-6 pt-4" style={{ borderTop: '1px solid rgba(255,255,255,0.06)' }}>
            <div className="flex items-center gap-2 mb-1">
              <BoltIcon className="h-4 w-4 text-amber-400" />
              <p className="text-xs font-semibold text-slate-300">FL Efficiency</p>
            </div>
            <p className="text-2xl font-bold" style={{ color: '#4ade80' }}>87.5%</p>
            <p className="text-xs text-slate-500 mt-0.5">Updates accepted / total submitted</p>
          </div>
        </motion.div>
      </div>

      {/* Client performance table */}
      <motion.div variants={item} className="rounded-2xl p-6"
        style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.07)' }}>
        <div className="flex items-center gap-2 mb-4">
          <ArrowTrendingUpIcon className="h-4 w-4 text-cyber-400" />
          <h3 className="text-sm font-semibold text-slate-200">Per-Client Performance</h3>
        </div>
        {data?.clients && Object.keys(data.clients).length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.06)' }}>
                  {['Client ID', 'Type', 'Reputation', 'Anomaly Score', 'Updates', 'Status'].map(h => (
                    <th key={h} className="text-left py-2 px-3 text-[10px] font-semibold uppercase tracking-widest text-slate-500">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(data.clients).map(([id, c]: [string, any], i) => (
                  <motion.tr key={id} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.05 }}
                    className="transition-colors hover:bg-white/3"
                    style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                    <td className="py-3 px-3 font-mono text-slate-300">{id}</td>
                    <td className="py-3 px-3">
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold"
                        style={{
                          background: c.type === 'honest' ? 'rgba(34,197,94,0.12)' : c.type === 'malicious' ? 'rgba(239,68,68,0.12)' : 'rgba(245,158,11,0.12)',
                          color: c.type === 'honest' ? '#4ade80' : c.type === 'malicious' ? '#f87171' : '#fbbf24',
                          border: `1px solid ${c.type === 'honest' ? 'rgba(34,197,94,0.3)' : c.type === 'malicious' ? 'rgba(239,68,68,0.3)' : 'rgba(245,158,11,0.3)'}`,
                        }}>
                        {c.type}
                      </span>
                    </td>
                    <td className="py-3 px-3 font-semibold" style={{ color: c.reputation >= 0.8 ? '#4ade80' : c.reputation >= 0.5 ? '#fbbf24' : '#f87171' }}>
                      {(c.reputation * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-3 font-semibold" style={{ color: c.last_anomaly_score <= 0.3 ? '#4ade80' : c.last_anomaly_score <= 0.6 ? '#fbbf24' : '#f87171' }}>
                      {(c.last_anomaly_score * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-3 text-slate-400">{c.updates_sent || 0}</td>
                    <td className="py-3 px-3">
                      <span className={c.quarantined ? 'badge-danger' : c.status === 'active' ? 'badge-online' : 'text-slate-500'}>
                        {c.quarantined ? 'Quarantined' : c.status === 'active' ? '● Active' : 'Offline'}
                      </span>
                    </td>
                  </motion.tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="text-xs text-slate-500 text-center py-8">No client data available. Start the FL system to see performance metrics.</p>
        )}
      </motion.div>
    </motion.div>
  )
}