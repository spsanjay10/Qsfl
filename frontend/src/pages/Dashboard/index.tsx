import { motion } from 'framer-motion'
import { useQuery } from '@tanstack/react-query'

import PageHeader from '@/components/ui/PageHeader'
import MetricCard from '@/components/ui/MetricCard'
import AnomalyChart from '@/components/charts/AnomalyChart'
import ClientMap from '@/components/charts/ClientMap'
import SecurityEvents from '@/components/SecurityEvents'
import SystemControls from '@/components/SystemControls'
import ConnectedClients from '@/components/ConnectedClients'
import SHAPPanel from '@/components/SHAPPanel'

import { useSocket } from '@/hooks/useSocket'
import { getDashboardData } from '@/api/dashboard'

import {
  UsersIcon,
  ShieldCheckIcon,
  ChartBarIcon,
  CpuChipIcon,
} from '@heroicons/react/24/outline'

const containerVariants = {
  hidden: { opacity: 0 },
  visible: {
    opacity: 1,
    transition: { staggerChildren: 0.08 },
  },
}

const itemVariants = {
  hidden: { y: 20, opacity: 0 },
  visible: {
    y: 0,
    opacity: 1,
    transition: { type: 'spring', stiffness: 120, damping: 14 },
  },
}

export default function Dashboard() {
  const { data: dashboardData, isLoading } = useQuery({
    queryKey: ['dashboard'],
    queryFn: getDashboardData,
    refetchInterval: 5000,
  })

  const { data: realtimeData } = useSocket('dashboard_update')
  const data = realtimeData || dashboardData

  const getSystemStatusChangeType = (): 'positive' | 'negative' =>
    data?.system_status === 'running' ? 'positive' : 'negative'

  const metrics = [
    {
      title: 'Active Clients',
      value: data?.clients
        ? Object.values(data.clients).filter((c: any) => c.status === 'active' && !c.quarantined).length
        : 0,
      change: '+2.5% this round',
      changeType: 'positive' as const,
      icon: UsersIcon,
      glowColor: 'cyan' as const,
    },
    {
      title: 'System Status',
      value: data?.system_status?.toUpperCase() || 'STOPPED',
      change: data?.system_status === 'running' ? 'Online & secure' : 'Offline',
      changeType: getSystemStatusChangeType(),
      icon: CpuChipIcon,
      glowColor: 'green' as const,
    },
    {
      title: 'Training Round',
      value: data?.current_round || 0,
      change: 'Round in progress',
      changeType: 'neutral' as const,
      icon: ChartBarIcon,
      glowColor: 'violet' as const,
    },
    {
      title: 'Security Score',
      value: '98.5%',
      change: '+0.3% today',
      changeType: 'positive' as const,
      icon: ShieldCheckIcon,
      glowColor: 'amber' as const,
    },
  ]

  if (isLoading) {
    return (
      <div className="space-y-6">
        <div className="h-8 rounded-xl w-1/4 animate-pulse" style={{ background: 'rgba(255,255,255,0.08)' }} />
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {[...Array(4)].map((_, i) => (
            <MetricCard key={i} title="" value="" loading />
          ))}
        </div>
      </div>
    )
  }

  return (
    <motion.div
      variants={containerVariants}
      initial="hidden"
      animate="visible"
      className="space-y-6"
    >
      {/* Page header */}
      <motion.div variants={itemVariants}>
        <PageHeader
          title="Dashboard"
          description="Monitor your federated learning system in real-time"
        >
          <SystemControls />
        </PageHeader>
      </motion.div>

      {/* Metric cards */}
      <motion.div
        variants={itemVariants}
        className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4"
      >
        {metrics.map((metric) => (
          <MetricCard key={metric.title} {...metric} />
        ))}
      </motion.div>

      {/* Charts row */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <motion.div variants={itemVariants} className="lg:col-span-2">
          <div
            className="rounded-2xl overflow-hidden"
            style={{
              background: 'rgba(255,255,255,0.03)',
              border: '1px solid rgba(255,255,255,0.07)',
            }}
          >
            <div className="px-5 pt-5 pb-1">
              <p className="text-xs font-semibold uppercase tracking-widest text-slate-500">Anomaly Scores</p>
              <h3 className="text-sm font-semibold text-slate-200 mt-0.5">Per-Round Detection</h3>
            </div>
            <AnomalyChart data={data} />
          </div>
        </motion.div>

        <motion.div variants={itemVariants}>
          <div
            className="rounded-2xl overflow-hidden h-full"
            style={{
              background: 'rgba(255,255,255,0.03)',
              border: '1px solid rgba(255,255,255,0.07)',
            }}
          >
            <div className="px-5 pt-5 pb-1">
              <p className="text-xs font-semibold uppercase tracking-widest text-slate-500">Network</p>
              <h3 className="text-sm font-semibold text-slate-200 mt-0.5">Client Distribution</h3>
            </div>
            <ClientMap data={data} />
          </div>
        </motion.div>
      </div>

      {/* Connected clients */}
      <motion.div variants={itemVariants}>
        <ConnectedClients data={data} />
      </motion.div>

      {/* SHAP Anomaly Explanations */}
      <motion.div variants={itemVariants}>
        <SHAPPanel data={data} />
      </motion.div>

      {/* Security events */}
      <motion.div variants={itemVariants}>
        <SecurityEvents data={data} />
      </motion.div>
    </motion.div>
  )
}