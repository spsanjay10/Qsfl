import { motion, useMotionValue, useTransform, animate } from 'framer-motion'
import { useEffect } from 'react'
import { ArrowUpIcon, ArrowDownIcon } from '@heroicons/react/24/solid'
import { cn } from '@/utils/cn'

interface MetricCardProps {
  title: string
  value: string | number
  change?: string
  changeType?: 'positive' | 'negative' | 'neutral'
  icon?: React.ComponentType<{ className?: string }>
  loading?: boolean
  glowColor?: 'cyan' | 'violet' | 'green' | 'amber'
}

const glowStyles = {
  cyan: {
    iconBg: 'linear-gradient(135deg, #0891b2, #06b6d4)',
    glow: '0 0 20px rgba(6, 182, 212, 0.35)',
    borderColor: 'rgba(6, 182, 212, 0.2)',
    shimmer: 'rgba(6, 182, 212, 0.8)',
  },
  violet: {
    iconBg: 'linear-gradient(135deg, #6d28d9, #8b5cf6)',
    glow: '0 0 20px rgba(139, 92, 246, 0.35)',
    borderColor: 'rgba(139, 92, 246, 0.2)',
    shimmer: 'rgba(139, 92, 246, 0.8)',
  },
  green: {
    iconBg: 'linear-gradient(135deg, #15803d, #22c55e)',
    glow: '0 0 20px rgba(34, 197, 94, 0.35)',
    borderColor: 'rgba(34, 197, 94, 0.2)',
    shimmer: 'rgba(34, 197, 94, 0.8)',
  },
  amber: {
    iconBg: 'linear-gradient(135deg, #b45309, #f59e0b)',
    glow: '0 0 20px rgba(245, 158, 11, 0.35)',
    borderColor: 'rgba(245, 158, 11, 0.2)',
    shimmer: 'rgba(245, 158, 11, 0.8)',
  },
}

// Animated counter for numeric values
function AnimatedNumber({ value }: { value: number }) {
  const motionValue = useMotionValue(0)
  const rounded = useTransform(motionValue, v => Math.round(v).toLocaleString())

  useEffect(() => {
    const controls = animate(motionValue, value, { duration: 1.2, ease: 'easeOut' })
    return controls.stop
  }, [value, motionValue])

  return <motion.span>{rounded}</motion.span>
}

export default function MetricCard({
  title,
  value,
  change,
  changeType = 'neutral',
  icon: Icon,
  loading = false,
  glowColor = 'cyan',
}: MetricCardProps) {
  const style = glowStyles[glowColor]

  if (loading) {
    return (
      <div
        className="rounded-2xl p-5 animate-pulse"
        style={{
          background: 'rgba(255,255,255,0.03)',
          border: '1px solid rgba(255,255,255,0.07)',
        }}
      >
        <div className="flex items-start justify-between">
          <div className="space-y-2">
            <div className="h-3 rounded w-20" style={{ background: 'rgba(255,255,255,0.08)' }} />
            <div className="h-7 rounded w-14" style={{ background: 'rgba(255,255,255,0.08)' }} />
          </div>
          <div className="h-10 w-10 rounded-xl" style={{ background: 'rgba(255,255,255,0.08)' }} />
        </div>
        <div className="mt-4 h-3 rounded w-24" style={{ background: 'rgba(255,255,255,0.06)' }} />
      </div>
    )
  }

  const changeColor = {
    positive: '#4ade80',
    negative: '#f87171',
    neutral: '#94a3b8',
  }[changeType]

  const changeBg = {
    positive: 'rgba(34, 197, 94, 0.1)',
    negative: 'rgba(239, 68, 68, 0.1)',
    neutral: 'rgba(148, 163, 184, 0.08)',
  }[changeType]

  const changeBorder = {
    positive: 'rgba(34, 197, 94, 0.25)',
    negative: 'rgba(239, 68, 68, 0.25)',
    neutral: 'rgba(148, 163, 184, 0.15)',
  }[changeType]

  const ChangeIcon = changeType === 'positive' ? ArrowUpIcon : changeType === 'negative' ? ArrowDownIcon : null

  return (
    <motion.div
      whileHover={{ y: -4, boxShadow: `0 16px 48px rgba(0,0,0,0.5), ${style.glow}` }}
      transition={{ duration: 0.25 }}
      className="relative rounded-2xl p-5 overflow-hidden"
      style={{
        background: 'rgba(255, 255, 255, 0.03)',
        border: `1px solid ${style.borderColor}`,
        boxShadow: `0 4px 20px rgba(0,0,0,0.3)`,
      }}
    >
      {/* Shimmer top line */}
      <div
        className="absolute top-0 left-0 right-0 h-px"
        style={{
          background: `linear-gradient(90deg, transparent, ${style.shimmer}, transparent)`,
        }}
      />

      {/* Subtle glow background orb */}
      <div
        className="absolute -top-8 -right-8 h-24 w-24 rounded-full opacity-20 blur-2xl"
        style={{ background: style.iconBg }}
      />

      <div className="relative flex items-start justify-between">
        <div className="flex-1">
          <p className="text-xs font-medium uppercase tracking-widest mb-2" style={{ color: '#64748b' }}>
            {title}
          </p>
          <p className="text-2xl font-bold tracking-tight" style={{ color: '#f1f5f9' }}>
            {typeof value === 'number' ? (
              <AnimatedNumber value={value} />
            ) : (
              value
            )}
          </p>
        </div>

        {Icon && (
          <motion.div
            whileHover={{ scale: 1.1, rotate: 5 }}
            className="flex-shrink-0 p-3 rounded-xl"
            style={{
              background: style.iconBg,
              boxShadow: style.glow,
            }}
          >
            <Icon className="h-5 w-5 text-white" />
          </motion.div>
        )}
      </div>

      {change && (
        <div className="mt-4">
          <span
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold"
            style={{
              background: changeBg,
              border: `1px solid ${changeBorder}`,
              color: changeColor,
            }}
          >
            {ChangeIcon && <ChangeIcon className="h-3 w-3" />}
            {change}
          </span>
        </div>
      )}
    </motion.div>
  )
}