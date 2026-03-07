import { NavLink } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  HomeIcon,
  UsersIcon,
  ShieldCheckIcon,
  ChartBarIcon,
  CogIcon,
} from '@heroicons/react/24/outline'

import { cn } from '@/utils/cn'

const navigation = [
  { name: 'Dashboard', href: '/dashboard', icon: HomeIcon, color: 'cyan' },
  { name: 'Clients', href: '/clients', icon: UsersIcon, color: 'violet' },
  { name: 'Security', href: '/security', icon: ShieldCheckIcon, color: 'green' },
  { name: 'Analytics', href: '/analytics', icon: ChartBarIcon, color: 'amber' },
  { name: 'Settings', href: '/settings', icon: CogIcon, color: 'slate' },
]

const glowColors: Record<string, string> = {
  cyan: 'rgba(6, 182, 212, 0.5)',
  violet: 'rgba(139, 92, 246, 0.5)',
  green: 'rgba(34, 197, 94, 0.5)',
  amber: 'rgba(245, 158, 11, 0.5)',
  slate: 'rgba(148, 163, 184, 0.5)',
}

const activeTextColors: Record<string, string> = {
  cyan: '#22d3ee',
  violet: '#a78bfa',
  green: '#4ade80',
  amber: '#fbbf24',
  slate: '#94a3b8',
}

export default function Sidebar() {
  return (
    <div
      className="flex grow flex-col gap-y-5 overflow-y-auto scrollbar-thin pb-4"
      style={{
        background: 'linear-gradient(180deg, #06090f 0%, #080d1a 50%, #0a0f1e 100%)',
        borderRight: '1px solid rgba(255,255,255,0.06)',
      }}
    >
      {/* Logo */}
      <div className="flex h-16 shrink-0 items-center px-6">
        <motion.div
          initial={{ scale: 0.8, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          transition={{ duration: 0.5, type: 'spring' }}
          className="flex items-center space-x-3"
        >
          {/* Glowing shield icon */}
          <div className="relative">
            <motion.div
              animate={{ boxShadow: ['0 0 8px rgba(6,182,212,0.4)', '0 0 20px rgba(6,182,212,0.7)', '0 0 8px rgba(6,182,212,0.4)'] }}
              transition={{ duration: 2, repeat: Infinity, ease: 'easeInOut' }}
              className="flex h-10 w-10 items-center justify-center rounded-xl"
              style={{ background: 'linear-gradient(135deg, #0891b2, #7c3aed)' }}
            >
              <svg viewBox="0 0 100 100" className="h-7 w-7 text-white drop-shadow-md">
                <defs>
                  <linearGradient id="shieldGradSidebar" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stopColor="currentColor" stopOpacity="0.9" />
                    <stop offset="100%" stopColor="currentColor" stopOpacity="0.4" />
                  </linearGradient>
                  <linearGradient id="nodeGradSidebar" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stopColor="#22d3ee" />
                    <stop offset="100%" stopColor="#8b5cf6" />
                  </linearGradient>
                </defs>
                <path
                  d="M50 5 L90 25 L90 75 L50 95 L10 75 L10 25 Z"
                  fill="url(#shieldGradSidebar)"
                  stroke="currentColor"
                  strokeWidth="2"
                  className="opacity-20"
                />
                <ellipse cx="50" cy="50" rx="14" ry="30" fill="none" stroke="#22d3ee" strokeWidth="1.5" transform="rotate(30 50 50)" className="opacity-70" />
                <ellipse cx="50" cy="50" rx="14" ry="30" fill="none" stroke="#8b5cf6" strokeWidth="1.5" transform="rotate(-30 50 50)" className="opacity-70" />
                <ellipse cx="50" cy="50" rx="14" ry="30" fill="none" stroke="#4ade80" strokeWidth="1.5" transform="rotate(90 50 50)" className="opacity-70" />
                <circle cx="50" cy="50" r="8" fill="url(#nodeGradSidebar)">
                  <animate attributeName="r" values="7; 9; 7" dur="2s" repeatCount="indefinite" />
                </circle>
              </svg>
            </motion.div>
            {/* Pulse ring */}
            <motion.div
              animate={{ scale: [1, 1.4, 1], opacity: [0.5, 0, 0.5] }}
              transition={{ duration: 2, repeat: Infinity, ease: 'easeInOut' }}
              className="absolute inset-0 rounded-xl"
              style={{ border: '1px solid rgba(6,182,212,0.6)' }}
            />
          </div>

          <div>
            <h1 className="text-base font-bold tracking-wide" style={{ color: '#f1f5f9' }}>
              QSFL-CAAD
            </h1>
            <p className="text-[10px] font-medium tracking-widest uppercase" style={{ color: '#22d3ee', opacity: 0.8 }}>
              Quantum-Safe FL
            </p>
          </div>
        </motion.div>
      </div>

      {/* Divider */}
      <div className="mx-6 section-divider" />

      {/* Navigation */}
      <nav className="flex flex-1 flex-col px-4">
        <ul role="list" className="flex flex-1 flex-col gap-y-1.5">
          <li>
            <p className="text-[10px] font-semibold uppercase tracking-widest text-slate-500 px-2 mb-3">
              Navigation
            </p>
            <ul role="list" className="space-y-1">
              {navigation.map((item, index) => (
                <motion.li
                  key={item.name}
                  initial={{ x: -20, opacity: 0 }}
                  animate={{ x: 0, opacity: 1 }}
                  transition={{ delay: index * 0.07, type: 'spring', stiffness: 200 }}
                >
                  <NavLink
                    to={item.href}
                    className={({ isActive }) =>
                      cn(
                        'group flex items-center gap-x-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-all duration-200 relative',
                        isActive
                          ? 'text-white'
                          : 'text-slate-400 hover:text-slate-200'
                      )
                    }
                    style={({ isActive }) => isActive ? {
                      background: `linear-gradient(135deg, ${glowColors[item.color].replace('0.5)', '0.12)')}, rgba(139,92,246,0.06))`,
                      border: `1px solid ${glowColors[item.color].replace('0.5)', '0.25)')}`,
                      boxShadow: `0 0 15px ${glowColors[item.color].replace('0.5)', '0.15)')}`,
                    } : {}}
                  >
                    {({ isActive }) => (
                      <>
                        {/* Active left border glow */}
                        {isActive && (
                          <motion.div
                            layoutId="activeIndicator"
                            className="absolute left-0 top-1/2 -translate-y-1/2 w-0.5 h-5 rounded-full"
                            style={{ background: activeTextColors[item.color] }}
                          />
                        )}

                        <item.icon
                          className={cn(
                            'h-5 w-5 shrink-0 transition-all duration-200',
                            isActive ? 'scale-110' : 'opacity-60 group-hover:opacity-90'
                          )}
                          style={isActive ? { color: activeTextColors[item.color] } : {}}
                        />
                        <span className={isActive ? 'font-semibold' : ''}>{item.name}</span>
                      </>
                    )}
                  </NavLink>
                </motion.li>
              ))}
            </ul>
          </li>

          {/* Bottom: System Status */}
          <li className="mt-auto">
            <div className="mx-1 section-divider mb-4" />
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.5 }}
              className="rounded-xl p-3.5"
              style={{
                background: 'rgba(34, 197, 94, 0.06)',
                border: '1px solid rgba(34, 197, 94, 0.2)',
              }}
            >
              <div className="flex items-center space-x-3">
                <div className="relative flex-shrink-0">
                  <motion.div
                    animate={{ scale: [1, 1.5, 1], opacity: [1, 0, 1] }}
                    transition={{ duration: 2, repeat: Infinity }}
                    className="absolute inset-0 rounded-full"
                    style={{ background: 'rgba(34, 197, 94, 0.4)' }}
                  />
                  <div className="h-2.5 w-2.5 rounded-full" style={{ background: '#4ade80' }} />
                </div>
                <div className="flex-1 min-w-0">
                  <p className="text-xs font-semibold text-green-400">System Online</p>
                  <p className="text-[10px] text-slate-500">All services running</p>
                </div>
                <div className="text-[10px] font-mono text-slate-600">v1.0</div>
              </div>
            </motion.div>
          </li>
        </ul>
      </nav>
    </div>
  )
}