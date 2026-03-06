import { Fragment } from 'react'
import { Menu, Transition } from '@headlessui/react'
import {
  BellIcon,
  MoonIcon,
  SunIcon,
  ArrowRightOnRectangleIcon,
  SignalIcon,
} from '@heroicons/react/24/outline'
import { motion } from 'framer-motion'

import { useTheme } from '@/hooks/useTheme'
import { useAuth } from '@/hooks/useAuth'
import { useSocket } from '@/hooks/useSocket'
import { cn } from '@/utils/cn'

export default function Header() {
  const { theme, toggleTheme } = useTheme()
  const { user, logout } = useAuth()
  const { isConnected } = useSocket()

  // Build user initials
  const initials = user?.name
    ? user.name.split(' ').map(n => n[0]).join('').slice(0, 2).toUpperCase()
    : 'AD'

  return (
    <div className="flex flex-1 items-center justify-between gap-x-4">
      {/* Left: Breadcrumb / page title area */}
      <div className="flex items-center gap-3">
        {isConnected && (
          <motion.div
            initial={{ opacity: 0, scale: 0.8 }}
            animate={{ opacity: 1, scale: 1 }}
            className="badge-online hidden sm:flex"
          >
            <motion.span
              animate={{ scale: [1, 1.5, 1], opacity: [1, 0.4, 1] }}
              transition={{ duration: 2, repeat: Infinity }}
              className="w-1.5 h-1.5 rounded-full"
              style={{ background: '#4ade80' }}
            />
            LIVE
          </motion.div>
        )}
        {!isConnected && (
          <div className="badge-warning hidden sm:flex">
            <SignalIcon className="w-3 h-3" />
            Reconnecting
          </div>
        )}
      </div>

      {/* Right: Actions */}
      <div className="flex items-center gap-x-2 lg:gap-x-3">

        {/* Theme toggle */}
        <motion.button
          type="button"
          onClick={toggleTheme}
          whileHover={{ scale: 1.05 }}
          whileTap={{ scale: 0.95 }}
          className="relative rounded-xl p-2 transition-all duration-200"
          style={{
            background: 'rgba(255,255,255,0.05)',
            border: '1px solid rgba(255,255,255,0.1)',
            color: '#94a3b8',
          }}
          title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
        >
          {theme === 'dark' ? (
            <SunIcon className="h-4.5 w-4.5 h-[18px] w-[18px]" />
          ) : (
            <MoonIcon className="h-[18px] w-[18px]" />
          )}
        </motion.button>

        {/* Notifications */}
        <motion.button
          type="button"
          whileHover={{ scale: 1.05 }}
          whileTap={{ scale: 0.95 }}
          className="relative rounded-xl p-2 transition-all duration-200"
          style={{
            background: 'rgba(255,255,255,0.05)',
            border: '1px solid rgba(255,255,255,0.1)',
            color: '#94a3b8',
          }}
        >
          <BellIcon className="h-[18px] w-[18px]" />
          {/* Notification badge */}
          <span
            className="absolute top-1 right-1 block h-2 w-2 rounded-full"
            style={{ background: '#ef4444', boxShadow: '0 0 6px rgba(239,68,68,0.6)' }}
          />
        </motion.button>

        {/* Separator */}
        <div
          className="hidden lg:block h-6 w-px"
          style={{ background: 'rgba(255,255,255,0.08)' }}
        />

        {/* Profile dropdown */}
        <Menu as="div" className="relative">
          <Menu.Button
            as={motion.button}
            whileHover={{ scale: 1.02 }}
            className="flex items-center gap-2.5 rounded-xl px-2 py-1.5 transition-all duration-200"
            style={{
              background: 'rgba(255,255,255,0.04)',
              border: '1px solid rgba(255,255,255,0.08)',
            }}
          >
            <span className="sr-only">Open user menu</span>

            {/* Avatar with initials */}
            <div
              className="flex h-7 w-7 items-center justify-center rounded-lg text-xs font-bold text-white"
              style={{ background: 'linear-gradient(135deg, #0891b2, #7c3aed)' }}
            >
              {initials}
            </div>

            <div className="hidden lg:block text-left">
              <p className="text-xs font-semibold" style={{ color: '#e2e8f0' }}>
                {user?.name?.split(' ')[0] || 'Admin'}
              </p>
              <p className="text-[10px]" style={{ color: '#64748b' }}>
                {user?.role || 'Administrator'}
              </p>
            </div>
          </Menu.Button>

          <Transition
            as={Fragment}
            enter="transition ease-out duration-150"
            enterFrom="transform opacity-0 scale-95 translate-y-1"
            enterTo="transform opacity-100 scale-100 translate-y-0"
            leave="transition ease-in duration-100"
            leaveFrom="transform opacity-100 scale-100"
            leaveTo="transform opacity-0 scale-95"
          >
            <Menu.Items
              className="absolute right-0 z-20 mt-2 w-52 origin-top-right rounded-2xl py-2 shadow-2xl focus:outline-none"
              style={{
                background: '#0d1424',
                border: '1px solid rgba(255,255,255,0.1)',
                boxShadow: '0 20px 60px rgba(0,0,0,0.5), 0 0 1px rgba(255,255,255,0.1)',
              }}
            >
              {/* User info row */}
              <div className="px-4 py-3 border-b" style={{ borderColor: 'rgba(255,255,255,0.06)' }}>
                <p className="text-xs font-semibold text-white">{user?.name}</p>
                <p className="text-[10px] text-slate-500 mt-0.5">{user?.email}</p>
              </div>

              <div className="py-1.5 px-1.5">
                <Menu.Item>
                  {({ active }) => (
                    <a
                      href="#"
                      className={cn(
                        'flex items-center px-3 py-2 rounded-xl text-sm transition-all',
                        active
                          ? 'bg-white/5 text-white'
                          : 'text-slate-400 hover:text-slate-200'
                      )}
                    >
                      Your profile
                    </a>
                  )}
                </Menu.Item>

                <Menu.Item>
                  {({ active }) => (
                    <button
                      onClick={logout}
                      className={cn(
                        'flex w-full items-center px-3 py-2 rounded-xl text-sm transition-all gap-2',
                        active
                          ? 'text-red-400 bg-red-500/10'
                          : 'text-slate-400 hover:text-red-400'
                      )}
                    >
                      <ArrowRightOnRectangleIcon className="h-4 w-4" />
                      Sign out
                    </button>
                  )}
                </Menu.Item>
              </div>
            </Menu.Items>
          </Transition>
        </Menu>
      </div>
    </div>
  )
}